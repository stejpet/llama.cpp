#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gated-delta-net-mma.cuh"
#include "convert.cuh"
#include "mma.cuh"

#include <climits>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
// T: type of q, k and v
template <typename T, int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args<T> a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if constexpr (std::is_same_v<T, float>) {
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    q = *reinterpret_cast<const float4 *>(a.q + off);
                    k = *reinterpret_cast<const float4 *>(a.k + off);
                    return;
                }
            }
            q = make_float4(ggml_cuda_cast<float>(a.q[off]),     ggml_cuda_cast<float>(a.q[off + 1]),
                            ggml_cuda_cast<float>(a.q[off + 2]), ggml_cuda_cast<float>(a.q[off + 3]));
            k = make_float4(ggml_cuda_cast<float>(a.k[off]),     ggml_cuda_cast<float>(a.k[off + 1]),
                            ggml_cuda_cast<float>(a.k[off + 2]), ggml_cuda_cast<float>(a.k[off + 3]));
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? ggml_cuda_cast<float>(a.v[voff + (t0 + t) * a.sv2 + v]) : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

template <typename T, int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<T, C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}


#if defined(GGML_USE_HIP)
static __device__ __forceinline__ half2 gdn_vega_dot4_h2(half2 acc, uint4 x, uint4 y) {
    union { uint32_t u; half2 h; } ax, ay;
    ax.u = x.x; ay.u = y.x; acc = __hfma2(ax.h, ay.h, acc);
    ax.u = x.y; ay.u = y.y; acc = __hfma2(ax.h, ay.h, acc);
    ax.u = x.z; ay.u = y.z; acc = __hfma2(ax.h, ay.h, acc);
    ax.u = x.w; ay.u = y.w; acc = __hfma2(ax.h, ay.h, acc);
    return acc;
}

static __device__ __forceinline__ float gdn_vega_h2_sum(half2 h) {
    float2 f = __half22float2(h);
    return f.x + f.y;
}

#if defined(__gfx900__)
static __device__ __forceinline__ half2 gdn_vega_pkrtz(float a, float b) {
    union { decltype(__builtin_amdgcn_cvt_pkrtz(0.f, 0.f)) v; half2 h; } r;
    r.v = __builtin_amdgcn_cvt_pkrtz(a, b);
    return r.h;
}

static __device__ __forceinline__ void gdn_vega_mad_mix_h2_f32(float & d0, float & d1, half2 kh, float u) {
    union { half2 h; uint32_t u; } v;
    v.h = kh;
    asm volatile("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(d0) : "v"(v.u), "v"(u));
    asm volatile("v_mad_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(d1) : "v"(v.u), "v"(u));
}
#endif

// Vega 10 (gfx900) Chunked WY-Form GDN Prefill Kernel (C=16, V=32, D=128)
// - Grid: n_seqs * H * 4 blocks (128 blocks for Qwen4 H=32 -> 2 blocks/CU across all 64 CUs)
// - LDS: ~21.8 KiB (up to 3 WGs/CU in LDS), 0 spills!
// - Q, K, S_stage use FP16 v_pk_fma_f16 (2x VALU; Q,K are unit-norm, S is bounded ~O(1)).
// - A, inv=(I+A)^-1, P, U, sol, and state update S_reg are ALL full FP32 (immune to beta~1 / g~-80 overflow!).
// - Step 3: 4 rows per wave64 (ALL 16 rows in 1 single pass across 4 warps) + 1-cycle v_readlane_b32.
template <typename T>
static __global__ __launch_bounds__(256, 2)
void gdn_vega_c16_v32(ggml_cuda_gdn_mma_args<T> a) {
#if defined(__gfx900__)
    constexpr int C = 16;
    constexpr int V = 32;
    constexpr int C_STR = 17;     // 17 floats (0 bank conflicts)
    constexpr int V_STR = 33;     // 33 floats (0 bank conflicts)
    constexpr int V_PER_T = 4;    // 32 / 8

    // XOR-swizzled uint4[row][k8 ^ (row & 15)] -> 0% bank conflicts across all 4 warps!
    __shared__ uint4 lds_q[C][16];        // 4,096 B
    __shared__ uint4 lds_k[C][16];        // 4,096 B
    __shared__ union {
        uint4 S[V][16];                   // 8,192 B
        struct {
            float inv[C * C_STR];         // 1,088 B
            float sol[C * V_STR];         // 2,112 B
        } post;
    } sh1;
    __shared__ float s_A[C * C_STR];      // 1,088 B
    __shared__ float s_P[C * C_STR];      // 1,088 B
    __shared__ float s_U[C * V_STR];      // 2,112 B
    __shared__ float s_pref[C];           //    64 B
    __shared__ float s_beta[C];           //    64 B
    // Total LDS = 20,800 B (0 spills, 0% LDS bank conflicts!)

    const int lane  = threadIdx.x;        // 0..63
    const int warp  = threadIdx.y;        // 0..3
    const int tid   = warp * 64 + lane;   // 0..255
    const int slice = blockIdx.x % (D / V);
    const int h     = (blockIdx.x / (D / V)) % a.H;
    const int seq   = blockIdx.x / ((D / V) * a.H);
    const int v0    = slice * V;

    const int64_t soff = ((int64_t) seq * a.H + h) * D * D + (int64_t) v0 * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;

    const float * s_in  = a.state     + soff;
    float *       s_out = a.state_out + soff;

    const int td  = (tid & 31) * 4;
    const int tv0 = tid >> 5;
    float4 S_reg[V_PER_T];
#pragma unroll
    for (int vi = 0; vi < V_PER_T; ++vi) {
        S_reg[vi] = *reinterpret_cast<const float4 *>(s_in + (tv0 + vi * 8) * D + td);
    }

    auto load_f4 = [](const T * ptr) -> float4 {
        if constexpr (std::is_same_v<T, float>) {
            if (((uintptr_t) ptr & 15) == 0) {
                return *reinterpret_cast<const float4 *>(ptr);
            }
        }
        return make_float4(
            ggml_cuda_cast<float>(ptr[0]), ggml_cuda_cast<float>(ptr[1]),
            ggml_cuda_cast<float>(ptr[2]), ggml_cuda_cast<float>(ptr[3]));
    };

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = (int) min((int64_t) C, a.n_tokens - t0);

        // 1. Stage Q*scale, K, S_reg -> XOR-swizzled LDS (FP16 via cvt_pkrtz) + inclusive prefix scan of g[0..15]
        {
            const int t  = tid >> 4;  // 0..15
            const int k8 = tid & 15;  // 0..15 (8 floats)
            float4 q0 = make_float4(0.f, 0.f, 0.f, 0.f), q1 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 k0 = make_float4(0.f, 0.f, 0.f, 0.f), k1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < valid) {
                const int64_t off = qoff + (t0 + t) * a.sq2 + k8 * 8;
                q0 = load_f4(a.q + off);
                q1 = load_f4(a.q + off + 4);
                k0 = load_f4(a.k + off);
                k1 = load_f4(a.k + off + 4);
                q0.x *= a.scale; q0.y *= a.scale; q0.z *= a.scale; q0.w *= a.scale;
                q1.x *= a.scale; q1.y *= a.scale; q1.z *= a.scale; q1.w *= a.scale;
            }
            union { half2 h[4]; uint4 u; } uq, uk;
            uq.h[0] = gdn_vega_pkrtz(q0.x, q0.y); uq.h[1] = gdn_vega_pkrtz(q0.z, q0.w);
            uq.h[2] = gdn_vega_pkrtz(q1.x, q1.y); uq.h[3] = gdn_vega_pkrtz(q1.z, q1.w);
            uk.h[0] = gdn_vega_pkrtz(k0.x, k0.y); uk.h[1] = gdn_vega_pkrtz(k0.z, k0.w);
            uk.h[2] = gdn_vega_pkrtz(k1.x, k1.y); uk.h[3] = gdn_vega_pkrtz(k1.z, k1.w);
            lds_q[t][k8 ^ (t & 15)] = uq.u;
            lds_k[t][k8 ^ (t & 15)] = uk.u;
        }
        {
            const int td_k8 = td >> 3;
            const int td_hi = (td >> 2) & 1;
#pragma unroll
            for (int vi = 0; vi < V_PER_T; ++vi) {
                const int v = tv0 + vi * 8;
                uint2 * p2 = reinterpret_cast<uint2 *>(&sh1.S[v][td_k8 ^ (v & 15)]) + td_hi;
                union { half2 h[2]; uint2 u; } us;
                us.h[0] = gdn_vega_pkrtz(S_reg[vi].x, S_reg[vi].y);
                us.h[1] = gdn_vega_pkrtz(S_reg[vi].z, S_reg[vi].w);
                *p2 = us.u;
            }
        }
        if (tid < C) {
            float gv = (tid < valid) ? a.g[goff + (t0 + tid) * a.sb2]    : 0.0f;
            float bv = (tid < valid) ? a.beta[goff + (t0 + tid) * a.sb2] : 0.0f;
#pragma unroll
            for (int off = 1; off < C; off <<= 1) {
                float prev = __shfl_up(gv, off, 64);
                if (tid >= off) {
                    gv += prev;
                }
            }
            s_pref[tid] = gv;
            s_beta[tid] = bv;
        }
        __syncthreads();

        // 2. All 4 D=128 GEMMs in parallel across 4 warps (0% LDS bank conflicts via XOR swizzle!)
        {
            const int r0 = (lane >> 3) * 2;
            const int c0 = (lane & 7) * (warp < 2 ? 2 : 4);
            const uint4 (*A_m)[16] = (warp == 0 || warp == 3) ? lds_k : lds_q;
            const uint4 (*B_m)[16] = (warp < 2) ? lds_k : sh1.S;
            const int r0m = r0 & 15, r1m = (r0 + 1) & 15;

            if (warp < 2) {
                const int c0m = c0 & 15, c1m = (c0 + 1) & 15;
                half2 h00 = __float2half2_rn(0.f), h01 = h00, h10 = h00, h11 = h00;
                if (c0 <= r0) {
#pragma unroll 2
                    for (int k8 = 0; k8 < D / 8; ++k8) {
                        const uint4 a0 = A_m[r0    ][k8 ^ r0m];
                        const uint4 a1 = A_m[r0 + 1][k8 ^ r1m];
                        const uint4 b0 = B_m[c0    ][k8 ^ c0m];
                        const uint4 b1 = B_m[c0 + 1][k8 ^ c1m];
                        h00 = gdn_vega_dot4_h2(h00, a0, b0); h01 = gdn_vega_dot4_h2(h01, a0, b1);
                        h10 = gdn_vega_dot4_h2(h10, a1, b0); h11 = gdn_vega_dot4_h2(h11, a1, b1);
                    }
                }
                const float res[2][2] = {
                    { gdn_vega_h2_sum(h00), gdn_vega_h2_sum(h01) },
                    { gdn_vega_h2_sum(h10), gdn_vega_h2_sum(h11) }
                };
                if (warp == 0) {
#pragma unroll
                    for (int dr = 0; dr < 2; ++dr) {
                        const int r = r0 + dr;
                        const float pr = s_pref[r], br = s_beta[r];
#pragma unroll
                        for (int dc = 0; dc < 2; ++dc) {
                            const int c = c0 + dc;
                            s_A[r * C_STR + c] = (r < valid && c < r) ? res[dr][dc] * __expf(pr - s_pref[c]) * br : 0.0f;
                        }
                    }
                } else {
#pragma unroll
                    for (int dr = 0; dr < 2; ++dr) {
                        const int r = r0 + dr;
                        const float pr = s_pref[r];
#pragma unroll
                        for (int dc = 0; dc < 2; ++dc) {
                            const int c = c0 + dc;
                            s_P[r * C_STR + c] = (r < valid && c <= r) ? res[dr][dc] * __expf(pr - s_pref[c]) : 0.0f;
                        }
                    }
                }
            } else {
                const int c0m = c0 & 15, c1m = (c0 + 1) & 15, c2m = (c0 + 2) & 15, c3m = (c0 + 3) & 15;
                half2 hh[2][4];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hh[i][j] = __float2half2_rn(0.f);
                    }
                }
#pragma unroll 2
                for (int k8 = 0; k8 < D / 8; ++k8) {
                    const uint4 a0 = A_m[r0    ][k8 ^ r0m];
                    const uint4 a1 = A_m[r0 + 1][k8 ^ r1m];
                    const uint4 b0 = B_m[c0    ][k8 ^ c0m];
                    const uint4 b1 = B_m[c0 + 1][k8 ^ c1m];
                    const uint4 b2 = B_m[c0 + 2][k8 ^ c2m];
                    const uint4 b3 = B_m[c0 + 3][k8 ^ c3m];
                    hh[0][0] = gdn_vega_dot4_h2(hh[0][0], a0, b0); hh[0][1] = gdn_vega_dot4_h2(hh[0][1], a0, b1);
                    hh[0][2] = gdn_vega_dot4_h2(hh[0][2], a0, b2); hh[0][3] = gdn_vega_dot4_h2(hh[0][3], a0, b3);
                    hh[1][0] = gdn_vega_dot4_h2(hh[1][0], a1, b0); hh[1][1] = gdn_vega_dot4_h2(hh[1][1], a1, b1);
                    hh[1][2] = gdn_vega_dot4_h2(hh[1][2], a1, b2); hh[1][3] = gdn_vega_dot4_h2(hh[1][3], a1, b3);
                }
                if (warp == 2) {
#pragma unroll
                    for (int dr = 0; dr < 2; ++dr) {
                        const int r = r0 + dr;
                        if (r < valid) {
                            const float dec = __expf(s_pref[r]);
                            float * dp = out + (t0 + r) * a.H * D + c0;
                            *reinterpret_cast<float4 *>(dp) = make_float4(
                                dec * gdn_vega_h2_sum(hh[dr][0]), dec * gdn_vega_h2_sum(hh[dr][1]),
                                dec * gdn_vega_h2_sum(hh[dr][2]), dec * gdn_vega_h2_sum(hh[dr][3]));
                        }
                    }
                } else {
#pragma unroll
                    for (int dr = 0; dr < 2; ++dr) {
                        const int r = r0 + dr;
                        const float dec = __expf(s_pref[r]), br = s_beta[r];
                        float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
                        if (r < valid) {
                            vv = load_f4(a.v + voff + (t0 + r) * a.sv2 + c0);
                        }
                        s_U[r * V_STR + c0 + 0] = br * (vv.x - dec * gdn_vega_h2_sum(hh[dr][0]));
                        s_U[r * V_STR + c0 + 1] = br * (vv.y - dec * gdn_vega_h2_sum(hh[dr][1]));
                        s_U[r * V_STR + c0 + 2] = br * (vv.z - dec * gdn_vega_h2_sum(hh[dr][2]));
                        s_U[r * V_STR + c0 + 3] = br * (vv.w - dec * gdn_vega_h2_sum(hh[dr][3]));
                    }
                }
            }
        }
        __syncthreads();

        // 3. Full FP32 Forward substitution: ALL 16 rows in 1 SINGLE PASS (4 rows/wave64, 16 lanes/row!) + v_readlane_b32!
        {
            const int grp = lane >> 4;          // 0..3 (4 rows per wave64)
            const int col = lane & 15;          // 0..15
            const int row = warp * 4 + grp;     // 0..15 (every thread owns 1 cell of 16x16!)
            float x = (col == row) ? 1.0f : (col < row ? -s_A[row * C_STR + col] : 0.0f);
            // Pivots strictly below warp*4+3: max 14 iterations, using 1-cycle v_readlane_b32 per grp!
            const int max_piv = warp * 4 + 2;
            for (int piv = max_piv; piv > 0; --piv) {
                const int xi = __float_as_int(x);
                const float xp0 = __int_as_float(__builtin_amdgcn_readlane(xi,  0 + piv));
                const float xp1 = __int_as_float(__builtin_amdgcn_readlane(xi, 16 + piv));
                const float xp2 = __int_as_float(__builtin_amdgcn_readlane(xi, 32 + piv));
                const float xp3 = __int_as_float(__builtin_amdgcn_readlane(xi, 48 + piv));
                const float xp  = (grp < 2) ? (grp == 0 ? xp0 : xp1) : (grp == 2 ? xp2 : xp3);
                if (row > piv && col < piv) {
                    x = fmaf(-xp, s_A[piv * C_STR + col], x);
                }
            }
            sh1.post.inv[row * C_STR + col] = x;
        }
        __syncthreads();

        // 4. Full FP32 sol = inv @ U (16x32 across 256 threads = 2 cols/thread, K=16!)
        {
            const int r  = tid >> 4;            // 0..15
            const int c0 = (tid & 15) * 2;      // 0, 2, ..., 30
            float acc0 = 0.0f, acc1 = 0.0f;
            const float * inv_r = sh1.post.inv + r * C_STR;
#pragma unroll 4
            for (int k = 0; k < C; ++k) {
                const float iv = inv_r[k];
                acc0 = fmaf(iv, s_U[k * V_STR + c0 + 0], acc0);
                acc1 = fmaf(iv, s_U[k * V_STR + c0 + 1], acc1);
            }
            sh1.post.sol[r * V_STR + c0 + 0] = acc0;
            sh1.post.sol[r * V_STR + c0 + 1] = acc1;
        }
        __syncthreads();

        // 5. Full FP32 out += P @ sol AND s_U <- sol * exp(pref_end - pref[r])
        const float pref_end = s_pref[valid - 1];
        {
            const int r  = tid >> 4;
            const int c0 = (tid & 15) * 2;
            float acc0 = 0.0f, acc1 = 0.0f;
            const float * p_r = s_P + r * C_STR;
#pragma unroll 4
            for (int k = 0; k < C; ++k) {
                const float pv = p_r[k];
                acc0 = fmaf(pv, sh1.post.sol[k * V_STR + c0 + 0], acc0);
                acc1 = fmaf(pv, sh1.post.sol[k * V_STR + c0 + 1], acc1);
            }
            if (r < valid) {
                float * dp = out + (t0 + r) * a.H * D + c0;
                dp[0] += acc0;
                dp[1] += acc1;
                const float dec_r = __expf(pref_end - s_pref[r]);
                s_U[r * V_STR + c0 + 0] = sh1.post.sol[r * V_STR + c0 + 0] * dec_r;
                s_U[r * V_STR + c0 + 1] = sh1.post.sol[r * V_STR + c0 + 1] * dec_r;
            } else {
                s_U[r * V_STR + c0 + 0] = 0.0f;
                s_U[r * V_STR + c0 + 1] = 0.0f;
            }
        }
        __syncthreads();

        // 6. Full FP32 State update: S_reg = exp(pref_end) * S_reg + K^T @ s_U_dec
        const float dec_end = __expf(pref_end);
#pragma unroll
        for (int vi = 0; vi < V_PER_T; ++vi) {
            S_reg[vi].x *= dec_end;
            S_reg[vi].y *= dec_end;
            S_reg[vi].z *= dec_end;
            S_reg[vi].w *= dec_end;
        }
        {
            const int td_k8 = td >> 3;
            const int td_hi = (td >> 2) & 1;
#pragma unroll 2
            for (int t = 0; t < valid; ++t) {
                const uint2 k2 = *(reinterpret_cast<const uint2 *>(&lds_k[t][td_k8 ^ (t & 15)]) + td_hi);
                union { uint2 u; half2 h[2]; } ku;
                ku.u = k2;
#pragma unroll
                for (int vi = 0; vi < V_PER_T; ++vi) {
                    const float u = s_U[t * V_STR + (tv0 + vi * 8)];
                    gdn_vega_mad_mix_h2_f32(S_reg[vi].x, S_reg[vi].y, ku.h[0], u);
                    gdn_vega_mad_mix_h2_f32(S_reg[vi].z, S_reg[vi].w, ku.h[1], u);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int vi = 0; vi < V_PER_T; ++vi) {
        *reinterpret_cast<float4 *>(s_out + (tv0 + vi * 8) * D + td) = S_reg[vi];
    }
#else
    GGML_UNUSED(a);
#endif // defined(__gfx900__)
}
#endif // defined(GGML_USE_HIP)

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head,
    vega_c32_v32
};

template <typename T>
static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (info.cc == GGML_CUDA_CC_VEGA) {
        static const bool vega_chunked_enabled = []() {
            const char * env = getenv("GGML_HIP_GDN_CHUNKED");
            return !(env && env[0] == '0' && env[1] == '\0');
        }();
        return vega_chunked_enabled ? gdn_path::vega_c32_v32 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<T, 16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<T, 16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<T, 16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<T, 16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

template <typename T>
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args<T> & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (path == gdn_path::vega_c32_v32) {
        gdn_vega_c16_v32<T><<<a.H * a.n_seqs * 4, dim3(64, 4), 0, stream>>>(a);
    } else {
        gdn_single<T, 16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
    }
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<T, 16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<T, 16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<T, 16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template bool ggml_cuda_gdn_mma_supported<float>(int, const ggml_cuda_gdn_mma_args<float> &);
template bool ggml_cuda_gdn_mma_supported<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &);
template bool ggml_cuda_gdn_mma_launch<float>(int, const ggml_cuda_gdn_mma_args<float> &, cudaStream_t);
template bool ggml_cuda_gdn_mma_launch<nv_bfloat16>(int, const ggml_cuda_gdn_mma_args<nv_bfloat16> &, cudaStream_t);
