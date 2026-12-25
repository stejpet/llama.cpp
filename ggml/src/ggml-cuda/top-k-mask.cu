#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-mask.cuh"
#include "convert.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

#if defined(GGML_USE_HIP)
static bool ggml_hip_topk_rows_bitonic_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_HIP_TOPK_ROWS_BITONIC");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

static __device__ __forceinline__ void tkr_wave64_bitonic_merge(uint64_t & val, int lane, bool asc) {
#pragma unroll
    for (int j = 32; j > 0; j >>= 1) {
        const uint32_t lo_o = __shfl_xor((uint32_t) val, j, 64);
        const uint32_t hi_o = __shfl_xor((uint32_t) (val >> 32), j, 64);
        const uint64_t other = ((uint64_t) hi_o << 32) | lo_o;
        const bool is_hi = (lane & j) != 0;
        const bool want_max = asc ? is_hi : !is_hi;
        val = want_max ? (val > other ? val : other) : (val < other ? val : other);
    }
}

static __device__ __forceinline__ void tkr_wave64_bitonic_sort(uint64_t & val, int lane, bool final_asc) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint32_t lo_o = __shfl_xor((uint32_t) val, j, 64);
            const uint32_t hi_o = __shfl_xor((uint32_t) (val >> 32), j, 64);
            const uint64_t other = ((uint64_t) hi_o << 32) | lo_o;
            const bool is_hi = (lane & j) != 0;
            const bool want_max = dir ? is_hi : !is_hi;
            val = want_max ? (val > other ? val : other) : (val < other ? val : other);
        }
    }
    tkr_wave64_bitonic_merge(val, lane, final_asc);
}
#endif

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
// the picks are listed in pick order, as in the grouped kernel: the order of top_k is unspecified and the list order
// is the order of the attention sums
template <typename T, bool allow_bitonic = true, bool DUAL_F16 = false>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        half * dst_f16 = nullptr, const int64_t sd1_f = 0, const int64_t sd2_f = 0, const int64_t sd3_f = 0) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    // the picks of the row, plus cached per-pick rank and liveness in LDS
    extern __shared__ int32_t smem_tkr[];
    int32_t * picks = smem_tkr;
    int32_t * ranks = smem_tkr + n_top;
    int32_t * lives = smem_tkr + 2*n_top;
    __shared__ int32_t perm_ok;

    const int nt = int(n_top);
    if (threadIdx.x == 0) {
        perm_ok = (n_top == n_pick) ? 1 : 0;
    }
    for (int j = threadIdx.x; j < nt; j += blockDim.x) {
        const int32_t p = top_k_row[int64_t(j)*sk0];
        picks[j] = p;
        ranks[j] = -1; // reuse as seen-marker for O(1) permutation check when n_top == n_pick
    }
    __syncthreads();

    if (n_top == n_pick) {
        for (int j = threadIdx.x; j < nt; j += blockDim.x) {
            const int32_t p = picks[j];
            if (p >= 0 && p < nt) {
                ranks[p] = 1;
            } else {
                perm_ok = 0;
            }
        }
        __syncthreads();
        for (int j = threadIdx.x; j < nt; j += blockDim.x) {
            if (ranks[j] != 1) {
                perm_ok = 0;
            }
        }
        __syncthreads();
    }

    // Compute per-pick rank and liveness ONCE per pick (not n_blk times per block!)
#if defined(GGML_USE_HIP)
    __shared__ uint64_t tkr_keys[512];
    const bool use_bitonic512 = allow_bitonic && !perm_ok && nt > 1 && nt <= 512 && blockDim.x == 512 && ggml_cuda_get_physical_warp_size() == 64;
    if (use_bitonic512) {
        const int tid  = threadIdx.x;
        const int lane = tid & 63;
        uint64_t val = ~0ULL;
        if (tid < nt) {
            const uint32_t p_ord = ((uint32_t) picks[tid]) ^ 0x80000000u;
            val = ((uint64_t) p_ord << 32) | (uint32_t) tid;
        }
        // Stages k = 2..64 in wave64 registers (0 barriers)
        tkr_wave64_bitonic_sort(val, lane, ((tid & 64) == 0));
        tkr_keys[tid] = val;
        __syncthreads();

        // Stage k = 128
        {
            const uint64_t a = tkr_keys[tid];
            const uint64_t b = tkr_keys[tid ^ 64];
            const bool asc = ((tid & 128) == 0);
            const bool want_max = asc ? ((tid & 64) != 0) : ((tid & 64) == 0);
            val = want_max ? (a > b ? a : b) : (a < b ? a : b);
            tkr_wave64_bitonic_merge(val, lane, asc);
            tkr_keys[tid] = val;
            __syncthreads();
        }
        // Stage k = 256
        {
            const bool asc = ((tid & 256) == 0);
            {
                const uint64_t a = tkr_keys[tid];
                const uint64_t b = tkr_keys[tid ^ 128];
                const bool want_max = asc ? ((tid & 128) != 0) : ((tid & 128) == 0);
                val = want_max ? (a > b ? a : b) : (a < b ? a : b);
                __syncthreads();
                tkr_keys[tid] = val;
                __syncthreads();
            }
            {
                const uint64_t a = tkr_keys[tid];
                const uint64_t b = tkr_keys[tid ^ 64];
                const bool want_max = asc ? ((tid & 64) != 0) : ((tid & 64) == 0);
                val = want_max ? (a > b ? a : b) : (a < b ? a : b);
            }
            tkr_wave64_bitonic_merge(val, lane, asc);
            tkr_keys[tid] = val;
            __syncthreads();
        }
        // Stage k = 512 (final ascending)
        {
#pragma unroll
            for (int j = 256; j >= 64; j >>= 1) {
                const uint64_t a = tkr_keys[tid];
                const uint64_t b = tkr_keys[tid ^ j];
                const bool is_hi = (tid & j) != 0;
                val = is_hi ? (a > b ? a : b) : (a < b ? a : b);
                if (j > 64) {
                    __syncthreads();
                    tkr_keys[tid] = val;
                    __syncthreads();
                }
            }
            tkr_wave64_bitonic_merge(val, lane, true);
        }
        if (tid < nt) {
            const uint32_t orig_k = (uint32_t) (val & 0xFFFFFFFFu);
            ranks[orig_k] = tid;
            const int32_t p = picks[tid];
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[int64_t(p)*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            lives[tid] = live ? 1 : 0;
        }
    } else
#endif
    for (int k = threadIdx.x; k < nt; k += blockDim.x) {
        const int32_t p = picks[k];
        int32_t r;
        if (perm_ok) {
            r = p;
        } else {
            r = 0;
            int j = 0;
            for (; j + 3 < nt; j += 4) {
                const int32_t pj0 = picks[j + 0];
                const int32_t pj1 = picks[j + 1];
                const int32_t pj2 = picks[j + 2];
                const int32_t pj3 = picks[j + 3];
                r += (pj0 < p || (pj0 == p && (j + 0) < k));
                r += (pj1 < p || (pj1 == p && (j + 1) < k));
                r += (pj2 < p || (pj2 == p && (j + 2) < k));
                r += (pj3 < p || (pj3 == p && (j + 3) < k));
            }
            for (; j < nt; ++j) {
                const int32_t pj = picks[j];
                r += (pj < p || (pj == p && j < k));
            }
        }
        bool live = p >= 0 && p < n_pick;
        if (live && score) {
            live = score[int64_t(p)*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
        }
        ranks[k] = r;
        lives[k] = live ? 1 : 0;
    }
    __syncthreads();

    const int64_t top_blk = n_top * n_blk;
    const int64_t top_blk_extra = top_blk + n_extra;
    for (int64_t e = threadIdx.x; e < n_res; e += blockDim.x) {
        int32_t c = -1;
        int64_t d = e;
        if (e < top_blk) {
            const int64_t k = e / n_blk;
            const int64_t m = e - k * n_blk;
            d = int64_t(ranks[k]) * n_blk + m;
            if (lives[k]) {
                const int32_t p = picks[k];
                c = blocks ? blocks[m*sb0 + int64_t(p)*sb1] : p;
            }
        } else if (e < top_blk_extra) {
            c = extra[(e - top_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (DUAL_F16) {
            dst_row[d] = c;
            half * dst_f16_row = dst_f16 + i1*sd1_f + i2*sd2_f + i3*sd3_f;
            dst_f16_row[d] = ggml_cuda_cast<half>(c >= 0 ? 0.0f : -INFINITY);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all + ig*n_pick;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    for (int64_t p = threadIdx.x; p < n_pick; p += block_size) {
        rows_of[p] = 0;
    }
    __syncthreads();

    for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
        const int     j  = k / n_top;
        const int64_t i1 = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p  = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        atomicOr(rows_of + p, 1u << j);
    }
    __syncthreads();

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    __shared__ int warp_count[n_warps];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += block_size) {
        const int64_t  p    = p0 + threadIdx.x;
        const uint32_t rows = p < n_pick ? rows_of[p] : 0;

        const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(rows != 0);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();

        if (rows != 0) {
            const int64_t e0 = (n_listed + before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1)))*n_blk;
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e0 + i, blocks ? blocks[i*sb0 + p*sb1] : (int32_t) p, rows);
            }
        }
        n_listed += total;
    }

    // each row's own extra cells, then the padding
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = k / n_extra;
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group*n_extra + threadIdx.x; e < n_res; e += block_size) {
        emit(e, -1, 0);
    }
}

#if defined(GGML_USE_HIP)
static bool ggml_hip_topk_grouped_lds_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_HIP_TOPK_GROUPED_LDS");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

static __device__ __forceinline__ void tkr_wave64_bitonic_merge_u32(uint32_t & v, const int lane, const bool asc) {
#pragma unroll
    for (int j = 32; j >= 1; j >>= 1) {
        const uint32_t o = __shfl_xor(v, j, 64);
        const bool is_hi = (lane & j) != 0;
        const bool want_max = asc ? is_hi : !is_hi;
        v = want_max ? (v > o ? v : o) : (v < o ? v : o);
    }
}

static __device__ __forceinline__ void tkr_wave64_bitonic_sort_u32(uint32_t & v, const int lane, const bool asc) {
#pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        const bool dir = ((lane & k) == 0) ? asc : !asc;
#pragma unroll
        for (int j = k >> 1; j >= 1; j >>= 1) {
            const uint32_t o = __shfl_xor(v, j, 64);
            const bool is_hi = (lane & j) != 0;
            const bool want_max = dir ? is_hi : !is_hi;
            v = want_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
}

// O(1)-in-n_pick 32-bit LDS bitonic sort + dedup for grouped top_k_rows (n_group * n_top <= 1024, n_group <= 32, n_pick <= 0x07FFFFFF).
// Eliminates O(n_pick) global rows_of_all alloc/zero/atomicOr/scan (4 KiB LDS, 0 B global scratch, 0 spills, bit-exact).
template <typename T, bool DUAL_F16 = false>
__launch_bounds__(512, 2)
static __global__ void top_k_rows_grouped_lds_kernel(
        const int32_t * __restrict__ top_k,
        const float   * __restrict__ score,
        const int32_t * __restrict__ blocks,
        const int32_t * __restrict__ extra,
        T             * __restrict__ dst,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        half * __restrict__ dst_f16 = nullptr, const int64_t sd1_f = 0, const int64_t sd2_f = 0, const int64_t sd3_f = 0) {
    constexpr int BLOCK_SIZE = 512;
    constexpr int MAX_N      = 1024;
    constexpr int WARP_SZ    = 64;
    constexpr int N_WARPS    = BLOCK_SIZE / WARP_SZ;

    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int warp = tid >> 6;

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1 * ne2);

    T * dst_base = dst + i2 * sd2 + i3 * sd3;
    half * dst_f16_grp = nullptr;
    if constexpr (DUAL_F16) {
        dst_f16_grp = dst_f16 + (g * n_group) * sd1_f + i2 * sd2_f + i3 * sd3_f;
    }
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = (c >= 0 && c < n_kv) ? c : -1;
        if constexpr (DUAL_F16) {
            dst_base[g * sd1 + e] = c;
            const half h_zero = __float2half(0.0f);
            const half h_ninf = __float2half(-INFINITY);
            for (int j = 0; j < n_group; ++j) {
                dst_f16_grp[(int64_t) j * sd1_f + e] = (c >= 0 && ((rows >> j) & 1u)) ? h_zero : h_ninf;
            }
        } else if constexpr (std::is_same_v<T, int32_t>) {
            dst_base[g * sd1 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst_base[(g * n_group + j) * sd1 + e] =
                    ggml_cuda_cast<T>((c >= 0 && ((rows >> j) & 1u)) ? 0.0f : -INFINITY);
            }
        }
    };

    __shared__ uint32_t keys[MAX_N];
    __shared__ int      warp_count[N_WARPS];

    const int64_t total_picks = (int64_t) n_group * n_top;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int idx = h * BLOCK_SIZE + tid;
        uint32_t kv = 0xFFFFFFFFu;
        if (idx < total_picks) {
            const int     j  = (int) (idx / n_top);
            const int64_t k  = idx % n_top;
            const int64_t i1 = g * n_group + j;
            if (i1 < ne1) {
                const int32_t p = top_k[k*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
                if (p >= 0 && p < n_pick) {
                    if (!score || score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY) {
                        kv = (((uint32_t) p) << 5) | (uint32_t) j;
                    }
                }
            }
        }
        const int chunk_id = h * N_WARPS + warp;
        tkr_wave64_bitonic_sort_u32(kv, lane, (chunk_id & 1) == 0);
        keys[idx] = kv;
    }
    __syncthreads();

    for (int size = 128; size <= MAX_N; size <<= 1) {
        for (int stride = size >> 1; stride >= 64; stride >>= 1) {
            const int pos = 2 * tid - (tid & (stride - 1));
            const int i0  = pos;
            const int i1  = pos + stride;
            const bool asc = ((i0 & size) == 0);
            const uint32_t a = keys[i0];
            const uint32_t b = keys[i1];
            const bool swap_ab = asc ? (a > b) : (a < b);
            keys[i0] = swap_ab ? b : a;
            keys[i1] = swap_ab ? a : b;
            __syncthreads();
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int idx = h * BLOCK_SIZE + tid;
            const bool asc = ((idx & size) == 0);
            uint32_t kv = keys[idx];
            tkr_wave64_bitonic_merge_u32(kv, lane, asc);
            keys[idx] = kv;
        }
        __syncthreads();
    }

    int64_t n_listed = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int idx = h * BLOCK_SIZE + tid;
        const uint32_t kv = keys[idx];
        const bool valid = (kv != 0xFFFFFFFFu);
        const uint32_t pk = kv >> 5;
        const bool is_first = valid && (idx == 0 || (keys[idx - 1] >> 5) != pk);

        uint32_t rows = 0;
        if (is_first) {
            rows = 1u << (kv & 31u);
            for (int r = idx + 1; r < MAX_N && (keys[r] >> 5) == pk; ++r) {
                rows |= 1u << (keys[r] & 31u);
            }
        }

        const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(is_first);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
#pragma unroll
        for (int w = 0; w < N_WARPS; ++w) {
            before += (w < warp) ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();

        if (is_first) {
            const int32_t p = (int32_t) pk;
            const int64_t e0 = (n_listed + before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1))) * n_blk;
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e0 + i, blocks ? blocks[i*sb0 + (int64_t) p * sb1] : p, rows);
            }
        }
        n_listed += total;
    }

    const int64_t e_extra = n_listed * n_blk;
    for (int64_t k = tid; k < n_group * n_extra; k += BLOCK_SIZE) {
        const int     j  = (int) (k / n_extra);
        const int64_t i1 = g * n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group * n_extra + tid; e < n_res; e += BLOCK_SIZE) {
        emit(e, -1, 0);
    }
}
#endif

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(n_groups <= INT_MAX);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

#if defined(GGML_USE_HIP)
    if (ggml_hip_topk_grouped_lds_enabled() &&
            ggml_cuda_info().devices[ctx.device].warp_size == 64 &&
            n_group >= 1 && n_group <= 32 && top_k->ne[0] > 0 &&
            (int64_t) n_group * top_k->ne[0] <= 1024 && n_pick <= 0x07FFFFFF) {
        const dim3 block_dims(512, 1, 1);
        const dim3 grid_dims(n_groups, 1, 1);
        top_k_rows_grouped_lds_kernel<T><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (T *) dst->data,
                n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
                top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
                dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
        return;
    }
#endif

    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_pick);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data, rows_of.get(),
            n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

#if defined(GGML_USE_HIP)
    const int block_size = (top_k->ne[0] > 256 || (ggml_hip_topk_rows_bitonic_enabled() && top_k->ne[0] > 1 && top_k->ne[0] <= 512 && top_k->ne[0] != n_pick))
        ? 512 : 256;
#else
    const int block_size = top_k->ne[0] > 256 ? 512 : 256;
#endif

    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const size_t smem = 3*top_k->ne[0]*sizeof(int32_t);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

#if defined(GGML_USE_HIP)
    if (!ggml_hip_topk_rows_bitonic_enabled()) {
        ggml_cuda_kernel_launch(top_k_rows_kernel<T, false>, launch_params,
                (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (T *) dst->data,
                n_res, dst->ne[1], dst->ne[2], n_kv,
                top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
                dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            (half *) nullptr, (int64_t) 0, (int64_t) 0, (int64_t) 0);
        return;
    }
#endif
    ggml_cuda_kernel_launch(top_k_rows_kernel<T, true>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            (half *) nullptr, (int64_t) 0, (int64_t) 0, (int64_t) 0);
}


#if defined(GGML_USE_HIP)
static bool ggml_hip_topk_rows_dual_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_TOPK_ROWS_DUAL");
        return e ? atoi(e) != 0 : true;
    }();
    return enabled;
}

bool ggml_cuda_op_top_k_rows_dual(ggml_backend_cuda_context & ctx, ggml_tensor * dst_i32, ggml_tensor * dst_f16) {
    if (!ggml_hip_topk_rows_dual_enabled()) {
        return false;
    }
    if (dst_i32->type != GGML_TYPE_I32 || dst_f16->type != GGML_TYPE_F16) {
        return false;
    }
    if (dst_i32->nb[0] != sizeof(int32_t) || dst_f16->nb[0] != sizeof(half)) {
        return false;
    }
    for (int s = 0; s < 4; ++s) {
        if (dst_i32->src[s] != dst_f16->src[s]) {
            return false;
        }
    }
    const int32_t n_kv    = ggml_get_op_params_i32(dst_i32, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group = ggml_get_op_params_i32(dst_i32, GGML_INTERNAL_OP_PARAMS + 1);
    if (n_kv != ggml_get_op_params_i32(dst_f16, GGML_INTERNAL_OP_PARAMS + 0) ||
            n_group != ggml_get_op_params_i32(dst_f16, GGML_INTERNAL_OP_PARAMS + 1)) {
        return false;
    }
    if (dst_i32->ne[0] != dst_f16->ne[0] || dst_i32->ne[2] != dst_f16->ne[2] || dst_i32->ne[3] != dst_f16->ne[3]) {
        return false;
    }

    const ggml_tensor * top_k  = dst_i32->src[0];
    const ggml_tensor * score  = dst_i32->src[1];
    const ggml_tensor * blocks = dst_i32->src[2];
    const ggml_tensor * extra  = dst_i32->src[3];
    const int64_t n_res  = dst_i32->ne[0];
    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    if (n_group > 1) {
        if (dst_f16->ne[1] != dst_i32->ne[1] * n_group) {
            return false;
        }
        const int64_t n_grp1   = (top_k->ne[1] + n_group - 1) / n_group;
        const int64_t n_groups = n_grp1 * top_k->ne[2] * top_k->ne[3];
        if (!ggml_hip_topk_grouped_lds_enabled() ||
                ggml_cuda_info().devices[ctx.device].warp_size != 64 ||
                n_group > 32 || top_k->ne[0] <= 0 ||
                (int64_t) n_group * top_k->ne[0] > 1024 || n_pick > 0x07FFFFFF || n_groups > INT_MAX) {
            return false;
        }
        const dim3 block_dims(512, 1, 1);
        const dim3 grid_dims(n_groups, 1, 1);
        top_k_rows_grouped_lds_kernel<int32_t, true><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (int32_t *) dst_i32->data,
                n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
                top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
                dst_i32->nb[1]/sizeof(int32_t), dst_i32->nb[2]/sizeof(int32_t), dst_i32->nb[3]/sizeof(int32_t),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
                (half *) dst_f16->data,
                dst_f16->nb[1]/sizeof(half), dst_f16->nb[2]/sizeof(half), dst_f16->nb[3]/sizeof(half));
        return true;
    }

    if (dst_i32->ne[1] != dst_f16->ne[1]) {
        return false;
    }
    const bool use_bitonic = ggml_hip_topk_rows_bitonic_enabled();
    const int block_size = (top_k->ne[0] > 256 || (use_bitonic && top_k->ne[0] > 1 && top_k->ne[0] <= 512 && top_k->ne[0] != n_pick))
        ? 512 : 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst_i32), 1, 1);
    const size_t smem = 3 * top_k->ne[0] * sizeof(int32_t);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, smem, ctx.stream());

    if (!use_bitonic) {
        ggml_cuda_kernel_launch(top_k_rows_kernel<int32_t, false, true>, launch_params,
                (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (int32_t *) dst_i32->data,
                n_res, dst_i32->ne[1], dst_i32->ne[2], n_kv,
                top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
                dst_i32->nb[1]/sizeof(int32_t), dst_i32->nb[2]/sizeof(int32_t), dst_i32->nb[3]/sizeof(int32_t),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
                (half *) dst_f16->data,
                dst_f16->nb[1]/sizeof(half), dst_f16->nb[2]/sizeof(half), dst_f16->nb[3]/sizeof(half));
    } else {
        ggml_cuda_kernel_launch(top_k_rows_kernel<int32_t, true, true>, launch_params,
                (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (int32_t *) dst_i32->data,
                n_res, dst_i32->ne[1], dst_i32->ne[2], n_kv,
                top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
                dst_i32->nb[1]/sizeof(int32_t), dst_i32->nb[2]/sizeof(int32_t), dst_i32->nb[3]/sizeof(int32_t),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
                extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
                (half *) dst_f16->data,
                dst_f16->nb[1]/sizeof(half), dst_f16->nb[2]/sizeof(half), dst_f16->nb[3]/sizeof(half));
    }
    return true;
}
#endif

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
