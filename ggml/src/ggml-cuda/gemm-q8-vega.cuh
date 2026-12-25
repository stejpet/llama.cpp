#pragma once

// Fused Vega 10 (gfx900) Rapid Packed Math (v_pk_fma_f16) Q8_0 x F32 -> F32 GEMM.
// Eliminates dequantize_block_q8_0_f16_wave64, convert<f32,f16>, convert<f16,f32>,
// rocBLAS Tensile tail-N (MT32x32x24) / M=8192 (MT64x64x32) cliffs, and temporary FP16 allocations.
// Flushes half2 partial accumulators into FP32 via v_mad_mix_f32 every 4*BK = 128 K-elements (0 spills).

#if defined(GGML_USE_HIP)

#include "common.cuh"
#include "common-math.cuh"
#include "ggml-common.h"

#if defined(__gfx900__)
static __device__ __forceinline__ half2 q8g_u32_to_h2(const uint32_t u) {
    union { uint32_t u32; half2 h2; } v;
    v.u32 = u;
    return v.h2;
}

static __device__ __forceinline__ half2 q8g_pkrtz(const float a, const float b) {
    union { decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) v; half2 h; } r;
    r.v = __builtin_amdgcn_cvt_pkrtz(a, b);
    return r.h;
}

static __device__ __forceinline__ void q8g_dequant_8(const uint2 qs8, const half d, half2 out[4]) {
    const half2 dh   = __half2half2(d);
    const half2 bias = __hmul2(__float2half2_rn(-1152.0f), dh);
    const uint32_t u0 = qs8.x ^ 0x80808080u;
    const uint32_t u1 = qs8.y ^ 0x80808080u;
    out[0] = __hfma2(q8g_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u)), dh, bias);
    out[1] = __hfma2(q8g_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u)), dh, bias);
    out[2] = __hfma2(q8g_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u)), dh, bias);
    out[3] = __hfma2(q8g_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u)), dh, bias);
}

static __device__ __forceinline__ void q8g_cvt_f32_8(const float4 v0, const float4 v1, half2 out[4]) {
    out[0] = q8g_pkrtz(v0.x, v0.y);
    out[1] = q8g_pkrtz(v0.z, v0.w);
    out[2] = q8g_pkrtz(v1.x, v1.y);
    out[3] = q8g_pkrtz(v1.z, v1.w);
}

static __device__ __forceinline__ void q8g_swizzle_tile(int & bx, int & by, const int grid_m, const int grid_n) {
    constexpr int GROUP_M = 8;
    const int linear = blockIdx.y * grid_m + blockIdx.x;
    const int blocks_per_group = GROUP_M * grid_n;
    const int group_id = linear / blocks_per_group;
    const int first_m = group_id * GROUP_M;
    const int gm = min(grid_m - first_m, GROUP_M);
    const int rem = linear - group_id * blocks_per_group;
    bx = first_m + (rem % gm);
    by = rem / gm;
}
#endif // __gfx900__

// 1. 128x128x32 (512 threads, double-buffered LDS, flush every 128 K, L2 swizzle + optional K-stagger) -> 0 spills
template <bool STAGGER = false>
__launch_bounds__(512, 1)
static __global__ void gemm_q8_0_f32_tn_128x128x32_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K) {
#if defined(__gfx900__)
    int bx, by;
    q8g_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int tid  = threadIdx.x;
    const int tx   = tid & 15;
    const int ty   = tid >> 4;
    const int n_kb = K >> 5;

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc[8][4] = {};
    half2 p[8][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2; // 0..127
    const int lane = tid & 3;  // 0..3
    const int lc   = lane * 4;
    const int gm   = bx * 128 + lr;
    const int gn   = by * 128 + lr;

    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_kb * sizeof(block_q8_0);
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) K;
    const int shift = (STAGGER && n_kb > 0) ? (((bx >> 2) * 11 + by * 5) % n_kb) : 0;
    auto get_kb = [&](int it) {
        if constexpr (!STAGGER) { return it; }
        int o = it + shift;
        if (o >= n_kb) o -= n_kb;
        return o;
    };

    if (n_kb > 0) {
        const int kb0 = get_kb(0);
        const size_t aoff0 = (size_t) kb0 * sizeof(block_q8_0);
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (gm < M) {
            d0 = *reinterpret_cast<const half *>(a_row + aoff0);
            q0 = *reinterpret_cast<const uint2 *>(a_row + aoff0 + 2 + lane * 8);
        }
        if (gn < N) {
            const float * bp0 = b_row + (size_t) (kb0 << 5) + lane * 8;
            b0 = *reinterpret_cast<const float4 *>(bp0);
            b1 = *reinterpret_cast<const float4 *>(bp0 + 4);
        }
        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int kb = 0; kb < n_kb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (kb + 1 < n_kb) {
            const int kb_n = get_kb(kb + 1);
            const size_t aoff = (size_t) kb_n * sizeof(block_q8_0);
            if (gm < M) {
                d0 = *reinterpret_cast<const half *>(a_row + aoff);
                q0 = *reinterpret_cast<const uint2 *>(a_row + aoff + 2 + lane * 8);
            }
            if (gn < N) {
                const float * bp = b_row + (size_t) (kb_n << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 va0[2], va1[2], vb[2];
        va0[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
        va1[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4 + 64]);
        vb[0]  = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va0[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
                va1[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4 + 64]);
                vb[(kk + 1) & 1]  = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty * 4]);
            }
            const half2 * av0 = reinterpret_cast<const half2 *>(&va0[kk & 1]);
            const half2 * av1 = reinterpret_cast<const half2 *>(&va1[kk & 1]);
            const half2 * bv  = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av0[i], bv[j], p[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i + 4][j] = __hfma2(av1[i], bv[j], p[i + 4][j]);
        }

        if ((kb & 3) == 3 || kb + 1 == n_kb) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (kb + 1 < n_kb) {
            half2 ah[4], bh[4];
            q8g_dequant_8(q0, d0, ah);
            q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr] = ah[c];
                Bs[nxt][lc + c][lr] = bh[c];
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = bx * 128 + tx * 4 + i;
                const int r1 = r0 + 64;
                if (r0 < M) C[(size_t) col * M + r0] = acc[i][j];
                if (r1 < M) C[(size_t) col * M + r1] = acc[i + 4][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K);
#endif
}

// 2. 128x64x32 (256 threads, double-buffered LDS, flush every 128 K, Split-K + K-stagger, single-buf va1 -> 0 spills!)
template <int SPLIT_K = 1, bool STAGGER = false>
__launch_bounds__(256, 2)
static __global__ void gemm_q8_0_f32_tn_128x64x32_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K) {
#if defined(__gfx900__)
    int bx, by;
    if constexpr (SPLIT_K == 1) { q8g_swizzle_tile(bx, by, gridDim.x, gridDim.y); }
    else { bx = blockIdx.x; by = blockIdx.y; }
    const int bz   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int tx   = tid & 15;
    const int ty   = tid >> 4;
    const int n_kb = K >> 5;
    const int kb_start = (SPLIT_K > 1) ? ((bz * n_kb) / SPLIT_K) : 0;
    const int kb_end   = (SPLIT_K > 1) ? (((bz + 1) * n_kb) / SPLIT_K) : n_kb;
    const int n_it     = kb_end - kb_start;
    if (n_it <= 0) return;
    const int shift = STAGGER ? ((bx * 7 + by * 5 + bz * 3) % n_it) : 0;
    auto get_kb = [&](int it) {
        if constexpr (!STAGGER) { return kb_start + it; }
        int o = it + shift;
        if (o >= n_it) o -= n_it;
        return kb_start + o;
    };

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][68];

    float acc[8][4] = {};
    half2 p[8][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2; // 0..63
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm0  = bx * 128 + lr;
    const int gm1  = gm0 + 64;
    const int gn   = by * 64 + lr;

    const size_t row_bytes = (size_t) n_kb * sizeof(block_q8_0);
    const char * a_row0 = reinterpret_cast<const char *>(A_void) + (size_t) min(gm0, M - 1) * row_bytes;
    const char * a_row1 = reinterpret_cast<const char *>(A_void) + (size_t) min(gm1, M - 1) * row_bytes;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) K;

    {
        const int kb0 = get_kb(0);
        const size_t aoff0 = (size_t) kb0 * sizeof(block_q8_0);
        half d0 = __float2half(0.0f), d1 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0), q1 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (gm0 < M) { d0 = *reinterpret_cast<const half *>(a_row0 + aoff0); q0 = *reinterpret_cast<const uint2 *>(a_row0 + aoff0 + 2 + lane * 8); }
        if (gm1 < M) { d1 = *reinterpret_cast<const half *>(a_row1 + aoff0); q1 = *reinterpret_cast<const uint2 *>(a_row1 + aoff0 + 2 + lane * 8); }
        if (gn < N)  {
            const float * bp0 = b_row + (size_t) (kb0 << 5) + lane * 8;
            b0 = *reinterpret_cast<const float4 *>(bp0);
            b1 = *reinterpret_cast<const float4 *>(bp0 + 4);
        }
        half2 ah0[4], ah1[4], bh[4];
        q8g_dequant_8(q0, d0, ah0);
        q8g_dequant_8(q1, d1, ah1);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr]      = ah0[c];
            As[0][lc + c][lr + 64] = ah1[c];
            Bs[0][lc + c][lr]      = bh[c];
        }
    }
    __syncthreads();

    for (int it = 0; it < n_it; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        half d0 = __float2half(0.0f), d1 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0), q1 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (it + 1 < n_it) {
            const int kb_n = get_kb(it + 1);
            const size_t aoff = (size_t) kb_n * sizeof(block_q8_0);
            if (gm0 < M) { d0 = *reinterpret_cast<const half *>(a_row0 + aoff); q0 = *reinterpret_cast<const uint2 *>(a_row0 + aoff + 2 + lane * 8); }
            if (gm1 < M) { d1 = *reinterpret_cast<const half *>(a_row1 + aoff); q1 = *reinterpret_cast<const uint2 *>(a_row1 + aoff + 2 + lane * 8); }
            if (gn < N)  {
                const float * bp = b_row + (size_t) (kb_n << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 va0[2], vb[2];
        va0[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
        vb[0]  = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 va1 = *reinterpret_cast<const uint4 *>(&As[cur][kk][tx * 4 + 64]);
            if (kk + 1 < 16) {
                va0[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
                vb[(kk + 1) & 1]  = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty * 4]);
            }
            const half2 * av0 = reinterpret_cast<const half2 *>(&va0[kk & 1]);
            const half2 * av1 = reinterpret_cast<const half2 *>(&va1);
            const half2 * bv  = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av0[i], bv[j], p[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i + 4][j] = __hfma2(av1[i], bv[j], p[i + 4][j]);
        }

        if ((it & 3) == 3 || it + 1 == n_it) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (it + 1 < n_it) {
            half2 ah0[4], ah1[4], bh[4];
            q8g_dequant_8(q0, d0, ah0);
            q8g_dequant_8(q1, d1, ah1);
            q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr]      = ah0[c];
                As[nxt][lc + c][lr + 64] = ah1[c];
                Bs[nxt][lc + c][lr]      = bh[c];
            }
            __syncthreads();
        }
    }

    float * C_out = (SPLIT_K > 1) ? (C + (size_t) bz * (size_t) M * (size_t) N) : C;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 64 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = bx * 128 + tx * 4 + i;
                const int r1 = r0 + 64;
                if (r0 < M) C_out[(size_t) col * M + r0] = acc[i][j];
                if (r1 < M) C_out[(size_t) col * M + r1] = acc[i + 4][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K);
#endif
}

// 3. 64x64x32 (256 threads, double-buffered LDS, flush every 128 K, SplitK + K-stagger) -> 0 spills
template <int SPLIT_K, bool STAGGER = false>
__launch_bounds__(256, 3)
static __global__ void gemm_q8_0_f32_tn_64x64x32_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K) {
#if defined(__gfx900__)
    int bx, by;
    if constexpr (SPLIT_K == 1) { q8g_swizzle_tile(bx, by, gridDim.x, gridDim.y); }
    else { bx = blockIdx.x; by = blockIdx.y; }
    const int bz   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int tx   = tid & 15;
    const int ty   = tid >> 4;
    const int n_kb = K >> 5;
    const int kb_per_split = n_kb / SPLIT_K;
    const int kb_start = bz * kb_per_split;
    const int kb_end   = (bz == SPLIT_K - 1) ? n_kb : (kb_start + kb_per_split);

    __shared__ half2 As[2][16][68];
    __shared__ half2 Bs[2][16][68];

    float acc[4][4] = {};
    half2 p[4][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2;
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm   = bx * 64 + lr;
    const int gn   = by * 64 + lr;

    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_kb * sizeof(block_q8_0);
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) K;
    const int n_it = kb_end - kb_start;
    const int shift = (STAGGER && n_it > 0) ? ((bx * 7 + by * 5 + bz * 3) % n_it) : 0;
    auto get_kb = [&](int it) {
        if constexpr (!STAGGER) { return kb_start + it; }
        int o = it + shift;
        if (o >= n_it) o -= n_it;
        return kb_start + o;
    };

    if (n_it > 0) {
        const int kb0 = get_kb(0);
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (gm < M) {
            const char * blk = a_row + (size_t) kb0 * sizeof(block_q8_0);
            d0 = *reinterpret_cast<const half *>(blk);
            q0 = *reinterpret_cast<const uint2 *>(blk + 2 + lane * 8);
        }
        if (gn < N) {
            const float * bp = b_row + (size_t) (kb0 << 5) + lane * 8;
            b0 = *reinterpret_cast<const float4 *>(bp);
            b1 = *reinterpret_cast<const float4 *>(bp + 4);
        }
        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int it = 0; it < n_it; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (it + 1 < n_it) {
            const int kb_n = get_kb(it + 1);
            if (gm < M) {
                const char * blk = a_row + (size_t) kb_n * sizeof(block_q8_0);
                d0 = *reinterpret_cast<const half *>(blk);
                q0 = *reinterpret_cast<const uint2 *>(blk + 2 + lane * 8);
            }
            if (gn < N) {
                const float * bp = b_row + (size_t) (kb_n << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 va[2], vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty * 4]);
            }
            const half2 * av = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }

        if ((it & 3) == 3 || it + 1 == n_it) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (it + 1 < n_it) {
            half2 ah[4], bh[4];
            q8g_dequant_8(q0, d0, ah);
            q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr] = ah[c];
                Bs[nxt][lc + c][lr] = bh[c];
            }
            __syncthreads();
        }
    }

    float * C_out = (SPLIT_K > 1) ? (C + (size_t) bz * (size_t) M * (size_t) N) : C;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 64 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = bx * 64 + tx * 4 + i;
                if (row < M) C_out[(size_t) col * M + row] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K);
#endif
}


// 4. Prefill-only fused MUL_MAT(w_up [K, 4*M_out] Q8_0, lo [K, N] F32) -> DSV4_HC_PRE_GATED(xn_3d, gate_3d)
// Deletes the dead 16 MiB gate F32 HBM2 write+read per sublayer (-12.6 GB/PP2K, 0 B spill, bit-exact).
__launch_bounds__(256, 2)
static __global__ void gemm_q8_0_f32_hc_pre_gated_64x64_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        const float * __restrict__ xn,
        float * __restrict__ dst,
        const int M_out, const int N, const int K,
        const int sb1,
        const int sx1, const int sx2,
        const int sd1,
        const float scale) {
#if defined(__gfx900__)
    int bx, by;
    q8g_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int tid  = threadIdx.x;
    const int tx   = tid & 15;
    const int ty   = tid >> 4;
    const int n_kb = K >> 5;

    __shared__ half2 As[2][16][68];
    __shared__ half2 Bs[2][16][68];

    const int lr   = tid >> 2; // 0..63
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm_local = bx * 64 + lr;
    const int gn       = by * 64 + lr;
    const size_t row_bytes = (size_t) n_kb * sizeof(block_q8_0);
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;
    const half2 z2 = __float2half2_rn(0.0f);

    float mixed_acc[4][4] = {};
    const int row0 = bx * 64 + tx * 4;

    for (int ih = 0; ih < 4; ++ih) {
        const int gm_full = ih * M_out + gm_local;
        const char * a_row = reinterpret_cast<const char *>(A_void) + (size_t) min(gm_full, 4 * M_out - 1) * row_bytes;

        if (n_kb > 0) {
            half d0 = __float2half(0.0f);
            uint2 q0 = make_uint2(0, 0);
            float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
            if (gm_local < M_out) {
                d0 = *reinterpret_cast<const half *>(a_row);
                q0 = *reinterpret_cast<const uint2 *>(a_row + 2 + lane * 8);
            }
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_row + lane * 8);
                b1 = *reinterpret_cast<const float4 *>(b_row + lane * 8 + 4);
            }
            half2 ah[4], bh[4];
            q8g_dequant_8(q0, d0, ah);
            q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[0][lc + c][lr] = ah[c];
                Bs[0][lc + c][lr] = bh[c];
            }
        }
        __syncthreads();

        float acc[4][4] = {};
        half2 p[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) p[i][j] = z2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            half d0 = __float2half(0.0f);
            uint2 q0 = make_uint2(0, 0);
            float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
            if (kb + 1 < n_kb) {
                if (gm_local < M_out) {
                    const char * blk = a_row + (size_t) (kb + 1) * sizeof(block_q8_0);
                    d0 = *reinterpret_cast<const half *>(blk);
                    q0 = *reinterpret_cast<const uint2 *>(blk + 2 + lane * 8);
                }
                if (gn < N) {
                    const float * bp = b_row + (size_t) ((kb + 1) << 5) + lane * 8;
                    b0 = *reinterpret_cast<const float4 *>(bp);
                    b1 = *reinterpret_cast<const float4 *>(bp + 4);
                }
            }

            uint4 va[2], vb[2];
            va[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
            vb[0] = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                if (kk + 1 < 16) {
                    va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
                    vb[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty * 4]);
                }
                const half2 * av = reinterpret_cast<const half2 *>(&va[kk & 1]);
                const half2 * bv = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
            }

            if ((kb & 3) == 3 || kb + 1 == n_kb) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                        p[i][j] = z2;
                    }
            }

            if (kb + 1 < n_kb) {
                half2 ah[4], bh[4];
                q8g_dequant_8(q0, d0, ah);
                q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    As[nxt][lc + c][lr] = ah[c];
                    Bs[nxt][lc + c][lr] = bh[c];
                }
                __syncthreads();
            }
        }

        const float * xn_ih = xn + (size_t) ih * (size_t) sx1 + row0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = by * 64 + ty * 4 + j;
            if (col < N) {
                if (row0 + 3 < M_out) {
                    const float4 xv = *reinterpret_cast<const float4 *>(xn_ih + (size_t) col * (size_t) sx2);
                    mixed_acc[0][j] += xv.x * __builtin_amdgcn_rcpf(1.0f + __expf(-acc[0][j]));
                    mixed_acc[1][j] += xv.y * __builtin_amdgcn_rcpf(1.0f + __expf(-acc[1][j]));
                    mixed_acc[2][j] += xv.z * __builtin_amdgcn_rcpf(1.0f + __expf(-acc[2][j]));
                    mixed_acc[3][j] += xv.w * __builtin_amdgcn_rcpf(1.0f + __expf(-acc[3][j]));
                } else {
                    const float * xp = xn_ih + (size_t) col * (size_t) sx2;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (row0 + i < M_out) {
                            mixed_acc[i][j] += xp[i] * __builtin_amdgcn_rcpf(1.0f + __expf(-acc[i][j]));
                        }
                    }
                }
            }
        }
        if (ih < 3) {
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 64 + ty * 4 + j;
        if (col < N) {
            if (row0 + 3 < M_out) {
                *reinterpret_cast<float4 *>(dst + (size_t) col * (size_t) sd1 + row0) = make_float4(
                    mixed_acc[0][j] * scale,
                    mixed_acc[1][j] * scale,
                    mixed_acc[2][j] * scale,
                    mixed_acc[3][j] * scale);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (row0 + i < M_out) {
                        dst[(size_t) col * (size_t) sd1 + row0 + i] = mixed_acc[i][j] * scale;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, xn, dst, M_out, N, K, sb1, sx1, sx2, sd1, scale);
#endif
}





#if defined(__gfx900__)
static __device__ __forceinline__ int q8g_pin_v(int x) {
    asm volatile("" : "+v"(x));
    return x;
}
static __device__ __forceinline__ float q8g_h2_sum_asm(half2 p) {
    float s = 0.0f;
    ggml_gfx900_acc_half2_f32<1>(s, p);
    return s;
}
#endif

// 5. 128x128x32 SplitK (512 threads, 1 WG/CU = 8 waves/CU, 115 VGPRs, 0 B spills, K-staggered).
//    Supports M_lim < M_ld (e.g. M_lim=256, M_ld=260 for HC down_inject split) and M=512, N=512, K=2048 SK=4.
template <int SPLIT_K, bool STAGGER = true>
__launch_bounds__(512, 1)
static __global__ void gemm_q8_0_f32_tn_128x128x32_splitk_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M_lim, const int M_ld, const int N, const int K) {
#if defined(__gfx900__)
    int bx, by;
    if constexpr (SPLIT_K == 1) {
        q8g_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    } else {
        bx = blockIdx.x;
        by = blockIdx.y;
    }
    const int bz   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int tx   = tid & 15;
    const int ty   = tid >> 4;
    const int n_kb = K >> 5;
    const int kb_per   = n_kb / SPLIT_K;
    const int kb_start = bz * kb_per;
    const int kb_end   = (bz == SPLIT_K - 1) ? n_kb : (kb_start + kb_per);
    const int n_it     = kb_end - kb_start;

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc[8][4] = {};
    half2 p[8][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2; // 0..127
    const int lane = tid & 3;  // 0..3
    const int lc   = lane * 4;
    const int gm   = bx * 128 + lr;
    const int gn   = by * 128 + lr;

    const size_t row_bytes = (size_t) n_kb * sizeof(block_q8_0);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M_lim - 1) * row_bytes;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) K;
    const int shift = (STAGGER && n_it > 0) ? ((bx * 7 + by * 11 + bz * 13) % n_it) : 0;
    auto get_kb = [&](int it) {
        if constexpr (!STAGGER) { return kb_start + it; }
        int o = it + shift;
        if (o >= n_it) o -= n_it;
        return kb_start + o;
    };

    if (n_it > 0) {
        const int kb0 = get_kb(0);
        const size_t aoff0 = (size_t) kb0 * sizeof(block_q8_0);
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (gm < M_lim) {
            d0 = *reinterpret_cast<const half *>(a_row + aoff0);
            q0 = *reinterpret_cast<const uint2 *>(a_row + aoff0 + 2 + lane * 8);
        }
        if (gn < N) {
            const float * bp0 = b_row + (size_t) (kb0 << 5) + lane * 8;
            b0 = *reinterpret_cast<const float4 *>(bp0);
            b1 = *reinterpret_cast<const float4 *>(bp0 + 4);
        }
        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
        __syncthreads();
    }

    for (int it = 0; it < n_it; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (it + 1 < n_it) {
            const int kbn = get_kb(it + 1);
            const size_t aoff = (size_t) kbn * sizeof(block_q8_0);
            if (gm < M_lim) {
                d0 = *reinterpret_cast<const half *>(a_row + aoff);
                q0 = *reinterpret_cast<const uint2 *>(a_row + aoff + 2 + lane * 8);
            }
            if (gn < N) {
                const float * bp = b_row + (size_t) (kbn << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 vb[2];
        vb[0] = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            uint4 va0 = *reinterpret_cast<const uint4 *>(&As[cur][kk][tx * 4]);
            uint4 va1 = *reinterpret_cast<const uint4 *>(&As[cur][kk][tx * 4 + 64]);
            if (kk + 1 < 16) {
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty * 4]);
            }
            const half2 * av0 = reinterpret_cast<const half2 *>(&va0);
            const half2 * av1 = reinterpret_cast<const half2 *>(&va1);
            const half2 * bv  = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av0[i], bv[j], p[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i + 4][j] = __hfma2(av1[i], bv[j], p[i + 4][j]);
        }

        if ((it & 3) == 3 || it + 1 == n_it) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (it + 1 < n_it) {
            half2 ah[4], bh[4];
            q8g_dequant_8(q0, d0, ah);
            q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr] = ah[c];
                Bs[nxt][lc + c][lr] = bh[c];
            }
            __syncthreads();
        }
    }

    float * C_out = (SPLIT_K > 1) ? (C + (size_t) bz * (size_t) M_ld * (size_t) N) : C;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = bx * 128 + tx * 4 + i;
                const int r1 = r0 + 64;
                if (r0 < M_lim) C_out[(size_t) col * (size_t) M_ld + r0] = acc[i][j];
                if (r1 < M_lim) C_out[(size_t) col * (size_t) M_ld + r1] = acc[i + 4][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M_lim, M_ld, N, K);
#endif
}


// 7. Exp #86 Strike #2: Batched Gate+Up 128x128x32 SplitK (512 threads, 115 VGPRs, 0 B spills, K-staggered).
//    Runs Gate (bx in [0, nM)) and Up (bx in [nM, 2*nM)) in one grid sharing B in L2, followed by reduce_splitk_swiglu_f32.
template <int SPLIT_K, bool STAGGER = true>
__launch_bounds__(512, 1)
static __global__ void gemm_q8_0_f32_tn_128x128x32_gu_splitk_vega(
        const void * __restrict__ Ag_void,
        const void * __restrict__ Au_void,
        const float * __restrict__ B,
        float * __restrict__ Cg,
        float * __restrict__ Cu,
        const int M, const int N, const int K) {
#if defined(__gfx900__)
    const int nM    = (M + 127) >> 7;
    const bool is_up = ((int) blockIdx.x >= nM);
    const int bx    = is_up ? ((int) blockIdx.x - nM) : (int) blockIdx.x;
    const int by    = blockIdx.y;
    const int bz    = blockIdx.z;
    const void * __restrict__ A_void = is_up ? Au_void : Ag_void;
    float * __restrict__ C = is_up ? Cu : Cg;

    const int tid  = threadIdx.x;
    const int tx   = tid & 15;
    const int ty   = tid >> 4;
    const int n_kb = K >> 5;
    const int kb_per   = n_kb / SPLIT_K;
    const int kb_start = bz * kb_per;
    const int kb_end   = (bz == SPLIT_K - 1) ? n_kb : (kb_start + kb_per);
    const int n_it     = kb_end - kb_start;

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc[8][4] = {};
    half2 p[8][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2; // 0..127
    const int lane = tid & 3;  // 0..3
    const int lc   = lane * 4;
    const int gm   = bx * 128 + lr;
    const int gn   = by * 128 + lr;

    const size_t row_bytes = (size_t) n_kb * sizeof(block_q8_0);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * row_bytes;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) K;
    const int shift = (STAGGER && n_it > 0) ? ((bx * 7 + by * 11 + bz * 13) % n_it) : 0;
    auto get_kb = [&](int it) {
        if constexpr (!STAGGER) { return kb_start + it; }
        int o = it + shift;
        if (o >= n_it) o -= n_it;
        return kb_start + o;
    };

    if (n_it > 0) {
        const int kb0 = get_kb(0);
        const size_t aoff0 = (size_t) kb0 * sizeof(block_q8_0);
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (gm < M) {
            d0 = *reinterpret_cast<const half *>(a_row + aoff0);
            q0 = *reinterpret_cast<const uint2 *>(a_row + aoff0 + 2 + lane * 8);
        }
        if (gn < N) {
            const float * bp0 = b_row + (size_t) (kb0 << 5) + lane * 8;
            b0 = *reinterpret_cast<const float4 *>(bp0);
            b1 = *reinterpret_cast<const float4 *>(bp0 + 4);
        }
        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
        __syncthreads();
    }

    for (int it = 0; it < n_it; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (it + 1 < n_it) {
            const int kbn = get_kb(it + 1);
            const size_t aoff = (size_t) kbn * sizeof(block_q8_0);
            if (gm < M) {
                d0 = *reinterpret_cast<const half *>(a_row + aoff);
                q0 = *reinterpret_cast<const uint2 *>(a_row + aoff + 2 + lane * 8);
            }
            if (gn < N) {
                const float * bp = b_row + (size_t) (kbn << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 vb[2];
        vb[0] = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            uint4 va0 = *reinterpret_cast<const uint4 *>(&As[cur][kk][tx * 4]);
            uint4 va1 = *reinterpret_cast<const uint4 *>(&As[cur][kk][tx * 4 + 64]);
            if (kk + 1 < 16) {
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty * 4]);
            }
            const half2 * av0 = reinterpret_cast<const half2 *>(&va0);
            const half2 * av1 = reinterpret_cast<const half2 *>(&va1);
            const half2 * bv  = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av0[i], bv[j], p[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i + 4][j] = __hfma2(av1[i], bv[j], p[i + 4][j]);
        }

        if ((it & 3) == 3 || it + 1 == n_it) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (it + 1 < n_it) {
            half2 ah[4], bh[4];
            q8g_dequant_8(q0, d0, ah);
            q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr] = ah[c];
                Bs[nxt][lc + c][lr] = bh[c];
            }
            __syncthreads();
        }
    }

    float * C_out = (SPLIT_K > 1) ? (C + (size_t) bz * (size_t) M * (size_t) N) : C;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = bx * 128 + tx * 4 + i;
                const int r1 = r0 + 64;
                if (r0 < M) C_out[(size_t) col * (size_t) M + r0] = acc[i][j];
                if (r1 < M) C_out[(size_t) col * (size_t) M + r1] = acc[i + 4][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(Ag_void, Au_void, B, Cg, Cu, M, N, K);
#endif
}

template <int SPLIT_K>
static __global__ void reduce_splitk_swiglu_f32(
        const float * __restrict__ Cg,
        const float * __restrict__ Cu,
        float * __restrict__ dst,
        const int64_t MN) {
    const int64_t idx = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx >= MN) return;
    auto silu_mul = [](float g, float u) __attribute__((always_inline)) {
        return (g * __builtin_amdgcn_rcpf(1.0f + __expf(-g))) * u;
    };
    if (idx + 3 < MN && (((uintptr_t) dst | (uintptr_t) Cg | (uintptr_t) Cu) & 15) == 0 && (MN & 3) == 0) {
        float4 sg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 su = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < SPLIT_K; ++k) {
            const float4 vg = *reinterpret_cast<const float4 *>(Cg + (size_t) k * (size_t) MN + idx);
            const float4 vu = *reinterpret_cast<const float4 *>(Cu + (size_t) k * (size_t) MN + idx);
            sg.x += vg.x; sg.y += vg.y; sg.z += vg.z; sg.w += vg.w;
            su.x += vu.x; su.y += vu.y; su.z += vu.z; su.w += vu.w;
        }
        *reinterpret_cast<float4 *>(dst + idx) = make_float4(
            silu_mul(sg.x, su.x), silu_mul(sg.y, su.y), silu_mul(sg.z, su.z), silu_mul(sg.w, su.w));
    } else {
        for (int64_t t = 0; t < 4 && idx + t < MN; ++t) {
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int k = 0; k < SPLIT_K; ++k) {
                sg += Cg[(size_t) k * (size_t) MN + idx + t];
                su += Cu[(size_t) k * (size_t) MN + idx + t];
            }
            dst[idx + t] = silu_mul(sg, su);
        }
    }
}

// 6. K-staggered coalesced small-tail-row (1 <= M_tail <= 4) Q8_0 x F32 GEMM (40 VGPRs, 0 B spills, ~327 GB/s).
//    Eliminates 97%-wasted 3rd 128-row tile on M=260 (hc_attn/ffn_down_inject: 256 + 4 rows).
template <bool APPLY_SCALE = false>
__launch_bounds__(256, 4)
static __global__ void gemm_q8_0_f32_tn_tail4_stagger_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M_start, const int M_tail, const int M_ld, const int N, const int K,
        const float scale = 1.0f) {
#if defined(__gfx900__)
    const int col0 = blockIdx.x * 2;
    const int col1 = col0 + 1;
    if (col0 >= N) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 3;
    const int blk0 = tid >> 2; // 0..63
    const int n_kb = K >> 5;
    const int n_chunks = (n_kb + 63) >> 6;
    const int shift = (n_chunks > 0) ? ((blockIdx.x * 3) % n_chunks) : 0;
    const size_t row_bytes = (size_t) n_kb * sizeof(block_q8_0);
    const float * b_row0 = B + (size_t) col0 * (size_t) K;
    const float * b_row1 = B + (size_t) min(col1, N - 1) * (size_t) K;

    const char * a0 = reinterpret_cast<const char *>(A_void) + (size_t) (M_start + 0) * row_bytes;
    const char * a1 = reinterpret_cast<const char *>(A_void) + (size_t) (M_start + min(1, M_tail - 1)) * row_bytes;
    const char * a2 = reinterpret_cast<const char *>(A_void) + (size_t) (M_start + min(2, M_tail - 1)) * row_bytes;
    const char * a3 = reinterpret_cast<const char *>(A_void) + (size_t) (M_start + min(3, M_tail - 1)) * row_bytes;

    float acc0[4] = {};
    float acc1[4] = {};

    for (int ch = 0; ch < n_chunks; ++ch) {
        int c_idx = ch + shift;
        if (c_idx >= n_chunks) c_idx -= n_chunks;
        const int kb = c_idx * 64 + blk0;
        if (kb < n_kb) {
            const size_t boff = ((size_t) kb << 5) + lane * 8;
            const float4 b00 = *reinterpret_cast<const float4 *>(b_row0 + boff);
            const float4 b01 = *reinterpret_cast<const float4 *>(b_row0 + boff + 4);
            const float4 b10 = *reinterpret_cast<const float4 *>(b_row1 + boff);
            const float4 b11 = *reinterpret_cast<const float4 *>(b_row1 + boff + 4);
            const size_t aoff = (size_t) kb * sizeof(block_q8_0);
            const half d0 = *reinterpret_cast<const half *>(a0 + aoff);
            const uint2 q0 = *reinterpret_cast<const uint2 *>(a0 + aoff + 2 + lane * 8);
            const half d1 = *reinterpret_cast<const half *>(a1 + aoff);
            const uint2 q1 = *reinterpret_cast<const uint2 *>(a1 + aoff + 2 + lane * 8);
            const half d2 = *reinterpret_cast<const half *>(a2 + aoff);
            const uint2 q2 = *reinterpret_cast<const uint2 *>(a2 + aoff + 2 + lane * 8);
            const half d3 = *reinterpret_cast<const half *>(a3 + aoff);
            const uint2 q3 = *reinterpret_cast<const uint2 *>(a3 + aoff + 2 + lane * 8);

            half2 bh0[4], bh1[4];
            q8g_cvt_f32_8(b00, b01, bh0);
            q8g_cvt_f32_8(b10, b11, bh1);
            auto dot8_2 = [&](uint2 q, half d, float & o0, float & o1) {
                half2 ah[4];
                q8g_dequant_8(q, d, ah);
                half2 p0 = __hmul2(ah[0], bh0[0]);
                p0 = __hfma2(ah[1], bh0[1], p0);
                p0 = __hfma2(ah[2], bh0[2], p0);
                p0 = __hfma2(ah[3], bh0[3], p0);
                half2 p1 = __hmul2(ah[0], bh1[0]);
                p1 = __hfma2(ah[1], bh1[1], p1);
                p1 = __hfma2(ah[2], bh1[2], p1);
                p1 = __hfma2(ah[3], bh1[3], p1);
                ggml_gfx900_acc_half2_f32<1>(o0, p0);
                ggml_gfx900_acc_half2_f32<1>(o1, p1);
            };
            dot8_2(q0, d0, acc0[0], acc1[0]);
            dot8_2(q1, d1, acc0[1], acc1[1]);
            dot8_2(q2, d2, acc0[2], acc1[2]);
            dot8_2(q3, d3, acc0[3], acc1[3]);
        }
    }

    __shared__ float smem[2][4][4];
    const int warp  = tid >> 6;
    const int wlane = tid & 63;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float v0 = acc0[r], v1 = acc1[r];
        for (int off = 32; off >= 1; off >>= 1) {
            v0 += __shfl_xor(v0, off, 64);
            v1 += __shfl_xor(v1, off, 64);
        }
        if (wlane == 0) {
            smem[0][r][warp] = v0;
            smem[1][r][warp] = v1;
        }
    }
    __syncthreads();
    if (tid < M_tail) {
        float s0 = smem[0][tid][0] + smem[0][tid][1] + smem[0][tid][2] + smem[0][tid][3];
        if constexpr (APPLY_SCALE) s0 *= scale;
        C[(size_t) col0 * (size_t) M_ld + M_start + tid] = s0;
        if (col1 < N) {
            float s1 = smem[1][tid][0] + smem[1][tid][1] + smem[1][tid][2] + smem[1][tid][3];
            if constexpr (APPLY_SCALE) s1 *= scale;
            C[(size_t) col1 * (size_t) M_ld + M_start + tid] = s1;
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M_start, M_tail, M_ld, N, K, scale);
#endif
}

// 7. Paired-2ih K-staggered fused HC_PRE_GATED 64x64 Q8_0 GEMM for K <= 256 (n_kb <= 8).
//    Shares Bs loads/F32->FP16 cvts across pairs of ih (2x fewer B loads/cvts), 105 VGPRs, 0 B spills, 2 WGs/CU!
__launch_bounds__(256, 2)
static __global__ void gemm_q8_0_f32_hc_pre_gated_64x64_2ih_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        const float * __restrict__ xn,
        float * __restrict__ dst,
        const int M_out, const int N, const int K,
        const int sb1,
        const int sx1, const int sx2,
        const int sd1,
        const float scale) {
#if defined(__gfx900__)
    int bx, by;
    q8g_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int n_kb = K >> 5;
    __shared__ half2 As0[2][16][68];
    __shared__ half2 As1[2][16][68];
    __shared__ half2 Bs[2][16][68];

    const size_t row_bytes = (size_t) n_kb * sizeof(block_q8_0);
    const half2 z2 = __float2half2_rn(0.0f);
    float mixed_acc[4][4] = {};
    const int shift = (n_kb > 0) ? ((bx * 3 + by * 5) % n_kb) : 0;
    auto get_kb = [&](int it) {
        int o = it + shift;
        if (o >= n_kb) o -= n_kb;
        return o;
    };

#pragma unroll 1
    for (int ih_p = 0; ih_p < 4; ih_p += 2) {
        const int tid  = q8g_pin_v(threadIdx.x);
        const int lr   = tid >> 2;
        const int lane = tid & 3;
        const int lc   = lane * 4;
        const int tx   = tid & 15;
        const int ty   = tid >> 4;
        const int gm_local = bx * 64 + lr;
        const int gn       = by * 64 + lr;
        const int gm_safe  = min(gm_local, M_out - 1);
        const char * a_row0 = reinterpret_cast<const char *>(A_void) + (size_t) (ih_p * M_out + gm_safe) * row_bytes;
        const char * a_row1 = reinterpret_cast<const char *>(A_void) + (size_t) ((ih_p + 1) * M_out + gm_safe) * row_bytes;
        const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

        if (n_kb > 0) {
            const int kb0 = get_kb(0);
            const size_t aoff0 = (size_t) kb0 * sizeof(block_q8_0);
            half d0 = __float2half(0.0f), d1 = __float2half(0.0f);
            uint2 q0 = make_uint2(0, 0), q1 = make_uint2(0, 0);
            float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
            if (gm_local < M_out) {
                d0 = *reinterpret_cast<const half *>(a_row0 + aoff0);
                q0 = *reinterpret_cast<const uint2 *>(a_row0 + aoff0 + 2 + lane * 8);
                d1 = *reinterpret_cast<const half *>(a_row1 + aoff0);
                q1 = *reinterpret_cast<const uint2 *>(a_row1 + aoff0 + 2 + lane * 8);
            }
            if (gn < N) {
                const float * bp0 = b_row + (kb0 << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp0);
                b1 = *reinterpret_cast<const float4 *>(bp0 + 4);
            }
            half2 ah0[4], ah1[4], bh[4];
            q8g_dequant_8(q0, d0, ah0);
            q8g_dequant_8(q1, d1, ah1);
            q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As0[0][lc + c][lr] = ah0[c];
                As1[0][lc + c][lr] = ah1[c];
                Bs[0][lc + c][lr]  = bh[c];
            }
            __syncthreads();
        }

        half2 p0[4][4], p1[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                p0[i][j] = z2;
                p1[i][j] = z2;
            }

#pragma unroll 1
        for (int it = 0; it < n_kb; ++it) {
            const int cur = it & 1;
            const int nxt = cur ^ 1;
            half d0 = __float2half(0.0f), d1 = __float2half(0.0f);
            uint2 q0 = make_uint2(0, 0), q1 = make_uint2(0, 0);
            float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
            if (it + 1 < n_kb) {
                const int kbn = get_kb(it + 1);
                const size_t aoff = (size_t) kbn * sizeof(block_q8_0);
                if (gm_local < M_out) {
                    d0 = *reinterpret_cast<const half *>(a_row0 + aoff);
                    q0 = *reinterpret_cast<const uint2 *>(a_row0 + aoff + 2 + lane * 8);
                    d1 = *reinterpret_cast<const half *>(a_row1 + aoff);
                    q1 = *reinterpret_cast<const uint2 *>(a_row1 + aoff + 2 + lane * 8);
                }
                if (gn < N) {
                    const float * bp = b_row + (kbn << 5) + lane * 8;
                    b0 = *reinterpret_cast<const float4 *>(bp);
                    b1 = *reinterpret_cast<const float4 *>(bp + 4);
                }
            }

#pragma unroll 4
            for (int kk = 0; kk < 16; ++kk) {
                const uint4 va0 = *reinterpret_cast<const uint4 *>(&As0[cur][kk][tx * 4]);
                const uint4 va1 = *reinterpret_cast<const uint4 *>(&As1[cur][kk][tx * 4]);
                const uint4 vb  = *reinterpret_cast<const uint4 *>(&Bs[cur][kk][ty * 4]);
                const half2 * av0 = reinterpret_cast<const half2 *>(&va0);
                const half2 * av1 = reinterpret_cast<const half2 *>(&va1);
                const half2 * bv  = reinterpret_cast<const half2 *>(&vb);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) p0[i][j] = __hfma2(av0[i], bv[j], p0[i][j]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) p1[i][j] = __hfma2(av1[i], bv[j], p1[i][j]);
            }

            if (it + 1 < n_kb) {
                half2 ah0[4], ah1[4], bh[4];
                q8g_dequant_8(q0, d0, ah0);
                q8g_dequant_8(q1, d1, ah1);
                q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    As0[nxt][lc + c][lr] = ah0[c];
                    As1[nxt][lc + c][lr] = ah1[c];
                    Bs[nxt][lc + c][lr]  = bh[c];
                }
                __syncthreads();
            }
        }

        const int tid2 = q8g_pin_v(threadIdx.x);
        const int row0 = bx * 64 + (tid2 & 15) * 4;
        const int col0 = by * 64 + (tid2 >> 4) * 4;
        const float * xn0 = xn + (size_t) ih_p * (size_t) sx1 + row0;
        const float * xn1 = xn + (size_t) (ih_p + 1) * (size_t) sx1 + row0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col0 + j;
            if (col < N) {
                if (row0 + 3 < M_out) {
                    const float4 xv0 = *reinterpret_cast<const float4 *>(xn0 + (size_t) col * (size_t) sx2);
                    const float4 xv1 = *reinterpret_cast<const float4 *>(xn1 + (size_t) col * (size_t) sx2);
                    mixed_acc[0][j] += xv0.x * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p0[0][j]))) +
                                       xv1.x * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p1[0][j])));
                    mixed_acc[1][j] += xv0.y * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p0[1][j]))) +
                                       xv1.y * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p1[1][j])));
                    mixed_acc[2][j] += xv0.z * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p0[2][j]))) +
                                       xv1.z * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p1[2][j])));
                    mixed_acc[3][j] += xv0.w * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p0[3][j]))) +
                                       xv1.w * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p1[3][j])));
                } else {
                    const float * xp0 = xn0 + (size_t) col * (size_t) sx2;
                    const float * xp1 = xn1 + (size_t) col * (size_t) sx2;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (row0 + i < M_out) {
                            mixed_acc[i][j] += xp0[i] * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p0[i][j]))) +
                                               xp1[i] * __builtin_amdgcn_rcpf(1.0f + __expf(-q8g_h2_sum_asm(p1[i][j])));
                        }
                    }
                }
            }
        }
        if (ih_p < 2) {
            __syncthreads();
        }
    }

    const int tid3 = q8g_pin_v(threadIdx.x);
    const int row0 = bx * 64 + (tid3 & 15) * 4;
    const int col0 = by * 64 + (tid3 >> 4) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = col0 + j;
        if (col < N) {
            if (row0 + 3 < M_out) {
                *reinterpret_cast<float4 *>(dst + (size_t) col * (size_t) sd1 + row0) = make_float4(
                    mixed_acc[0][j] * scale,
                    mixed_acc[1][j] * scale,
                    mixed_acc[2][j] * scale,
                    mixed_acc[3][j] * scale);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (row0 + i < M_out) {
                        dst[(size_t) col * (size_t) sd1 + row0 + i] = mixed_acc[i][j] * scale;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, xn, dst, M_out, N, K, sb1, sx1, sx2, sd1, scale);
#endif
}


// ============================================================================
// Exp #88: V2 128x128x32 Q8_0 GEMM family (512 threads, 1 WG/CU = 8 waves/CU)
//   - 8x8 wave64 layout (2x4 warps): eliminates As 2-way ds_read_b128 bank conflicts (-80% SQ_WAIT_INST_LDS)
//   - FAST_FULL template path when (M & 127) == 0 && (N & 127) == 0: removes per-kb bounds/zeroing overhead
//   - Branchless kb/it loop (no if(kb+1<n_kb) inside hot loop; ptrs wrap in-bounds): optimal LLVM schedule
//   - Incremental pointer stepping (a_ptr += 34, b_ptr += 32): removes per-kb 64-bit v_mad_i64_i32
//   - Double-buffered va0[2], va1[2], vb[2] in Split-K and GU Split-K
//   - 100% bit-exact FLUSH_MASK=3 (flush every 4 blocks = 128 K), 125 VGPRs, 0 B scratch spills
// ============================================================================

template <bool FAST_FULL>
__launch_bounds__(512, 1)
static __global__ void gemm_q8_0_f32_tn_128x128x32_v2_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K) {
#if defined(__gfx900__)
    int bx, by;
    q8g_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int tid    = threadIdx.x;
    const int warp   = tid >> 6;
    const int wlane  = tid & 63;
    const int w_tx   = wlane & 7;
    const int w_ty   = wlane >> 3;
    const int warp_x = warp & 1;
    const int warp_y = warp >> 1;
    const int tx_off = warp_x * 64 + w_tx * 4;
    const int ty_off = warp_y * 32 + w_ty * 4;
    const int n_kb   = K >> 5;
    if (n_kb <= 0) return;

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc[8][4] = {};
    half2 p[8][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2;
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm   = bx * 128 + lr;
    const int gn   = by * 128 + lr;

    const char * a_base  = reinterpret_cast<const char *>(A_void)
                         + (size_t) (FAST_FULL ? gm : min(gm, M - 1)) * (size_t) n_kb * sizeof(block_q8_0);
    const float * b_base = B + (size_t) (FAST_FULL ? gn : min(gn, N - 1)) * (size_t) K + lane * 8;
    const int shift      = (((bx >> 2) * 11 + by * 5) % n_kb);
    int kb_cur           = shift;
    const char * a_ptr   = a_base + (size_t) shift * sizeof(block_q8_0);
    const float * b_ptr  = b_base + (size_t) (shift << 5);

    {
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if constexpr (FAST_FULL) {
            d0 = *reinterpret_cast<const half *>(a_ptr);
            q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            b0 = *reinterpret_cast<const float4 *>(b_ptr);
            b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
        } else {
            if (gm < M) {
                d0 = *reinterpret_cast<const half *>(a_ptr);
                q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            }
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_ptr);
                b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
            }
        }
        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int kb = 0; kb < n_kb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (++kb_cur == n_kb) {
            kb_cur = 0;
            a_ptr  = a_base;
            b_ptr  = b_base;
        } else {
            a_ptr += sizeof(block_q8_0);
            b_ptr += 32;
        }

        half d0;
        uint2 q0;
        float4 b0, b1;
        if constexpr (FAST_FULL) {
            d0 = *reinterpret_cast<const half *>(a_ptr);
            q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            b0 = *reinterpret_cast<const float4 *>(b_ptr);
            b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
        } else {
            d0 = __float2half(0.0f);
            q0 = make_uint2(0, 0);
            b0 = make_float4(0, 0, 0, 0);
            b1 = make_float4(0, 0, 0, 0);
            if (gm < M) {
                d0 = *reinterpret_cast<const half *>(a_ptr);
                q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            }
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_ptr);
                b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
            }
        }

        uint4 va0[2], va1[2], vb[2];
        va0[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx_off]);
        va1[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx_off + 32]);
        vb[0]  = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty_off]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va0[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx_off]);
                va1[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx_off + 32]);
                vb[(kk + 1) & 1]  = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty_off]);
            }
            const half2 * av0 = reinterpret_cast<const half2 *>(&va0[kk & 1]);
            const half2 * av1 = reinterpret_cast<const half2 *>(&va1[kk & 1]);
            const half2 * bv  = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av0[i], bv[j], p[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i + 4][j] = __hfma2(av1[i], bv[j], p[i + 4][j]);
        }

        if ((kb & 3) == 3 || kb + 1 == n_kb) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[nxt][lc + c][lr] = ah[c];
            Bs[nxt][lc + c][lr] = bh[c];
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty_off + j;
        if (FAST_FULL || col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = bx * 128 + tx_off + i;
                const int r1 = r0 + 32;
                if (FAST_FULL || r0 < M) C[(size_t) col * M + r0] = acc[i][j];
                if (FAST_FULL || r1 < M) C[(size_t) col * M + r1] = acc[i + 4][j];
            }
        }
    }
#endif
}

template <int SPLIT_K, bool FAST_FULL>
__launch_bounds__(512, 1)
static __global__ void gemm_q8_0_f32_tn_128x128x32_splitk_v2_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M_lim, const int M_ld, const int N, const int K) {
#if defined(__gfx900__)
    int bx, by;
    if constexpr (SPLIT_K == 1) {
        q8g_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    } else {
        bx = blockIdx.x;
        by = blockIdx.y;
    }
    const int bz     = blockIdx.z;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 6;
    const int wlane  = tid & 63;
    const int w_tx   = wlane & 7;
    const int w_ty   = wlane >> 3;
    const int warp_x = warp & 1;
    const int warp_y = warp >> 1;
    const int tx_off = warp_x * 64 + w_tx * 4;
    const int ty_off = warp_y * 32 + w_ty * 4;

    const int n_kb     = K >> 5;
    const int kb_per   = n_kb / SPLIT_K;
    const int kb_start = bz * kb_per;
    const int kb_end   = (bz == SPLIT_K - 1) ? n_kb : (kb_start + kb_per);
    const int n_it     = kb_end - kb_start;
    if (n_it <= 0) return;

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc[8][4] = {};
    half2 p[8][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2;
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm   = bx * 128 + lr;
    const int gn   = by * 128 + lr;

    const char * a_base  = reinterpret_cast<const char *>(A_void)
                         + ((size_t) (FAST_FULL ? gm : min(gm, M_lim - 1)) * (size_t) n_kb + kb_start) * sizeof(block_q8_0);
    const float * b_base = B + (size_t) (FAST_FULL ? gn : min(gn, N - 1)) * (size_t) K + (kb_start << 5) + lane * 8;
    const int shift      = ((bx * 7 + by * 11 + bz * 13) % n_it);
    int kb_cur           = shift;
    const char * a_ptr   = a_base + (size_t) shift * sizeof(block_q8_0);
    const float * b_ptr  = b_base + (size_t) (shift << 5);

    {
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if constexpr (FAST_FULL) {
            d0 = *reinterpret_cast<const half *>(a_ptr);
            q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            b0 = *reinterpret_cast<const float4 *>(b_ptr);
            b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
        } else {
            if (gm < M_lim) {
                d0 = *reinterpret_cast<const half *>(a_ptr);
                q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            }
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_ptr);
                b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
            }
        }
        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
        __syncthreads();
    }

    for (int it = 0; it < n_it; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        if (++kb_cur == n_it) {
            kb_cur = 0;
            a_ptr  = a_base;
            b_ptr  = b_base;
        } else {
            a_ptr += sizeof(block_q8_0);
            b_ptr += 32;
        }

        half d0;
        uint2 q0;
        float4 b0, b1;
        if constexpr (FAST_FULL) {
            d0 = *reinterpret_cast<const half *>(a_ptr);
            q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            b0 = *reinterpret_cast<const float4 *>(b_ptr);
            b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
        } else {
            d0 = __float2half(0.0f);
            q0 = make_uint2(0, 0);
            b0 = make_float4(0, 0, 0, 0);
            b1 = make_float4(0, 0, 0, 0);
            if (gm < M_lim) {
                d0 = *reinterpret_cast<const half *>(a_ptr);
                q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            }
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_ptr);
                b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
            }
        }

        uint4 va0[2], va1[2], vb[2];
        va0[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx_off]);
        va1[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx_off + 32]);
        vb[0]  = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty_off]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va0[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx_off]);
                va1[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx_off + 32]);
                vb[(kk + 1) & 1]  = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty_off]);
            }
            const half2 * av0 = reinterpret_cast<const half2 *>(&va0[kk & 1]);
            const half2 * av1 = reinterpret_cast<const half2 *>(&va1[kk & 1]);
            const half2 * bv  = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av0[i], bv[j], p[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i + 4][j] = __hfma2(av1[i], bv[j], p[i + 4][j]);
        }

        if ((it & 3) == 3 || it + 1 == n_it) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[nxt][lc + c][lr] = ah[c];
            Bs[nxt][lc + c][lr] = bh[c];
        }
        __syncthreads();
    }

    float * C_out = (SPLIT_K > 1) ? (C + (size_t) bz * (size_t) M_ld * (size_t) N) : C;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty_off + j;
        if (FAST_FULL || col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = bx * 128 + tx_off + i;
                const int r1 = r0 + 32;
                if (FAST_FULL || r0 < M_lim) C_out[(size_t) col * M_ld + r0] = acc[i][j];
                if (FAST_FULL || r1 < M_lim) C_out[(size_t) col * M_ld + r1] = acc[i + 4][j];
            }
        }
    }
#endif
}

template <int SPLIT_K, bool FAST_FULL>
__launch_bounds__(512, 1)
static __global__ void gemm_q8_0_f32_tn_128x128x32_gu_splitk_v2_vega(
        const void * __restrict__ Ag_void,
        const void * __restrict__ Au_void,
        const float * __restrict__ B,
        float * __restrict__ Cg,
        float * __restrict__ Cu,
        const int M, const int N, const int K) {
#if defined(__gfx900__)
    const int nM     = (M + 127) >> 7;
    const bool is_up = ((int) blockIdx.x >= nM);
    const int bx     = is_up ? ((int) blockIdx.x - nM) : (int) blockIdx.x;
    const int by     = blockIdx.y;
    const int bz     = blockIdx.z;
    const void * __restrict__ A_void = is_up ? Au_void : Ag_void;
    float * __restrict__ C = is_up ? Cu : Cg;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 6;
    const int wlane  = tid & 63;
    const int w_tx   = wlane & 7;
    const int w_ty   = wlane >> 3;
    const int warp_x = warp & 1;
    const int warp_y = warp >> 1;
    const int tx_off = warp_x * 64 + w_tx * 4;
    const int ty_off = warp_y * 32 + w_ty * 4;

    const int n_kb     = K >> 5;
    const int kb_per   = n_kb / SPLIT_K;
    const int kb_start = bz * kb_per;
    const int kb_end   = (bz == SPLIT_K - 1) ? n_kb : (kb_start + kb_per);
    const int n_it     = kb_end - kb_start;
    if (n_it <= 0) return;

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc[8][4] = {};
    half2 p[8][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2;
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm   = bx * 128 + lr;
    const int gn   = by * 128 + lr;

    const char * a_base  = reinterpret_cast<const char *>(A_void)
                         + ((size_t) (FAST_FULL ? gm : min(gm, M - 1)) * (size_t) n_kb + kb_start) * sizeof(block_q8_0);
    const float * b_base = B + (size_t) (FAST_FULL ? gn : min(gn, N - 1)) * (size_t) K + (kb_start << 5) + lane * 8;
    const int shift      = ((bx * 7 + by * 11 + bz * 13) % n_it);
    int kb_cur           = shift;
    const char * a_ptr   = a_base + (size_t) shift * sizeof(block_q8_0);
    const float * b_ptr  = b_base + (size_t) (shift << 5);

    {
        half d0 = __float2half(0.0f);
        uint2 q0 = make_uint2(0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if constexpr (FAST_FULL) {
            d0 = *reinterpret_cast<const half *>(a_ptr);
            q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            b0 = *reinterpret_cast<const float4 *>(b_ptr);
            b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
        } else {
            if (gm < M) {
                d0 = *reinterpret_cast<const half *>(a_ptr);
                q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            }
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_ptr);
                b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
            }
        }
        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
        __syncthreads();
    }

    for (int it = 0; it < n_it; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        if (++kb_cur == n_it) {
            kb_cur = 0;
            a_ptr  = a_base;
            b_ptr  = b_base;
        } else {
            a_ptr += sizeof(block_q8_0);
            b_ptr += 32;
        }

        half d0;
        uint2 q0;
        float4 b0, b1;
        if constexpr (FAST_FULL) {
            d0 = *reinterpret_cast<const half *>(a_ptr);
            q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            b0 = *reinterpret_cast<const float4 *>(b_ptr);
            b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
        } else {
            d0 = __float2half(0.0f);
            q0 = make_uint2(0, 0);
            b0 = make_float4(0, 0, 0, 0);
            b1 = make_float4(0, 0, 0, 0);
            if (gm < M) {
                d0 = *reinterpret_cast<const half *>(a_ptr);
                q0 = *reinterpret_cast<const uint2 *>(a_ptr + 2 + lane * 8);
            }
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_ptr);
                b1 = *reinterpret_cast<const float4 *>(b_ptr + 4);
            }
        }

        uint4 va0[2], va1[2], vb[2];
        va0[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx_off]);
        va1[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx_off + 32]);
        vb[0]  = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty_off]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va0[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx_off]);
                va1[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx_off + 32]);
                vb[(kk + 1) & 1]  = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty_off]);
            }
            const half2 * av0 = reinterpret_cast<const half2 *>(&va0[kk & 1]);
            const half2 * av1 = reinterpret_cast<const half2 *>(&va1[kk & 1]);
            const half2 * bv  = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av0[i], bv[j], p[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i + 4][j] = __hfma2(av1[i], bv[j], p[i + 4][j]);
        }

        if ((it & 3) == 3 || it + 1 == n_it) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        half2 ah[4], bh[4];
        q8g_dequant_8(q0, d0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[nxt][lc + c][lr] = ah[c];
            Bs[nxt][lc + c][lr] = bh[c];
        }
        __syncthreads();
    }

    float * C_out = (SPLIT_K > 1) ? (C + (size_t) bz * (size_t) M * (size_t) N) : C;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty_off + j;
        if (FAST_FULL || col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = bx * 128 + tx_off + i;
                const int r1 = r0 + 32;
                if (FAST_FULL || r0 < M) C_out[(size_t) col * M + r0] = acc[i][j];
                if (FAST_FULL || r1 < M) C_out[(size_t) col * M + r1] = acc[i + 4][j];
            }
        }
    }
#endif
}

#endif // GGML_USE_HIP
