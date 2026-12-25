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




#endif // GGML_USE_HIP
