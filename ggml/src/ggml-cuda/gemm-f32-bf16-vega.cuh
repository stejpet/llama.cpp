#pragma once

// Vega 10 (gfx900) GEMMs replacing remaining rocBLAS Cijk_SB F32/BF16 prefill kernels:
// 1. BF16 x F32 -> F32 (ple_key [2048,8192], ple_value [2048,2048], indexer.q/k_proj [2048,512/128]):
//    Uses v_pk_fma_f16 (2x rate) with v_mad_mix_f32 FP32 flush every 128 K (10-bit FP16 > 7-bit BF16!).
// 2. F32 x F32 -> F32 (MoE router ffn_gate_inp [2048,256]):
//    100% TRUE IEEE FP32 double-buffered LDS SplitK=4 64x64x16 GEMM (0 accuracy loss, eliminates MT32x32x16 cliff!).

#if defined(GGML_USE_HIP)

#include "gemm-q8-vega.cuh"

#if defined(__gfx900__)
static __device__ __forceinline__ void fb16_cvt_bf16_8(const uint4 u, half2 out[4]) {
    auto b2 = [](const uint32_t pair) -> half2 {
        const float f0 = __uint_as_float(pair << 16);
        const float f1 = __uint_as_float(pair & 0xFFFF0000u);
        return q8g_pkrtz(f0, f1);
    };
    out[0] = b2(u.x);
    out[1] = b2(u.y);
    out[2] = b2(u.z);
    out[3] = b2(u.w);
}
#endif

// 1. BF16 x F32 -> F32 128x128x32 (512 thr, double-buffered LDS, L2 swizzle, FP32 flush every 128 K, 0 spills)
template <bool STAGGER = false>
__launch_bounds__(512, 1)
static __global__ void gemm_bf16_f32_tn_128x128x32_vega(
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

    const uint16_t * a_row = reinterpret_cast<const uint16_t *>(A_void) + (size_t) min(gm, M - 1) * (size_t) K;
    const float    * b_row = B + (size_t) min(gn, N - 1) * (size_t) K;
    const int shift = (STAGGER && n_kb > 0) ? (((bx >> 2) * 11 + by * 5) % n_kb) : 0;
    auto get_kb = [&](int it) {
        if constexpr (!STAGGER) { return it; }
        int o = it + shift;
        if (o >= n_kb) o -= n_kb;
        return o;
    };

    if (n_kb > 0) {
        const int koff0 = (get_kb(0) << 5) + lane * 8;
        uint4 a0 = make_uint4(0, 0, 0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (gm < M) {
            a0 = *reinterpret_cast<const uint4 *>(a_row + koff0);
        }
        if (gn < N) {
            b0 = *reinterpret_cast<const float4 *>(b_row + koff0);
            b1 = *reinterpret_cast<const float4 *>(b_row + koff0 + 4);
        }
        half2 ah[4], bh[4];
        fb16_cvt_bf16_8(a0, ah);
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
        uint4 a0 = make_uint4(0, 0, 0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (kb + 1 < n_kb) {
            const int koff = (get_kb(kb + 1) << 5) + lane * 8;
            if (gm < M) {
                a0 = *reinterpret_cast<const uint4 *>(a_row + koff);
            }
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_row + koff);
                b1 = *reinterpret_cast<const float4 *>(b_row + koff + 4);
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
            fb16_cvt_bf16_8(a0, ah);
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

// 2. BF16 x F32 -> F32 64x64x32 (256 thr, SplitK=1|4, double-buffered LDS, FP32 flush every 128 K, 0 spills)
template <int SPLIT_K, bool STAGGER = false>
__launch_bounds__(256, 3)
static __global__ void gemm_bf16_f32_tn_64x64x32_vega(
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

    const uint16_t * a_row = reinterpret_cast<const uint16_t *>(A_void) + (size_t) min(gm, M - 1) * (size_t) K;
    const float    * b_row = B + (size_t) min(gn, N - 1) * (size_t) K;
    const int n_it = kb_end - kb_start;
    const int shift = (STAGGER && n_it > 0) ? ((bx * 7 + by * 5 + bz * 3) % n_it) : 0;
    auto get_kb = [&](int it) {
        if constexpr (!STAGGER) { return kb_start + it; }
        int o = it + shift;
        if (o >= n_it) o -= n_it;
        return kb_start + o;
    };

    if (n_it > 0) {
        const int koff = (get_kb(0) << 5) + lane * 8;
        uint4 a0 = make_uint4(0, 0, 0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (gm < M) a0 = *reinterpret_cast<const uint4 *>(a_row + koff);
        if (gn < N) {
            b0 = *reinterpret_cast<const float4 *>(b_row + koff);
            b1 = *reinterpret_cast<const float4 *>(b_row + koff + 4);
        }
        half2 ah[4], bh[4];
        fb16_cvt_bf16_8(a0, ah);
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = (kb - kb_start) & 1;
        const int nxt = cur ^ 1;
        uint4 a0 = make_uint4(0, 0, 0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (kb + 1 < kb_end) {
            const int koff = (get_kb(kb - kb_start + 1) << 5) + lane * 8;
            if (gm < M) a0 = *reinterpret_cast<const uint4 *>(a_row + koff);
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_row + koff);
                b1 = *reinterpret_cast<const float4 *>(b_row + koff + 4);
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

        if (((kb - kb_start) & 3) == 3 || kb + 1 == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (kb + 1 < kb_end) {
            half2 ah[4], bh[4];
            fb16_cvt_bf16_8(a0, ah);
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

// 3. 100% TRUE IEEE FP32 F32 x F32 -> F32 64x64x16 (256 thr, SplitK=1|4, double-buffered LDS, 0 spills!)
// Targets small-M F32 MoE router ffn_gate_inp [2048, 256] (eliminates rocBLAS MT64x32x32 & N=177 MT32x32x16 cliff!)
template <int SPLIT_K, bool STAGGER = false>
__launch_bounds__(256, 3)
static __global__ void gemm_f32_f32_tn_64x64x16_vega(
        const float * __restrict__ A,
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
    const int n_kb = K >> 4; // BK = 16
    const int kb_per_split = n_kb / SPLIT_K;
    const int kb_start = bz * kb_per_split;
    const int kb_end   = (bz == SPLIT_K - 1) ? n_kb : (kb_start + kb_per_split);

    __shared__ float As[2][16][68];
    __shared__ float Bs[2][16][68];

    float acc[4][4] = {};

    const int lr   = tid >> 2; // 0..63
    const int lc   = (tid & 3) * 4; // 0, 4, 8, 12
    const int gm   = bx * 64 + lr;
    const int gn   = by * 64 + lr;

    const float * a_row = A + (size_t) min(gm, M - 1) * (size_t) K;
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
        const int koff = (get_kb(0) << 4) + lc;
        const float4 a4 = (gm < M) ? *reinterpret_cast<const float4 *>(a_row + koff) : make_float4(0, 0, 0, 0);
        const float4 b4 = (gn < N) ? *reinterpret_cast<const float4 *>(b_row + koff) : make_float4(0, 0, 0, 0);
        As[0][lc + 0][lr] = a4.x; As[0][lc + 1][lr] = a4.y; As[0][lc + 2][lr] = a4.z; As[0][lc + 3][lr] = a4.w;
        Bs[0][lc + 0][lr] = b4.x; Bs[0][lc + 1][lr] = b4.y; Bs[0][lc + 2][lr] = b4.z; Bs[0][lc + 3][lr] = b4.w;
    }
    __syncthreads();

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = (kb - kb_start) & 1;
        const int nxt = cur ^ 1;
        float4 a4 = make_float4(0, 0, 0, 0), b4 = make_float4(0, 0, 0, 0);
        if (kb + 1 < kb_end) {
            const int koff = (get_kb(kb - kb_start + 1) << 4) + lc;
            if (gm < M) a4 = *reinterpret_cast<const float4 *>(a_row + koff);
            if (gn < N) b4 = *reinterpret_cast<const float4 *>(b_row + koff);
        }

        float4 va[2], vb[2];
        va[0] = *reinterpret_cast<const float4 *>(&As[cur][0][tx * 4]);
        vb[0] = *reinterpret_cast<const float4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const float4 *>(&As[cur][kk + 1][tx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const float4 *>(&Bs[cur][kk + 1][ty * 4]);
            }
            const float a_e[4] = { va[kk & 1].x, va[kk & 1].y, va[kk & 1].z, va[kk & 1].w };
            const float b_e[4] = { vb[kk & 1].x, vb[kk & 1].y, vb[kk & 1].z, vb[kk & 1].w };
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a_e[i], b_e[j], acc[i][j]);
        }

        if (kb + 1 < kb_end) {
            As[nxt][lc + 0][lr] = a4.x; As[nxt][lc + 1][lr] = a4.y; As[nxt][lc + 2][lr] = a4.z; As[nxt][lc + 3][lr] = a4.w;
            Bs[nxt][lc + 0][lr] = b4.x; Bs[nxt][lc + 1][lr] = b4.y; Bs[nxt][lc + 2][lr] = b4.z; Bs[nxt][lc + 3][lr] = b4.w;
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
    GGML_UNUSED_VARS(A, B, C, M, N, K);
#endif
}


// ============================================================================
// 5. F16 x F32 -> F32 64x64x32 Split-K Vega 10 GEMM (Prefill LoRA A: M<=128, K>=512)
// Eliminates F32->F16 convert_unary + rocBLAS Cijk_HB_MT16x16x24 + F16->F32 convert_unary.
// ============================================================================
template <int SPLIT_K>
__launch_bounds__(256, 2)
static __global__ void gemm_f16_f32_tn_64x64x32_vega(
        const void  * __restrict__ A_void,
        const float * __restrict__ B,
        float       * __restrict__ C,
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

    const half  * a_row = reinterpret_cast<const half *>(A_void) + (size_t) min(gm, M - 1) * (size_t) K;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) K;

    if (kb_start < kb_end) {
        const int koff = (kb_start << 5) + lane * 8;
        uint4 a0 = make_uint4(0, 0, 0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (gm < M) a0 = *reinterpret_cast<const uint4 *>(a_row + koff);
        if (gn < N) {
            b0 = *reinterpret_cast<const float4 *>(b_row + koff);
            b1 = *reinterpret_cast<const float4 *>(b_row + koff + 4);
        }
        const half2 * ah = reinterpret_cast<const half2 *>(&a0);
        half2 bh[4];
        q8g_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = (kb - kb_start) & 1;
        const int nxt = cur ^ 1;
        uint4 a0 = make_uint4(0, 0, 0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (kb + 1 < kb_end) {
            const int koff = ((kb + 1) << 5) + lane * 8;
            if (gm < M) a0 = *reinterpret_cast<const uint4 *>(a_row + koff);
            if (gn < N) {
                b0 = *reinterpret_cast<const float4 *>(b_row + koff);
                b1 = *reinterpret_cast<const float4 *>(b_row + koff + 4);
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

        if (((kb - kb_start) & 3) == 3 || kb + 1 == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 pf = __half22float2(p[i][j]);
                    acc[i][j] += pf.x + pf.y;
                    p[i][j] = z2;
                }
        }

        if (kb + 1 < kb_end) {
            const half2 * ah = reinterpret_cast<const half2 *>(&a0);
            half2 bh[4];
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
                if (row < M) C_out[(size_t) col * (size_t) M + (size_t) row] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K);
#endif
}

// 5b. Wide-K Staggered F16 x F32 -> F32 Split-K GEMM (32x32x64, 9.2 KB LDS, 0 spills)
// Breaks Vega 10 power-of-2 HBM2 channel aliasing on F32 B strides (K=2048 -> 8 KiB, K=8192 -> 32 KiB)
// via 16 threads/row contiguous 256B loads + per-(by,bz) K-tile staggering (1.95x-3.62x over 64x64x32).
template <int SPLIT_K>
__launch_bounds__(256, 4)
static __global__ void gemm_f16_f32_tn_32x32x64_wide_vega(
        const void  * __restrict__ A_void,
        const float * __restrict__ B,
        float       * __restrict__ C,
        const int M, const int N, const int K) {
#if defined(__gfx900__)
    const half * __restrict__ A = reinterpret_cast<const half *>(A_void);
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = threadIdx.x;
    const int n_kb = K >> 6;
    const int kb0 = (bz * n_kb) / SPLIT_K;
    const int kb1 = ((bz + 1) * n_kb) / SPLIT_K;
    const int n_it = kb1 - kb0;
    if (n_it <= 0) return;
    const int shift = (by * 5 + bz * 3) % n_it;

    const int lr16   = tid >> 4;
    const int lane16 = tid & 15;
    const int kz     = tid >> 7;
    const int sub    = tid & 127;
    const int tx     = sub & 7;
    const int ty     = sub >> 3;

    __shared__ half2 As[32][36];
    __shared__ half2 Bs[32][36];
    float acc[4][2] = {};
    const half2 z2 = __float2half2_rn(0.0f);

    for (int it = 0; it < n_it; ++it) {
        int off = it + shift;
        if (off >= n_it) off -= n_it;
        const int kbase = (kb0 + off) << 6;

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = lr16 + p * 16;
            const int gm = bx * 32 + r;
            const int gn = by * 32 + r;
            half2 ah0 = z2, ah1 = z2, bh0 = z2, bh1 = z2;
            if (gm < M) {
                const uint2 a0 = *reinterpret_cast<const uint2 *>(A + (size_t) gm * (size_t) K + kbase + lane16 * 4);
                const half2 * ap = reinterpret_cast<const half2 *>(&a0);
                ah0 = ap[0]; ah1 = ap[1];
            }
            if (gn < N) {
                const float4 b0 = *reinterpret_cast<const float4 *>(B + (size_t) gn * (size_t) K + kbase + lane16 * 4);
                bh0 = q8g_pkrtz(b0.x, b0.y); bh1 = q8g_pkrtz(b0.z, b0.w);
            }
            As[lane16 * 2 + 0][r] = ah0;
            As[lane16 * 2 + 1][r] = ah1;
            Bs[lane16 * 2 + 0][r] = bh0;
            Bs[lane16 * 2 + 1][r] = bh1;
        }
        __syncthreads();

        half2 p[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) p[i][j] = z2;
        const int kk0 = kz * 16;
        uint4 va[2];
        uint2 vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[kk0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[kk0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[kk0 + kk + 1][tx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[kk0 + kk + 1][ty * 2]);
            }
            const half2 * av = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float2 pf = __half22float2(p[i][j]);
                acc[i][j] += pf.x + pf.y;
            }
        __syncthreads();
    }

    float * red = reinterpret_cast<float *>(&As[0][0]);
    if (kz == 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                red[(ty * 2 + j) * 32 + (tx * 4 + i)] = acc[i][j];
    }
    __syncthreads();
    if (kz == 0) {
        float * C_out = (SPLIT_K > 1) ? (C + (size_t) bz * (size_t) M * (size_t) N) : C;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = by * 32 + ty * 2 + j;
            if (col < N) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = bx * 32 + tx * 4 + i;
                    if (row < M) {
                        C_out[(size_t) col * (size_t) M + (size_t) row] = acc[i][j] + red[(ty * 2 + j) * 32 + (tx * 4 + i)];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K);
#endif
}

// ============================================================================
// 6. Fused Prefill F16 LoRA B + SCALE + ADD(res_base) (64x64x32, 8.7 KB LDS, 0 spills)
// Replaces convert(F32->F16) + Cijk_HB + convert(F16->F32) + scale_f32 + ADD (5 -> 1 launch)
// and eliminates dead [M, N] F32 intermediate HBM2 traffic (~20 GB per 16K prefill).
// ============================================================================
template <bool R_MULT8>
__launch_bounds__(256, 4)
static __global__ void gemm_f16_f32_lora_b_scale_add_64x64_vega(
        const half  * __restrict__ A,        // [r, M]
        const float * __restrict__ B,        // [r, N]
        const float * __restrict__ res_base, // [M, N] (may alias dst)
        float       * __restrict__ dst,      // [M, N]
        const int M, const int N, const int r, const float scale) {
#if defined(__gfx900__)
    const int bx   = blockIdx.x;
    const int by   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int tx   = tid & 15;
    const int ty   = tid >> 4;
    const int lr   = tid >> 2;
    const int lane = tid & 3;
    const int lc   = lane * 4;

    __shared__ half2 As[16][68];
    __shared__ half2 Bs[16][68];

    float acc[4][4] = {};
    const half2 z2 = __float2half2_rn(0.0f);

    const int gm = bx * 64 + lr;
    const int gn = by * 64 + lr;
    const half  * a_row = A + (size_t) min(gm, M - 1) * (size_t) r;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) r;

    for (int k0 = 0; k0 < r; k0 += 32) {
        half2 ah[4], bh[4];
        const int koff = k0 + lane * 8;
        if constexpr (R_MULT8) {
            if (gm < M && koff < r) {
                const uint4 a0 = *reinterpret_cast<const uint4 *>(a_row + koff);
                const half2 * ap = reinterpret_cast<const half2 *>(&a0);
                ah[0] = ap[0]; ah[1] = ap[1]; ah[2] = ap[2]; ah[3] = ap[3];
            } else {
                ah[0] = z2; ah[1] = z2; ah[2] = z2; ah[3] = z2;
            }
            if (gn < N && koff < r) {
                const float4 b0 = *reinterpret_cast<const float4 *>(b_row + koff);
                const float4 b1 = *reinterpret_cast<const float4 *>(b_row + koff + 4);
                bh[0] = q8g_pkrtz(b0.x * scale, b0.y * scale);
                bh[1] = q8g_pkrtz(b0.z * scale, b0.w * scale);
                bh[2] = q8g_pkrtz(b1.x * scale, b1.y * scale);
                bh[3] = q8g_pkrtz(b1.z * scale, b1.w * scale);
            } else {
                bh[0] = z2; bh[1] = z2; bh[2] = z2; bh[3] = z2;
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int k = koff + c * 2;
                const half  a_lo = (gm < M && k     < r) ? a_row[k]     : __float2half(0.0f);
                const half  a_hi = (gm < M && k + 1 < r) ? a_row[k + 1] : __float2half(0.0f);
                ah[c] = __halves2half2(a_lo, a_hi);
                const float b_lo = (gn < N && k     < r) ? b_row[k]     * scale : 0.0f;
                const float b_hi = (gn < N && k + 1 < r) ? b_row[k + 1] * scale : 0.0f;
                bh[c] = q8g_pkrtz(b_lo, b_hi);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[lc + c][lr] = ah[c];
            Bs[lc + c][lr] = bh[c];
        }
        __syncthreads();

        half2 p[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) p[i][j] = z2;

        uint4 va[2], vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint4 *>(&Bs[0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[kk + 1][tx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&Bs[kk + 1][ty * 4]);
            }
            const half2 * av = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 pf = __half22float2(p[i][j]);
                acc[i][j] += pf.x + pf.y;
            }
        if (k0 + 32 < r) __syncthreads();
    }

    const bool vec4_ok = ((M & 3) == 0) && ((((uintptr_t) res_base | (uintptr_t) dst) & 15) == 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 64 + ty * 4 + j;
        if (col < N) {
            const int row0 = bx * 64 + tx * 4;
            if (vec4_ok && row0 + 3 < M) {
                const size_t idx = (size_t) col * (size_t) M + (size_t) row0;
                const float4 base = *reinterpret_cast<const float4 *>(res_base + idx);
                const float4 out  = make_float4(base.x + acc[0][j], base.y + acc[1][j], base.z + acc[2][j], base.w + acc[3][j]);
                *reinterpret_cast<float4 *>(dst + idx) = out;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = row0 + i;
                    if (row < M) {
                        const size_t idx = (size_t) col * (size_t) M + (size_t) row;
                        dst[idx] = res_base[idx] + acc[i][j];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A, B, res_base, dst, M, N, r, scale);
#endif
}

#endif // GGML_USE_HIP
