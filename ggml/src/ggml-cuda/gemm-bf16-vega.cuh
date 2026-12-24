#pragma once

// Fused Vega 10 (gfx900) Rapid Packed Math (v_pk_fma_f16 + v_mad_mix_f32)
// BF16 x F32 -> F32 GEMM replacing rocBLAS Cijk_Alik_Bljk_BSS_BH SGEMM on DFlash2 conv_proj & selector.
// Kill switch: GGML_HIP_BF16_GEMM_VEGA=0 (default 1).

#if defined(GGML_USE_HIP)

#include "gemm-qk-vega.cuh"

#if defined(__gfx900__)
static __device__ __forceinline__ half2 qbf_pair_to_h2(const uint32_t pair) {
    const float f0 = __uint_as_float(pair << 16);
    const float f1 = __uint_as_float(pair & 0xFFFF0000u);
    return qkg_pkrtz(f0, f1);
}

static __device__ __forceinline__ void qbf_cvt_bf16_8(const uint4 u, half2 out[4]) {
    out[0] = qbf_pair_to_h2(u.x);
    out[1] = qbf_pair_to_h2(u.y);
    out[2] = qbf_pair_to_h2(u.z);
    out[3] = qbf_pair_to_h2(u.w);
}
#endif

// -------------------------------------------------------------------------
// Single-wave64 ZERO-BARRIER 32x16x32 BF16 x F32 -> F32 for N <= 32
// 58 VGPR, 0 B spill, 3.5 KB LDS, 4 waves/SIMD.
// Cuts DFlash2 BF16 conv_proj 5.19x (0.612 -> 0.118 ms) & selector 1.52x!
// -------------------------------------------------------------------------
template <int SPLIT_K>
__launch_bounds__(64, 4)
static __global__ void gemm_bf16_f32_tn_w64_32x16x32_vega(
        const uint16_t * __restrict__ A,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int n_kb = K >> 5;
    const int kbp  = (n_kb + SPLIT_K - 1) / SPLIT_K;
    const int kb_start = bz * kbp;
    const int kb_end   = min(kb_start + kbp, n_kb);
    if (kb_start >= kb_end) {
        return;
    }

    __shared__ half2 As[16][36];
    __shared__ half2 Bs[16][20];

    float acc[2][4] = {};
    half2 p[2][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr_a   = tid >> 1;
    const int lane_a = tid & 1;
    const int gm     = bx * 32 + lr_a;
    const bool vm    = (gm < M);

    const int lr_b   = tid >> 2;
    const int lane_b = tid & 3;
    const int gn     = by * 16 + lr_b;
    const bool vn    = (gn < N);

    const uint16_t * a_row = A + (size_t) min(gm, M - 1) * (size_t) K;
    const float * b_row    = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
    float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
    if (vm) {
        const uint16_t * ap = a_row + (size_t) (kb_start << 5) + lane_a * 16;
        a0 = *reinterpret_cast<const uint4 *>(ap);
        a1 = *reinterpret_cast<const uint4 *>(ap + 8);
    }
    if (vn) {
        const float * bp = b_row + (size_t) (kb_start << 5) + lane_b * 8;
        b0 = *reinterpret_cast<const float4 *>(bp);
        b1 = *reinterpret_cast<const float4 *>(bp + 4);
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int lc = lane_a * 8;
        As[lc + 0][lr_a] = qbf_pair_to_h2(a0.x);
        As[lc + 1][lr_a] = qbf_pair_to_h2(a0.y);
        As[lc + 2][lr_a] = qbf_pair_to_h2(a0.z);
        As[lc + 3][lr_a] = qbf_pair_to_h2(a0.w);
        As[lc + 4][lr_a] = qbf_pair_to_h2(a1.x);
        As[lc + 5][lr_a] = qbf_pair_to_h2(a1.y);
        As[lc + 6][lr_a] = qbf_pair_to_h2(a1.z);
        As[lc + 7][lr_a] = qbf_pair_to_h2(a1.w);
        Bs[lane_b * 4 + 0][lr_b] = qkg_pkrtz(b0.x, b0.y);
        Bs[lane_b * 4 + 1][lr_b] = qkg_pkrtz(b0.z, b0.w);
        Bs[lane_b * 4 + 2][lr_b] = qkg_pkrtz(b1.x, b1.y);
        Bs[lane_b * 4 + 3][lr_b] = qkg_pkrtz(b1.z, b1.w);
        asm volatile("" ::: "memory");

        const int nkb = kb + 1;
        if (nkb < kb_end) {
            if (vm) {
                const uint16_t * ap = a_row + (size_t) (nkb << 5) + lane_a * 16;
                a0 = *reinterpret_cast<const uint4 *>(ap);
                a1 = *reinterpret_cast<const uint4 *>(ap + 8);
            }
            if (vn) {
                const float * bp = b_row + (size_t) (nkb << 5) + lane_b * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint2 va = *reinterpret_cast<const uint2 *>(&As[kk][tx * 2]);
            const uint4 vb = *reinterpret_cast<const uint4 *>(&Bs[kk][ty * 4]);
            const half2 * av = reinterpret_cast<const half2 *>(&va);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }

        if ((kb & 3) == 3 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }
        asm volatile("" ::: "memory");
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 16 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = bx * 32 + tx * 2 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) {
                        C[(size_t) col * (size_t) sd1 + r] = acc[i][j];
                    } else {
                        atomicAdd(&C[(size_t) col * (size_t) sd1 + r], acc[i][j]);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, N, K, sb1, sd1);
#endif
}

// -------------------------------------------------------------------------
// 64x64x32 BF16 x F32 -> F32 (256 thr, occ=3, 0 B spill) for N > 32
// -------------------------------------------------------------------------
template <int SPLIT_K>
__launch_bounds__(256, 3)
static __global__ void gemm_bf16_f32_tn_64x64x32_vega(
        const uint16_t * __restrict__ A,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    int bx, by;
    qkg_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int n_kb = K >> 5;
    const int kbp  = (n_kb + SPLIT_K - 1) / SPLIT_K;
    const int kb_start = blockIdx.z * kbp;
    const int kb_end   = min(kb_start + kbp, n_kb);
    if (kb_start >= kb_end) {
        return;
    }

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
    const bool vm  = (gm < M);
    const bool vn  = (gn < N);

    const uint16_t * a_row = A + (size_t) min(gm, M - 1) * (size_t) K;
    const float * b_row    = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    {
        uint4 av = vm ? *reinterpret_cast<const uint4 *>(a_row + (size_t) (kb_start << 5) + lane * 8) : make_uint4(0, 0, 0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (vn) {
            const float * bp = b_row + (size_t) (kb_start << 5) + lane * 8;
            b0 = *reinterpret_cast<const float4 *>(bp);
            b1 = *reinterpret_cast<const float4 *>(bp + 4);
        }
        half2 ah[4], bh[4];
        qbf_cvt_bf16_8(av, ah);
        qkg_cvt_f32_8(b0, b1, bh);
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
        const int nkb = kb + 1;
        uint4 av = make_uint4(0, 0, 0, 0);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (nkb < kb_end) {
            if (vm) av = *reinterpret_cast<const uint4 *>(a_row + (size_t) (nkb << 5) + lane * 8);
            if (vn) {
                const float * bp = b_row + (size_t) (nkb << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 va[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 vb = *reinterpret_cast<const uint4 *>(&Bs[cur][kk][ty * 4]);
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
            }
            const half2 * av2 = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bv2 = reinterpret_cast<const half2 *>(&vb);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av2[i], bv2[j], p[i][j]);
        }

        if ((kb & 3) == 3 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (nkb < kb_end) {
            half2 ah[4], bh[4];
            qbf_cvt_bf16_8(av, ah);
            qkg_cvt_f32_8(b0, b1, bh);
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
        const int col = by * 64 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) {
                        C[(size_t) col * (size_t) sd1 + r] = acc[i][j];
                    } else {
                        atomicAdd(&C[(size_t) col * (size_t) sd1 + r], acc[i][j]);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A, B, C, M, N, K, sb1, sd1);
#endif
}

static bool ggml_hip_bf16_gemm_vega_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_HIP_BF16_GEMM_VEGA");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

static bool ggml_hip_try_gemm_bf16_vega(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ggml_hip_bf16_gemm_vega_enabled()) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_prec_get_acc(dst) == GGML_PREC_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int M = (int) src0->ne[1];
    const int N = (int) src1->ne[1];
    const int K = (int) src0->ne[0];
    if (K < 64 || (K & 31) != 0 || M <= 0 || N < 5 || N > 512) {
        return false;
    }
    const int64_t sb1 = src1->nb[1] / sizeof(float);
    const int64_t sd1 = dst->nb[1]  / sizeof(float);
    if ((sb1 & 3) != 0 || (((uintptr_t) src0->data | (uintptr_t) src1->data) & 15) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const uint16_t * A = (const uint16_t *) src0->data;
    const float * B = (const float *) src1->data;
    float * C = (float *) dst->data;
    const int n_kb = K >> 5;

    if (N <= 32) {
        const int gx = (M + 31) / 32;
        const int gy = (N + 15) / 16;
        if (gx * gy <= 64 && n_kb >= 32) {
            CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
            gemm_bf16_f32_tn_w64_32x16x32_vega<8><<<dim3(gx, gy, 8), 64, 0, stream>>>(A, B, C, M, N, K, sb1, sd1);
        } else if (gx * gy <= 128 && n_kb >= 16) {
            CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
            gemm_bf16_f32_tn_w64_32x16x32_vega<4><<<dim3(gx, gy, 4), 64, 0, stream>>>(A, B, C, M, N, K, sb1, sd1);
        } else {
            gemm_bf16_f32_tn_w64_32x16x32_vega<1><<<dim3(gx, gy, 1), 64, 0, stream>>>(A, B, C, M, N, K, sb1, sd1);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    const int gx = (M + 63) / 64;
    const int gy = (N + 63) / 64;
    if (gx * gy <= 128 && n_kb >= 16) {
        CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
        gemm_bf16_f32_tn_64x64x32_vega<4><<<dim3(gx, gy, 4), 256, 0, stream>>>(A, B, C, M, N, K, sb1, sd1);
    } else {
        gemm_bf16_f32_tn_64x64x32_vega<1><<<dim3(gx, gy, 1), 256, 0, stream>>>(A, B, C, M, N, K, sb1, sd1);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // GGML_USE_HIP
