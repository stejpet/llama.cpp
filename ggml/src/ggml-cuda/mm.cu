#include "common-arch.cuh"
#include "common-math.cuh"
#include "common-context.cuh"
#include "mm.cuh"
#include "convert.cuh"
#include "fp8.cuh"
#include "fusion.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "mmq-few.cuh"
#include "gemm-q8-vega.cuh"
#include "gemm-f32-bf16-vega.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "mm-small-k.cuh"

#include <cctype>
#include <cstring>

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// the output type of the cuBLAS GEMM for a compute type: F32 or the compute type (the BF16 GEMM writes a BF16 dst directly)
static ggml_type ggml_cuda_cublas_preferred_type(const ggml_type compute_type, const ggml_type type_dst, const int cc) {
    switch (compute_type) {
        case GGML_TYPE_F16:
            return cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        case GGML_TYPE_BF16:
            return type_dst == GGML_TYPE_BF16 || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_CDNA(cc) ?
                GGML_TYPE_BF16 : GGML_TYPE_F32;
        default:
            return GGML_TYPE_F32;
    }
}

// returns true if the GEMM applied the weight scale of dst
#if defined(GGML_USE_HIP)
// High-throughput gfx900 F16 TN GEMM with split-K (C = A^T * B) for small-M/N large-K shapes
// (e.g. M=260, N=512, K=8192 hc_*_down_inject) where rocBLAS Tensile falls back to 3.4 TFLOPS MT16x16x24.
// Tile: BM=64, BN=64, BK=32, 256 threads (16x16, 4x4 sub-tile), transposed LDS (ds_read_b128),
// half2 v_pk_fma_f16 inner loop flushed to FP32 every BK=32 K-steps.
template <int SPLIT_K>
__launch_bounds__(256, 2)
static __global__ void gemm_f16_tn_64x64x32_splitk(
        const half * __restrict__ A,
        const half * __restrict__ B,
        float * __restrict__ C_partial,
        const int M, const int N, const int K) {
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bz = blockIdx.z;
    const int tid = threadIdx.x;
    const int tx = tid & 15; // 0..15 -> 4 M
    const int ty = tid >> 4; // 0..15 -> 4 N

    const int k_per_split = ((K / SPLIT_K) / 32) * 32;
    const int k_start = bz * k_per_split;
    const int k_end   = (bz == SPLIT_K - 1) ? K : (k_start + k_per_split);

    __shared__ half2 As[16][68];
    __shared__ half2 Bs[16][68];

    float acc[4][4] = {};
    const int lr = tid >> 2;       // 0..63
    const int lc = (tid & 3) * 4;  // 0, 4, 8, 12 (half2)
    const int gm = bx * 64 + lr;
    const int gn = by * 64 + lr;

    uint4 a0 = (k_start < k_end && gm < M) ? *reinterpret_cast<const uint4 *>(A + (size_t) gm * K + k_start + lc * 2) : make_uint4(0, 0, 0, 0);
    uint4 b0 = (k_start < k_end && gn < N) ? *reinterpret_cast<const uint4 *>(B + (size_t) gn * K + k_start + lc * 2) : make_uint4(0, 0, 0, 0);

    for (int k = k_start; k < k_end; k += 32) {
        const half2 * ah = reinterpret_cast<const half2 *>(&a0);
        const half2 * bh = reinterpret_cast<const half2 *>(&b0);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[lc + c][lr] = ah[c];
            Bs[lc + c][lr] = bh[c];
        }
        __syncthreads();

        if (k + 32 < k_end) {
            a0 = (gm < M) ? *reinterpret_cast<const uint4 *>(A + (size_t) gm * K + k + 32 + lc * 2) : make_uint4(0, 0, 0, 0);
            b0 = (gn < N) ? *reinterpret_cast<const uint4 *>(B + (size_t) gn * K + k + 32 + lc * 2) : make_uint4(0, 0, 0, 0);
        }

        half2 p[4][4];
        const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[i][j] = z2;
            }
        }

        // LDS register ping-pong: overlap next kk's 2x ds_read_b128 (~20 cycles) with current 16x v_pk_fma_f16!
        uint4 va_buf[2], vb_buf[2];
        va_buf[0] = *reinterpret_cast<const uint4 *>(&As[0][tx * 4]);
        vb_buf[0] = *reinterpret_cast<const uint4 *>(&Bs[0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va_buf[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[kk + 1][tx * 4]);
                vb_buf[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&Bs[kk + 1][ty * 4]);
            }
            const half2 * av = reinterpret_cast<const half2 *>(&va_buf[kk & 1]);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb_buf[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#if defined(GGML_USE_HIP) && defined(__gfx900__) && defined(FAST_FP16_AVAILABLE)
                ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
#else
                acc[i][j] += __low2float(p[i][j]) + __high2float(p[i][j]);
#endif
            }
        }

        __syncthreads();
    }

    float * C_slice = C_partial + (size_t) bz * M * N;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 64 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = bx * 64 + tx * 4 + i;
                if (row < M) {
                    C_slice[(size_t) col * M + row] = acc[i][j];
                }
            }
        }
    }
}

template <int SPLIT_K, typename dst_t, bool APPLY_SCALE = false>
static __global__ void reduce_splitk_out(const float * __restrict__ C_partial, dst_t * __restrict__ C, const int64_t MN, const float scale = 1.0f) {
    const int64_t idx = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < MN) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            const float4 v = *reinterpret_cast<const float4 *>(C_partial + (size_t) s * MN + idx);
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        if constexpr (APPLY_SCALE) {
            sum.x *= scale;
            sum.y *= scale;
            sum.z *= scale;
            sum.w *= scale;
        }
        if constexpr (std::is_same_v<dst_t, float>) {
            *reinterpret_cast<float4 *>(C + idx) = sum;
        } else {
            C[idx + 0] = __float2half(sum.x);
            C[idx + 1] = __float2half(sum.y);
            C[idx + 2] = __float2half(sum.z);
            C[idx + 3] = __float2half(sum.w);
        }
    } else {
        for (int64_t i = idx; i < MN && i < idx + 4; ++i) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < SPLIT_K; ++s) {
                sum += C_partial[(size_t) s * MN + i];
            }
            if constexpr (APPLY_SCALE) {
                sum *= scale;
            }
            if constexpr (std::is_same_v<dst_t, float>) {
                C[i] = sum;
            } else {
                C[i] = __float2half(sum);
            }
        }
    }
}

template <int SPLIT_K, bool APPLY_SCALE = false>
static __global__ void reduce_splitk_rows_f32(
        const float * __restrict__ C_partial, float * __restrict__ C,
        const int M_lim, const int M_ld, const int N, const float scale = 1.0f) {
    const int64_t MN_full = (int64_t) M_ld * (int64_t) N;
    const int m4 = M_lim >> 2;
    const int64_t total4 = (int64_t) m4 * (int64_t) N;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const int col = (int) (idx / m4);
    const int r4  = (int) (idx % m4) * 4;
    const int64_t off = (int64_t) col * (int64_t) M_ld + r4;
    float4 sum = *reinterpret_cast<const float4 *>(C_partial + off);
#pragma unroll
    for (int k = 1; k < SPLIT_K; ++k) {
        const float4 v = *reinterpret_cast<const float4 *>(C_partial + (size_t) k * (size_t) MN_full + off);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    if constexpr (APPLY_SCALE) {
        sum.x *= scale;
        sum.y *= scale;
        sum.z *= scale;
        sum.w *= scale;
    }
    *reinterpret_cast<float4 *>(C + off) = sum;
}

static bool ggml_hip_q8_128_v2_enabled() {
    static const bool enabled = []() {
        const char * v = getenv("GGML_HIP_Q8_128_V2");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

static bool ggml_hip_hc_down_split_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_HC_DOWN_SPLIT");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}
#endif

#if defined(GGML_USE_HIP)
static bool ggml_hip_gemm_kstagger_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_GEMM_KSTAGGER");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

static bool ggml_cuda_mul_mat_q8_0_f32_vega(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const bool enabled = []() {
        const char * v = getenv("GGML_HIP_Q8_GEMM");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    if (!enabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_VEGA) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K <= 0 || (K & 31) != 0 || M <= 0 || N <= 16) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if ((((uintptr_t) src1->data) & 15) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int n_kb = (int) (K >> 5);
    const int64_t MN = M * N;
    const int64_t red_blocks = ((MN + 3) / 4 + 255) / 256;

    const int64_t tiles64 = ((M + 63) / 64) * ((N + 63) / 64);
    if (ggml_hip_gemm_kstagger_enabled()) {
        if (ggml_hip_hc_down_split_enabled() && M >= 128 && M <= 512 && (M & 127) > 0 && (M & 127) <= 4 && N >= 256 && K >= 4096 && n_kb >= 16) {
            constexpr int SK = 8;
            const int M_main = (int) (M & ~127);
            const int M_tail = (int) (M - M_main);
            ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
            const dim3 grid(M_main / 128, (N + 127) / 128, SK);
            if (ggml_hip_q8_128_v2_enabled()) {
                if ((N & 127) == 0) {
                    gemm_q8_0_f32_tn_128x128x32_splitk_v2_vega<SK, true><<<grid, 512, 0, stream>>>(
                        src0->data, (const float *) src1->data, c_part.get(), M_main, (int) M, (int) N, (int) K);
                } else {
                    gemm_q8_0_f32_tn_128x128x32_splitk_v2_vega<SK, false><<<grid, 512, 0, stream>>>(
                        src0->data, (const float *) src1->data, c_part.get(), M_main, (int) M, (int) N, (int) K);
                }
            } else {
                gemm_q8_0_f32_tn_128x128x32_splitk_vega<SK, true><<<grid, 512, 0, stream>>>(
                    src0->data, (const float *) src1->data, c_part.get(), M_main, (int) M, (int) N, (int) K);
            }
            const int64_t rb_main = (((int64_t) (M_main >> 2) * N) + 255) / 256;
            reduce_splitk_rows_f32<SK, false><<<rb_main, 256, 0, stream>>>(
                c_part.get(), (float *) dst->data, M_main, (int) M, (int) N);
            gemm_q8_0_f32_tn_tail4_stagger_vega<false><<<(int) ((N + 1) / 2), 256, 0, stream>>>(
                src0->data, (const float *) src1->data, (float *) dst->data, M_main, M_tail, (int) M, (int) N, (int) K);
        } else if (M >= 128 && M <= 512 && K >= 4096 && N >= 64 && n_kb >= 16) {
            constexpr int SK = 4;
            ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
            const dim3 grid((M + 127) / 128, (N + 63) / 64, SK);
            gemm_q8_0_f32_tn_128x64x32_vega<SK, true><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
            reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
        } else if (M <= 128 && K >= 1024 && n_kb >= 16) {
            constexpr int SK = 8;
            ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
            const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
            gemm_q8_0_f32_tn_64x64x32_vega<SK, true><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
            reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
        } else if (ggml_hip_hc_down_split_enabled() && M >= 256 && M <= 512 && (M & 127) == 0 && N >= 256 && K >= 2048 && n_kb >= 16) {
            constexpr int SK = 4;
            ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
            const dim3 grid((M + 127) / 128, (N + 127) / 128, SK);
            if (ggml_hip_q8_128_v2_enabled()) {
                if ((N & 127) == 0) {
                    gemm_q8_0_f32_tn_128x128x32_splitk_v2_vega<SK, true><<<grid, 512, 0, stream>>>(
                        src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) M, (int) N, (int) K);
                } else {
                    gemm_q8_0_f32_tn_128x128x32_splitk_v2_vega<SK, false><<<grid, 512, 0, stream>>>(
                        src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) M, (int) N, (int) K);
                }
            } else {
                gemm_q8_0_f32_tn_128x128x32_splitk_vega<SK, true><<<grid, 512, 0, stream>>>(
                    src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) M, (int) N, (int) K);
            }
            reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
        } else if (M >= 256 && M <= 512 && N >= 128 && K >= 1024 && n_kb >= 8) {
            constexpr int SK = 2;
            ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
            const dim3 grid((M + 127) / 128, (N + 63) / 64, SK);
            gemm_q8_0_f32_tn_128x64x32_vega<SK, true><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
            reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
        } else if (((M <= 512 && K >= 4096) || (M <= 512 && tiles64 <= 32) || (N <= 64 && M <= 4096)) && K >= 1024 && n_kb >= 16) {
            constexpr int SK = 4;
            ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
            const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
            gemm_q8_0_f32_tn_64x64x32_vega<SK, true><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
            reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
        } else if (M <= 512) {
            const dim3 grid((M + 63) / 64, (N + 63) / 64, 1);
            gemm_q8_0_f32_tn_64x64x32_vega<1, true><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
        } else if (M >= 2048 && N >= 256 && K >= 512) {
            const dim3 grid((M + 127) / 128, (N + 127) / 128, 1);
            if (ggml_hip_q8_128_v2_enabled()) {
                if (((M & 127) == 0) && ((N & 127) == 0)) {
                    gemm_q8_0_f32_tn_128x128x32_v2_vega<true><<<grid, 512, 0, stream>>>(
                        src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
                } else {
                    gemm_q8_0_f32_tn_128x128x32_v2_vega<false><<<grid, 512, 0, stream>>>(
                        src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
                }
            } else {
                gemm_q8_0_f32_tn_128x128x32_vega<true><<<grid, 512, 0, stream>>>(
                    src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
            }
        } else {
            const dim3 grid((M + 127) / 128, (N + 63) / 64, 1);
            gemm_q8_0_f32_tn_128x64x32_vega<1, true><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
        }
    } else if (((M <= 512 && K >= 4096) || (M <= 128 && K >= 1024)) && n_kb >= 32) {
        constexpr int SK = 16;
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
        gemm_q8_0_f32_tn_64x64x32_vega<SK, false><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
    } else if (((M <= 512 && tiles64 <= 32) || (N <= 64 && M <= 4096)) && K >= 1024 && n_kb >= 16) {
        constexpr int SK = 4;
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
        gemm_q8_0_f32_tn_64x64x32_vega<SK, false><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
    } else if (M <= 512) {
        const dim3 grid((M + 63) / 64, (N + 63) / 64, 1);
        gemm_q8_0_f32_tn_64x64x32_vega<1, false><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
    } else if (M >= 2048 && N >= 256 && K >= 1024) {
        const dim3 grid((M + 127) / 128, (N + 127) / 128, 1);
        gemm_q8_0_f32_tn_128x128x32_vega<false><<<grid, 512, 0, stream>>>(
            src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
    } else {
        const dim3 grid((M + 127) / 128, (N + 63) / 64, 1);
        gemm_q8_0_f32_tn_128x64x32_vega<1, false><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
    }
    return true;
}




bool ggml_cuda_mul_mat_q8_0_f32_gu_swiglu_vega(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate,
        const ggml_tensor * w_up,
        const ggml_tensor * src1,
        ggml_tensor       * dst) {
    static const bool enabled = []() {
        const char * v = getenv("GGML_HIP_Q8_GEMM");
        if (v && v[0] == '0' && v[1] == '\0') return false;
        const char * v2 = getenv("GGML_HIP_Q8_GU_SWIGLU");
        return !(v2 && v2[0] == '0' && v2[1] == '\0');
    }();
    if (!enabled) return false;
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) return false;
    if (w_gate->type != GGML_TYPE_Q8_0 || w_up->type != GGML_TYPE_Q8_0 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const int64_t K = w_gate->ne[0], M = w_gate->ne[1], N = src1->ne[1];
    if (w_up->ne[0] != K || w_up->ne[1] != M || src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N) return false;
    if (K < 1024 || (K & 31) != 0 || M < 256 || M > 1024 || N < 128) return false;
    if (w_gate->ne[2] != 1 || w_gate->ne[3] != 1 || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
            src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) return false;
    if (!ggml_is_contiguous(w_gate) || !ggml_is_contiguous(w_up) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if ((((uintptr_t) src1->data) & 15) != 0) return false;

    const int64_t nM = (M + 127) / 128;
    const int64_t nN = (N + 127) / 128;
    const int64_t tiles_gu = 2 * nM * nN;
    if (tiles_gu > 64 || (K >> 5) < 8) return false;

    cudaStream_t stream = ctx.stream();
    constexpr int SK = 2;
    const int64_t MN = M * N;
    ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) (2 * SK) * (size_t) MN);
    float * cg = c_part.get();
    float * cu = c_part.get() + (size_t) SK * (size_t) MN;
    const dim3 grid(2 * nM, nN, SK);
    const bool stag = ggml_hip_gemm_kstagger_enabled();
    if (stag && ggml_hip_q8_128_v2_enabled()) {
        if (((M & 127) == 0) && ((N & 127) == 0)) {
            gemm_q8_0_f32_tn_128x128x32_gu_splitk_v2_vega<SK, true><<<grid, 512, 0, stream>>>(
                w_gate->data, w_up->data, (const float *) src1->data, cg, cu, (int) M, (int) N, (int) K);
        } else {
            gemm_q8_0_f32_tn_128x128x32_gu_splitk_v2_vega<SK, false><<<grid, 512, 0, stream>>>(
                w_gate->data, w_up->data, (const float *) src1->data, cg, cu, (int) M, (int) N, (int) K);
        }
    } else if (stag) {
        gemm_q8_0_f32_tn_128x128x32_gu_splitk_vega<SK, true><<<grid, 512, 0, stream>>>(
            w_gate->data, w_up->data, (const float *) src1->data, cg, cu, (int) M, (int) N, (int) K);
    } else {
        gemm_q8_0_f32_tn_128x128x32_gu_splitk_vega<SK, false><<<grid, 512, 0, stream>>>(
            w_gate->data, w_up->data, (const float *) src1->data, cg, cu, (int) M, (int) N, (int) K);
    }
    const int64_t red_blocks = ((MN + 3) / 4 + 255) / 256;
    reduce_splitk_swiglu_f32<SK><<<red_blocks, 256, 0, stream>>>(cg, cu, (float *) dst->data, MN);
    return true;
}

bool ggml_cuda_mul_mat_q8_0_f32_vega_scaled(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, float scale) {
    static const bool enabled = []() {
        const char * v = getenv("GGML_HIP_Q8_GEMM");
        if (v && v[0] == '0' && v[1] == '\0') return false;
        const char * v2 = getenv("GGML_HIP_Q8_GEMM_SCALE_FUSE");
        return !(v2 && v2[0] == '0' && v2[1] == '\0');
    }();
    if (!enabled) return false;
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) return false;
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    if (K < 4096 || (K & 31) != 0 || M <= 0 || M > 512 || N <= 16) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if ((((uintptr_t) src1->data) & 15) != 0) return false;

    cudaStream_t stream = ctx.stream();
    const int64_t MN = M * N;
    const int64_t red_blocks = ((MN + 3) / 4 + 255) / 256;
    if (ggml_hip_gemm_kstagger_enabled() && ggml_hip_hc_down_split_enabled() &&
            M >= 128 && (M & 127) > 0 && (M & 127) <= 4 && N >= 256 && K >= 4096) {
        constexpr int SK = 8;
        const int M_main = (int) (M & ~127);
        const int M_tail = (int) (M - M_main);
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid(M_main / 128, (N + 127) / 128, SK);
        if (ggml_hip_q8_128_v2_enabled()) {
            if ((N & 127) == 0) {
                gemm_q8_0_f32_tn_128x128x32_splitk_v2_vega<SK, true><<<grid, 512, 0, stream>>>(
                    src0->data, (const float *) src1->data, c_part.get(), M_main, (int) M, (int) N, (int) K);
            } else {
                gemm_q8_0_f32_tn_128x128x32_splitk_v2_vega<SK, false><<<grid, 512, 0, stream>>>(
                    src0->data, (const float *) src1->data, c_part.get(), M_main, (int) M, (int) N, (int) K);
            }
        } else {
            gemm_q8_0_f32_tn_128x128x32_splitk_vega<SK, true><<<grid, 512, 0, stream>>>(
                src0->data, (const float *) src1->data, c_part.get(), M_main, (int) M, (int) N, (int) K);
        }
        const int64_t rb_main = (((int64_t) (M_main >> 2) * N) + 255) / 256;
        reduce_splitk_rows_f32<SK, true><<<rb_main, 256, 0, stream>>>(
            c_part.get(), (float *) dst->data, M_main, (int) M, (int) N, scale);
        gemm_q8_0_f32_tn_tail4_stagger_vega<true><<<(int) ((N + 1) / 2), 256, 0, stream>>>(
            src0->data, (const float *) src1->data, (float *) dst->data, M_main, M_tail, (int) M, (int) N, (int) K, scale);
    } else if (ggml_hip_gemm_kstagger_enabled() && M >= 128 && N >= 64) {
        constexpr int SK = 4;
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid((M + 127) / 128, (N + 63) / 64, SK);
        gemm_q8_0_f32_tn_128x64x32_vega<SK, true><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        reduce_splitk_out<SK, float, true><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN, scale);
    } else if (ggml_hip_gemm_kstagger_enabled()) {
        constexpr int SK = 16;
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
        gemm_q8_0_f32_tn_64x64x32_vega<SK, true><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        reduce_splitk_out<SK, float, true><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN, scale);
    } else {
        constexpr int SK = 16;
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
        gemm_q8_0_f32_tn_64x64x32_vega<SK, false><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        reduce_splitk_out<SK, float, true><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN, scale);
    }
    return true;
}


static bool ggml_hip_lora_prefill_fuse_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_LORA_PREFILL_FUSE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

static bool ggml_cuda_mul_mat_f16_f32_vega_lora_a(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!ggml_hip_lora_prefill_fuse_enabled()) return false;
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) return false;
    if (src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    if (K < 512 || (K & 31) != 0 || M < 1 || M > 128 || N <= 8) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if ((((uintptr_t) src0->data | (uintptr_t) src1->data) & 15) != 0) return false;

    cudaStream_t stream = ctx.stream();
    const int64_t MN = M * N;
    const int64_t red_blocks = ((MN + 3) / 4 + 255) / 256;

    if (M <= 64 && (K & 63) == 0) {
        const int n_kb64 = (int) (K >> 6);
        const int64_t tiles32 = ((M + 31) / 32) * ((N + 31) / 32);
        if (tiles32 <= 32 && n_kb64 >= 64) {
            constexpr int SK = 16;
            ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
            const dim3 grid((M + 31) / 32, (N + 31) / 32, SK);
            gemm_f16_f32_tn_32x32x64_wide_vega<SK><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
            reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
        } else if (tiles32 <= 64 && n_kb64 >= 16) {
            constexpr int SK = 8;
            ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
            const dim3 grid((M + 31) / 32, (N + 31) / 32, SK);
            gemm_f16_f32_tn_32x32x64_wide_vega<SK><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
            reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
        } else if (tiles32 <= 128 && n_kb64 >= 8) {
            constexpr int SK = 4;
            ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
            const dim3 grid((M + 31) / 32, (N + 31) / 32, SK);
            gemm_f16_f32_tn_32x32x64_wide_vega<SK><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
            reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
        } else {
            const dim3 grid((M + 31) / 32, (N + 31) / 32, 1);
            gemm_f16_f32_tn_32x32x64_wide_vega<1><<<grid, 256, 0, stream>>>(
                src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
        }
        return true;
    }

    const int n_kb = (int) (K >> 5);
    const int64_t tiles64 = ((M + 63) / 64) * ((N + 63) / 64);

    if (tiles64 <= 16 && n_kb >= 16) {
        constexpr int SK = 8;
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
        gemm_f16_f32_tn_64x64x32_vega<SK><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
    } else if (tiles64 <= 64 && n_kb >= 16) {
        constexpr int SK = 4;
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
        gemm_f16_f32_tn_64x64x32_vega<SK><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
    } else {
        const dim3 grid((M + 63) / 64, (N + 63) / 64, 1);
        gemm_f16_f32_tn_64x64x32_vega<1><<<grid, 256, 0, stream>>>(
            src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
    }
    return true;
}

bool ggml_cuda_mul_mat_f16_lora_b_scale_add_vega(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * lora_b,
        const ggml_tensor * tmp,
        const ggml_tensor * res_base,
        ggml_tensor       * dst,
        const float         scale) {
    if (!ggml_hip_lora_prefill_fuse_enabled()) return false;
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) return false;
    if (lora_b->type != GGML_TYPE_F16 || tmp->type != GGML_TYPE_F32 ||
            res_base->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const int64_t r = lora_b->ne[0], M = lora_b->ne[1], N = tmp->ne[1];
    if (r < 1 || r > 128 || M < 1 || N <= 8 || tmp->ne[0] != r) return false;
    if (lora_b->ne[2] != 1 || lora_b->ne[3] != 1 || tmp->ne[2] != 1 || tmp->ne[3] != 1) return false;
    if (!ggml_is_contiguous(lora_b) || !ggml_is_contiguous(tmp) ||
            !ggml_is_contiguous(res_base) || !ggml_is_contiguous(dst)) return false;

    const dim3 grid((M + 63) / 64, (N + 63) / 64, 1);
    const bool r_mult8 = ((r & 7) == 0) && ((((uintptr_t) lora_b->data | (uintptr_t) tmp->data) & 15) == 0);
    if (r_mult8) {
        gemm_f16_f32_lora_b_scale_add_64x64_vega<true><<<grid, 256, 0, ctx.stream()>>>(
            (const half *) lora_b->data, (const float *) tmp->data,
            (const float *) res_base->data, (float *) dst->data,
            (int) M, (int) N, (int) r, scale);
    } else {
        gemm_f16_f32_lora_b_scale_add_64x64_vega<false><<<grid, 256, 0, ctx.stream()>>>(
            (const half *) lora_b->data, (const float *) tmp->data,
            (const float *) res_base->data, (float *) dst->data,
            (int) M, (int) N, (int) r, scale);
    }
    return true;
}

static bool ggml_cuda_mul_mat_bf16_f32_vega(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_F32_BF16_GEMM");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (!enabled) return false;
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) return false;
    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    static const bool small_n = []() {
        const char * e = getenv("GGML_HIP_F32_BF16_SMALLN");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    if (K < 256 || (K & 31) != 0 || M < 32 || N <= (small_n ? 8 : 31)) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if ((((uintptr_t) src0->data | (uintptr_t) src1->data) & 15) != 0) return false;

    cudaStream_t stream = ctx.stream();
    const int n_kb = (int) (K >> 5);
    const int64_t MN = M * N;
    const int64_t red_blocks = ((MN + 3) / 4 + 255) / 256;
    const int64_t tiles64 = ((M + 63) / 64) * ((N + 63) / 64);

    const bool stag = ggml_hip_gemm_kstagger_enabled();
    if (M >= 2048 && N >= 128 && K >= 1024) {
        const dim3 grid((M + 127) / 128, (N + 127) / 128, 1);
        if (stag) gemm_bf16_f32_tn_128x128x32_vega<true><<<grid, 512, 0, stream>>>(src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
        else      gemm_bf16_f32_tn_128x128x32_vega<false><<<grid, 512, 0, stream>>>(src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
    } else if (tiles64 <= 64 && K >= 1024 && n_kb >= 16) {
        constexpr int SK = 4;
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
        if (stag) gemm_bf16_f32_tn_64x64x32_vega<SK, true><<<grid, 256, 0, stream>>>(src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        else      gemm_bf16_f32_tn_64x64x32_vega<SK, false><<<grid, 256, 0, stream>>>(src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
    } else {
        const dim3 grid((M + 63) / 64, (N + 63) / 64, 1);
        if (stag) gemm_bf16_f32_tn_64x64x32_vega<1, true><<<grid, 256, 0, stream>>>(src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
        else      gemm_bf16_f32_tn_64x64x32_vega<1, false><<<grid, 256, 0, stream>>>(src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
    }
    return true;
}

static bool ggml_cuda_mul_mat_f32_f32_vega(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_F32_BF16_GEMM");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (!enabled) return false;
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) return false;
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    static const bool small_n = []() {
        const char * e = getenv("GGML_HIP_F32_BF16_SMALLN");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    if (K < 1024 || (K & 15) != 0 || M < 32 || M > 512 || N <= (small_n ? 8 : 31)) return false;
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) return false;
    if ((((uintptr_t) src0->data | (uintptr_t) src1->data) & 15) != 0) return false;

    cudaStream_t stream = ctx.stream();
    const int n_kb = (int) (K >> 4);
    const int64_t MN = M * N;
    const int64_t red_blocks = ((MN + 3) / 4 + 255) / 256;
    const int64_t tiles64 = ((M + 63) / 64) * ((N + 63) / 64);

    const bool stag = ggml_hip_gemm_kstagger_enabled();
    if (tiles64 <= 64 && n_kb >= 16) {
        constexpr int SK = 4;
        ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
        const dim3 grid((M + 63) / 64, (N + 63) / 64, SK);
        if (stag) gemm_f32_f32_tn_64x64x16_vega<SK, true><<<grid, 256, 0, stream>>>((const float *) src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        else      gemm_f32_f32_tn_64x64x16_vega<SK, false><<<grid, 256, 0, stream>>>((const float *) src0->data, (const float *) src1->data, c_part.get(), (int) M, (int) N, (int) K);
        reduce_splitk_out<SK, float><<<red_blocks, 256, 0, stream>>>(c_part.get(), (float *) dst->data, MN);
    } else {
        const dim3 grid((M + 63) / 64, (N + 63) / 64, 1);
        if (stag) gemm_f32_f32_tn_64x64x16_vega<1, true><<<grid, 256, 0, stream>>>((const float *) src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
        else      gemm_f32_f32_tn_64x64x16_vega<1, false><<<grid, 256, 0, stream>>>((const float *) src0->data, (const float *) src1->data, (float *) dst->data, (int) M, (int) N, (int) K);
    }
    return true;
}
#endif

template<ggml_type compute_type>
static bool ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    // the GEMM writes F32 or the compute type, see ggml_cuda_cublas_preferred_type
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == compute_type);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / ggml_type_size(dst->type);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    char * dst_ptr = (char *) dst->data;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    if (dst->type == GGML_TYPE_F32) {
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    }

    bool scale_alpha = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    // a per-tensor weight scale is passed as alpha in device memory if the GEMM takes F32 scalars
    // NVIDIA only: the HIP and MUSA headers do not map the pointer mode, and it is not tested there
    // HGGC does not support device scalars
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    ggml_cuda_pool_alloc<float> beta_dev(ctx.pool());
    if (scale != nullptr && ggml_nelements(scale) == 1 && cu_compute_type == CUBLAS_COMPUTE_32F) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32);
        beta_dev.alloc(1);
        CUDA_CHECK(cudaMemsetAsync(beta_dev.get(), 0, sizeof(float), main_stream));
        alpha = scale->data;
        beta  = beta_dev.get();
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_DEVICE));
        scale_alpha = true;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
#if defined(GGML_USE_HIP)
        if (compute_type == GGML_TYPE_F16 && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VEGA && ne11 >= 64 &&
                ne01 > 8192) {
            // Work around gfx900 rocBLAS Tensile slow 1-wave fallbacks:
            // - M=12288 -> MT32x32x16 (5.7 TFLOPS) -> chunk by 4096 to hit MT128x64x16/MT128x128x16
            // - M=260 (hc_*_down_inject) -> MT16x16x24 (277ms) -> split into 256 + 4 to hit fast MT64x64/MT128x64!
            const size_t dst_elem_sz = (cu_data_type == CUDA_R_32F) ? sizeof(float) : sizeof(cuda_t);
            const int64_t m_aligned = (ne01 / 64) * 64;
            const int64_t m_chunk = 4096;
            for (int64_t m0 = 0; m0 < m_aligned; m0 += m_chunk) {
                const int64_t m_cur = std::min(m_chunk, m_aligned - m0);
                const void * a_ptr = (const char *) src0_ptr + (size_t) m0 * s01 * sizeof(cuda_t);
                void       * c_ptr = (      char *) dst_ptr  + (size_t) m0 * dst_elem_sz;
                CUBLAS_CHECK(
                    cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                            m_cur, ne11, ne10,
                            alpha, a_ptr,    cu_data_type_a, s01,
                                   src1_ptr, cu_data_type_b, s11,
                            beta,  c_ptr,    cu_data_type,   ldc,
                            cu_compute_type,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            if (m_aligned < ne01) {
                const int64_t m_rem = ne01 - m_aligned;
                const void * a_ptr = (const char *) src0_ptr + (size_t) m_aligned * s01 * sizeof(cuda_t);
                void       * c_ptr = (      char *) dst_ptr  + (size_t) m_aligned * dst_elem_sz;
                CUBLAS_CHECK(
                    cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                            m_rem, ne11, ne10,
                            alpha, a_ptr,    cu_data_type_a, s01,
                                   src1_ptr, cu_data_type_b, s11,
                            beta,  c_ptr,    cu_data_type,   ldc,
                            cu_compute_type,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        } else if constexpr (compute_type == GGML_TYPE_F16) {
            // Only intercept K >= 4096 (e.g. M=260, K=8192 hc_*_down_inject where Tensile falls back to MT16x16x24);
            // K=2048 already hits fast rocBLAS MT64x64x16 (199 us).
            const bool use_vega_splitk =
                ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VEGA &&
                ne11 >= 32 && ne01 <= 512 && ne10 >= 4096 && (ne10 % 32 == 0) &&
                s01 == ne10 && s11 == ne10 && ldc == ne01 &&
                (((uintptr_t) src0_ptr | (uintptr_t) src1_ptr) & 15) == 0;
            if (use_vega_splitk) {
                const int64_t MN = ne01 * ne11;
                const int64_t red_blocks = ((MN + 3) / 4 + 255) / 256;
                if (ne10 >= 4096) {
                    constexpr int SK = 16;
                    ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
                    const dim3 grid((ne01 + 63) / 64, (ne11 + 63) / 64, SK);
                    gemm_f16_tn_64x64x32_splitk<SK><<<grid, 256, 0, main_stream>>>(
                        (const half *) src0_ptr, (const half *) src1_ptr, c_part.get(),
                        (int) ne01, (int) ne11, (int) ne10);
                    if (cu_data_type == CUDA_R_32F) {
                        reduce_splitk_out<SK, float><<<red_blocks, 256, 0, main_stream>>>(c_part.get(), (float *) dst_ptr, MN);
                    } else {
                        reduce_splitk_out<SK, half><<<red_blocks, 256, 0, main_stream>>>(c_part.get(), (half *) dst_ptr, MN);
                    }
                } else {
                    constexpr int SK = 8;
                    ggml_cuda_pool_alloc<float> c_part(ctx.pool(), (size_t) SK * (size_t) MN);
                    const dim3 grid((ne01 + 63) / 64, (ne11 + 63) / 64, SK);
                    gemm_f16_tn_64x64x32_splitk<SK><<<grid, 256, 0, main_stream>>>(
                        (const half *) src0_ptr, (const half *) src1_ptr, c_part.get(),
                        (int) ne01, (int) ne11, (int) ne10);
                    if (cu_data_type == CUDA_R_32F) {
                        reduce_splitk_out<SK, float><<<red_blocks, 256, 0, main_stream>>>(c_part.get(), (float *) dst_ptr, MN);
                    } else {
                        reduce_splitk_out<SK, half><<<red_blocks, 256, 0, main_stream>>>(c_part.get(), (half *) dst_ptr, MN);
                    }
                }
            } else {
                CUBLAS_CHECK(
                    cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                            ne01, ne11, ne10,
                            alpha, src0_ptr, cu_data_type_a, s01,
                                   src1_ptr, cu_data_type_b, s11,
                            beta,   dst_ptr, cu_data_type,   ldc,
                            cu_compute_type,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        } else
#endif
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        const size_t nb02_eff = s02 * sizeof(cuda_t);
        const size_t nb03_eff = s03 * sizeof(cuda_t);
        const size_t nb12_eff = s12 * sizeof(cuda_t);
        const size_t nb13_eff = s13 * sizeof(cuda_t);

        // cublasGemmBatchedEx receives device pointer arrays and cannot inspect per-batch alignment on the host;
        // on architectures with 16-byte-aligned kernels (e.g. Blackwell TMA), unaligned batch pointers silently corrupt results.
        const bool batched_ptrs_aligned =
            ((uintptr_t) src0_ptr % 16 == 0) && (ne02 == 1 || nb02_eff % 16 == 0) && (ne03 == 1 || nb03_eff % 16 == 0) &&
            ((uintptr_t) src1_ptr % 16 == 0) && (ne12 == 1 || nb12_eff % 16 == 0) && (ne13 == 1 || nb13_eff % 16 == 0) &&
            ((uintptr_t)  dst_ptr % 16 == 0) && (ne12 == 1 || nbd2     % 16 == 0) && (ne13 == 1 || nbd3     % 16 == 0);

        if (batched_ptrs_aligned) {
            // use cublasGemmBatchedEx
            const int64_t ne23 = ne12*ne13;

            ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
            ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

            const int threads_x = 16;
            const int threads_y = 16;
            const dim3 block_dims(threads_x, threads_y);

            const dim3 grid_dims(
                (ne13 + threads_x - 1) / threads_x,
                (ne12 + threads_y - 1) / threads_y
            );
            k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                    src0_ptr, src1_ptr, dst_ptr,
                    ptrs_src.get(), ptrs_dst.get(),
                    ne12, ne13,
                    ne23,
                    nb02_eff, nb03_eff,
                    nb12_eff, nb13_eff,
                    nbd2, nbd3,
                    r2, r3);

            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(
            cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                           (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                    beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                    ne23,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                const int64_t i03 = i13 / r3;
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const int64_t i02 = i12 / r2;
                    const char * a_i = (const char *) src0_ptr + i02*nb02_eff + i03*nb03_eff;
                    const char * b_i = (const char *) src1_ptr + i12*nb12_eff + i13*nb13_eff;
                          char * c_i = (      char *)  dst_ptr + i12*nbd2     + i13*nbd3;
                    if (compute_type == GGML_TYPE_F32) {
                        CUBLAS_CHECK(
                            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    (const float *) alpha, (const float *) a_i, s01,
                                                           (const float *) b_i, s11,
                                    (const float *) beta,  (float       *) c_i, ldc));
                    } else {
                        CUBLAS_CHECK(
                            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    alpha, a_i, cu_data_type_a, s01,
                                           b_i, cu_data_type_b, s11,
                                    beta,  c_i, cu_data_type,   ldc,
                                    cu_compute_type,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                }
            }
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (scale_alpha) {
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_HOST));
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    return scale_alpha;
}

// For a matmul route that writes another type than dst: run the route on a temporary tensor of that type, then convert the result into dst.
template <typename mul_mat_t>
static void ggml_cuda_mul_mat_via_type(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_type type, const mul_mat_t & mul_mat) {
    GGML_ASSERT(type != dst->type && ggml_is_contiguous(dst));

    ggml_cuda_pool_alloc<char> dst_alloc(ctx.pool(), ggml_row_size(type, ggml_nelements(dst)));
    ggml_tensor dst_tmp = *dst;
    dst_tmp.type  = type;
    dst_tmp.data  = dst_alloc.get();
    dst_tmp.nb[0] = ggml_type_size(type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        dst_tmp.nb[i] = dst_tmp.nb[i - 1]*dst_tmp.ne[i - 1];
    }

    mul_mat(&dst_tmp);
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_get_to_fp32_cuda(type)(dst_tmp.data, (float *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        case GGML_TYPE_BF16:
            ggml_get_to_bf16_cuda(type)(dst_tmp.data, (nv_bfloat16 *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// returns true if the GEMM applied the weight scale of dst
static bool ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;
    // the temporary tensor takes this function again so that the F32 GEMM below is chunked for it as well
    const ggml_type type_cublas = ggml_cuda_cublas_preferred_type(compute_type, dst->type, cc);
    if (type_cublas != dst->type) {
        bool scale_applied = false;
        ggml_cuda_mul_mat_via_type(ctx, dst, type_cublas, [&](ggml_tensor * dst_cublas) {
            scale_applied = ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst_cublas);
        });
        return scale_applied;
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            bool scale_applied = false;
            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                const bool scale_applied_chunk = ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
                GGML_ASSERT(i01 == 0 || scale_applied_chunk == scale_applied);
                scale_applied = scale_applied_chunk;
            }
            return scale_applied;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
        case GGML_TYPE_BF16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
        default:
            GGML_ABORT("fatal error");
    }
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue, cuBLASLt fp8 fold or cuBLAS alpha),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    }

    // tiny inner dimension (e.g. NemoChonk's 3-stream hyper-connection mixing): BLAS GEMV/GEMM handle K <= 8 badly
    if (ggml_cuda_should_use_mm_small_k(src0, src1, dst)) {
        ggml_cuda_mul_mat_small_k(ctx, src0, src1, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, ne12*ne13)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, dst->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        if (dst->type != GGML_TYPE_F32) {
            // MMF writes only F32
            ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst_f32);
            });
            return false;
        }
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
#if defined(GGML_USE_HIP)
    if (!scale_fold && src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ne11 > MMVQ_MAX_BATCH_SIZE && ne11 <= 16 && ne00 >= 2048 && ne01 <= 4096 &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            ggml_cuda_mul_mat_vec_q8_0_chunked_saddr(ctx, src0, src1, dst)) {
        return false;
    }
#endif
#if defined(GGML_USE_HIP)
    if (!scale_fold && src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_prec_get_acc(dst) != GGML_PREC_F32 && ne11 > 16 &&
            ggml_cuda_mul_mat_q8_0_f32_vega(ctx, src0, src1, dst)) {
        return false;
    }
#endif
#if defined(GGML_USE_HIP)
    if (!scale_fold && src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_prec_get_acc(dst) != GGML_PREC_F32 && ne11 > 8 &&
            ggml_cuda_mul_mat_bf16_f32_vega(ctx, src0, src1, dst)) {
        return false;
    }
    if (!scale_fold && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ne11 > 8 &&
            ggml_cuda_mul_mat_f32_f32_vega(ctx, src0, src1, dst)) {
        return false;
    }
    if (!scale_fold && src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_prec_get_acc(dst) != GGML_PREC_F32 && ne11 > 8 &&
            ggml_cuda_mul_mat_f16_f32_vega_lora_a(ctx, src0, src1, dst)) {
        return false;
    }
#endif
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16)) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            if (dst->type != GGML_TYPE_F32) {
                // MMF writes only F32
                ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                    ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst_f32);
                });
                return false;
            }
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= -1 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    // the skipped slots have no sorted row, they take the zero row after the sorted rows
    const int64_t ne_sorted = ids_to_sorted_host.size();
    GGML_ASSERT(ne_sorted <= ne_get_rows);
    ids_to_sorted_host.resize(ne_get_rows);
    for (int32_t & id : ids_from_sorted_host) {
        if (id < 0) {
            id = ne_sorted;
        }
    }
    if (ne_sorted < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
template <ggml_type type_dst>
static __global__ void mul_mat_scale_dense(ggml_cuda_float_type_t<type_dst> * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + si));
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
template <ggml_type type_dst>
static __global__ void mul_mat_scale_id(ggml_cuda_float_type_t<type_dst> * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride));
}

template <ggml_type type_dst>
static void ggml_cuda_op_mul_mat_scale_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    dst_t       * dst_d   = (dst_t       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_F32>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_BF16>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool scale_folded = dst->op == GGML_OP_MUL_MAT_ID ?
        ggml_cuda_mul_mat_id(ctx, dst) : ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
    if (ggml_get_src_scale(dst, 0) != nullptr && !scale_folded) {
        ggml_cuda_op_mul_mat_scale(ctx, dst);
    }
}
