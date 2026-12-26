#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "mmvq.cuh"
#include "q6k-soa-hip.cuh"

#if defined(GGML_USE_HIP)
extern bool ggml_hip_launch_q6_K_moe_gate_up_dedup(
        const void * vx_up, const void * vx_gate, const void * vy, const int32_t * ids, float * dst,
        uint32_t ncols_x, uint32_t nrows_x, uint3 nchannels_y, uint32_t nchannels_dst, uint32_t ncols_dst,
        uint32_t stride_row_x, uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_col_y,
        uint32_t stride_channel_dst, uint32_t stride_col_dst, uint32_t ids_stride, cudaStream_t stream);
extern bool ggml_hip_launch_q6_K_moe_down_fused_k512_dedup(
        const void * vx, const void * vy, const int32_t * ids,
        const float * expert_scale, const float * weights, float * dst,
        uint32_t nrows_x, uint32_t n_expert_used, uint32_t n_tokens, uint32_t nchannels_y,
        uint32_t stride_row_x, uint32_t stride_channel_x, uint32_t stride_channel_y,
        uint32_t stride_col_y, uint32_t ids_stride, cudaStream_t stream);
extern bool ggml_hip_launch_q6_K_moe_unfused_soa(
        const void * vx, const void * vy, const int32_t * ids, float * dst,
        uint32_t ncols_x, uint32_t nrows_x, uint3 nchannels_y, uint32_t nchannels_dst, uint32_t ncols_dst,
        uint32_t stride_row_x, uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_col_y,
        uint32_t stride_channel_dst, uint32_t stride_col_dst, uint32_t ids_stride, cudaStream_t stream);
#endif
#include "convert.cuh"
#include "quantize.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_TQ1_0:   return vec_dot_tq1_0_q8_1;
        case GGML_TYPE_TQ2_0:   return vec_dot_tq2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ1_0:   return VDR_TQ1_0_Q8_1_MMVQ;
        case GGML_TYPE_TQ2_0:   return VDR_TQ2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA3_5, // RDNA3.5 and RDNA4_M: default parameters
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA3_5;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA3_5;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 8;
        case GGML_TYPE_Q8_0:    return 8;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        switch (type) { // tuned on Radeon RX 6600M (gfx1032)
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_Q8_0:
                return ne11 <= 5;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_TQ1_0:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        switch (ncols_dst) { // tuned on Radeon RX 6600M (gfx1032)
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                if (table_id == MMVQ_PARAMETERS_TURING && (type == GGML_TYPE_TQ1_0 || type == GGML_TYPE_TQ2_0)) {
                    return 4;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// The weights and outputs of MUL_MATs on one src1; matrix m owns the row blocks [m > 0 ? block_end[m - 1] : 0, block_end[m]).
struct mmvq_group_args {
    const void * x[MMVQ_MAX_GROUP_SIZE];
    float      * dst[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_row_x[MMVQ_MAX_GROUP_SIZE];
    uint32_t     stride_col_dst[MMVQ_MAX_GROUP_SIZE]; // The row count dst->ne[0], also the column stride as dst is contiguous.
    uint32_t     block_end[MMVQ_MAX_GROUP_SIZE];
    int          n;
};

// The group args from the parameter pack of a group mul_mat_vec_q.
static __device__ __forceinline__ const mmvq_group_args & mmvq_group(const mmvq_group_args & group) {
    return group;
}

// The type of dst is a runtime value: as a template parameter it would double the number of compiled kernels.
// For a group launch, group holds the mmvq_group_args (one weight type, 2D src1, F32 dst, no fusion, ids, channels or samples), otherwise it is empty.
template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, typename... group_t>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, void * dst_ptr,
        const ggml_type type_dst, const uint32_t ncols_x, uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride, group_t... group) {
    constexpr bool is_group = sizeof...(group_t) > 0;
    static_assert(sizeof...(group_t) <= 1 && !(is_group && has_fusion), "MMVQ groups take one mmvq_group_args and no fusion");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)
    // groups only run with Volta+ device code other than cc 12.1 (ggml_cuda_mul_mat_vec_q_group_supported), so the other archs get a stub
    if constexpr (is_group) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ == GGML_CUDA_CC_GB10)

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    void          * GGML_CUDA_RESTRICT dst = dst_ptr; // of type type_dst

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    // in a group, find this block's matrix m, its first block and its row stride
    uint32_t block0 = 0;
    [[maybe_unused]] uint32_t group_stride_row_x = 0;
    if constexpr (is_group) {
        const mmvq_group_args & args = mmvq_group(group...);
        int m = 0;
        while (m < args.n - 1 && blockIdx.x >= args.block_end[m]) {
            ++m;
        }
        block0             = m > 0 ? args.block_end[m - 1] : 0;
        vx                 = args.x[m];
        dst                = args.dst[m];
        stride_col_dst     = args.stride_col_dst[m];
        nrows_dst          = args.stride_col_dst[m];
        group_stride_row_x = args.stride_row_x[m];
        ids                = nullptr; // groups have no ids, so the ids branch below compiles out
    }

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*(blockIdx.x - block0);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    // rows past the end of a group matrix read its last row, their results are not written
    int row_offset[rows_per_cuda_block];
    if constexpr (is_group) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
            row_offset[i] = min(row0 + i, int(stride_col_dst) - 1) * int(group_stride_row_x);
        }
    }

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (ncols_dst == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
                const int64_t i_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x;
                switch (type_dst) {
                    case GGML_TYPE_F32:
                        ((float *) dst)[i_dst] = 0.0f;
                        break;
                    case GGML_TYPE_BF16:
                        ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(0.0f);
                        break;
                    default:
                        __trap(); // the host code allows F32 and BF16 results only
                }
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }
    // zero in a group, so the compiler drops the src1 channel term and the sample terms
    if constexpr (is_group) {
        channel_y  = 0;
        sample_dst = 0;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                // an F32 bias, or a BF16 one of a BF16 result
                if (fusion.x_bias_type == GGML_TYPE_BF16) {
                    const nv_bfloat16 * x_bias_bf16 = (const nv_bfloat16 *) fusion.x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = ggml_cuda_cast<float>(x_bias_bf16[j * stride_col_dst + threadIdx.x]);
                    }
                } else {
                    x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                    }
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], (is_group ? row_offset[i] : kbx_offset + i*stride_row_x) + kbx, kqs);
                if constexpr (has_fusion && !small_k) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    // With several rows per block (small_k), it is faster to read the gate weights in a separate loop
    if constexpr (has_fusion && small_k) {
        if (use_gate) {
            for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk/QK8_1);
                const int kqs = vdr * (tid % (qi/vdr));
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if constexpr (nwarps > 1) {
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
    }

    const int64_t offset_dst = sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result, dst_row0 is of the type of dst
    const auto write_back = [&](auto * dst_row0) {
        typedef std::remove_pointer_t<decltype(dst_row0)> dst_t;
#if defined(__gfx900__)
        if constexpr (ncols_dst * rows_per_cuda_block >= 2) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
                    for (int l = 0; l < nwarps-1; ++l) {
                        tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                            }
                        }
                    }
                }
            }
            warp_reduce_sum_interleaved<warp_size, ncols_dst * rows_per_cuda_block>(&tmp[0][0]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    warp_reduce_sum_interleaved<warp_size, ncols_dst * rows_per_cuda_block>(&tmp_gate[0][0]);
                }
            }
        }
#endif
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#if defined(__gfx900__)
                if constexpr (ncols_dst * rows_per_cuda_block < 2)
#endif
                {
#pragma unroll
                    for (int l = 0; l < nwarps-1; ++l) {
                        tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                            }
                        }
                    }

                    tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                        }
                    }
                }

                if (threadIdx.x == uint32_t(i) && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                    float result = tmp[j][i];
                    if constexpr (has_fusion) {
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            result *= x_scales;
                        }
                        result += x_biases[j];
                        if (use_gate) {
                            float gate_value = tmp_gate[j][i];
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                gate_value *= gate_scales;
                            }
                            gate_value += gate_biases[j];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                case GGML_GLU_OP_SWIGLU_CLAMP:
                                    result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_row0[j*stride_col_dst + i] = ggml_cuda_cast<dst_t>(result);
                }
            }
        }
    };
    switch (type_dst) {
        case GGML_TYPE_F32:
            write_back((float *) dst + offset_dst);
            break;
        case GGML_TYPE_BF16:
            write_back((nv_bfloat16 *) dst + offset_dst);
            break;
        default:
            __trap(); // the host code allows F32 and BF16 results only
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// This kernel has few compiled configurations, so the type of dst is a template parameter.
template <ggml_type type, int c_rows_per_block, bool has_fusion, ggml_type type_dst>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        ggml_cuda_float_type_t<type_dst> * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    dst_t         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = (dst_t *) fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id < 0) {
        // a negative id skips the expert, its rows of the result are zero
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(0.0f);
        }
        return;
    }
    const uint32_t channel_x = id;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = ggml_cuda_cast<dst_t>(result);
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

static bool mmvq_has_fusion(const ggml_cuda_mm_fusion_args_device & fusion) {
    return fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
           fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
}




#if defined(GGML_USE_HIP)
template <int nwarps_y>
__launch_bounds__(64 * nwarps_y, 2)
static __global__ void mul_mat_vec_q6_K_moe_gate_up_wave64(
        const void * __restrict__ vx_up,
        const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint3 nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_dst,
        const uint32_t stride_col_dst,
        const uint32_t ids_stride) {
    const uint32_t token       = blockIdx.z;
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t row         = blockIdx.x * nwarps_y + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }

    const int32_t expert_id = ids[(size_t) token * ids_stride + channel_dst];
    if (expert_id < 0) {
        if (threadIdx.x == 0) {
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    const int lane = threadIdx.x;
    const int kbx_start = lane >> 4;
    const int kqs = 2 * (lane & 15);
    const int blocks_per_row_x = ncols_x / QK_K;

    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * ye = vy + (size_t) token * stride_col_y + (size_t) channel_y * stride_channel_y;
    const int kbx_base = (int)((size_t) expert_id * stride_channel_x + (size_t) row * stride_row_x);

    float sum_up = 0.0f;
    float sum_gate = 0.0f;
    for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
        const block_q8_1 * yk = ye + kbx * (QK_K / QK8_1);
        sum_up   += vec_dot_q6_K_q8_1(vx_up,   yk, kbx_base + kbx, kqs);
        sum_gate += vec_dot_q6_K_q8_1(vx_gate, yk, kbx_base + kbx, kqs);
    }

    sum_up   = warp_reduce_sum<64, true>(sum_up);
    sum_gate = warp_reduce_sum<64, true>(sum_gate);

    if (lane == 0) {
        const float g_act = sum_gate / (1.0f + __expf(-sum_gate));
        dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g_act * sum_up;
    }
}

// Fast 4-warp-per-row Q8_0 kernel for wide-K low-N matrices like hc_*_down_inject [8192, 260]:
// 260 blocks x 4 warps = 1,040 waves (4x more CU saturation than nwarps=2) + hoisted vx across ncols_dst!
// VOP3P Rapid Packed Math int16 (v_pk_mul_lo_u16 + v_pk_mad_i16) + int4 (16B/load) Q8_0 MMVQ for Vega 10 (gfx900)
// Amortizes i8->i16x2 unpack across rpb x ncols_dst outer product on N=2..4 (K>=2048, M>=2048).
// Overflow-proof: quantize_q8_1 outputs y in [-127, +127], so |x0*y0 + x1*y1| <= 128*127*2 = 32512 <= 32767.
static __device__ __forceinline__ void q8_unpack_i8x4_to_i16x2(const uint32_t w, uint32_t & ev, uint32_t & od) {
#if defined(__gfx900__)
    asm("v_pk_ashrrev_i16 %0, 8, %1 op_sel_hi:[0,1]" : "=v"(od) : "v"(w));
    uint32_t tmp;
    asm("v_pk_lshlrev_b16 %0, 8, %1 op_sel_hi:[0,1]" : "=v"(tmp) : "v"(w));
    asm("v_pk_ashrrev_i16 %0, 8, %1 op_sel_hi:[0,1]" : "=v"(ev) : "v"(tmp));
#else
    const int8_t b0 = (int8_t) (w & 0xffu);
    const int8_t b1 = (int8_t) ((w >> 8) & 0xffu);
    const int8_t b2 = (int8_t) ((w >> 16) & 0xffu);
    const int8_t b3 = (int8_t) ((w >> 24) & 0xffu);
    ev = ((uint32_t) (uint16_t) (int16_t) b0) | (((uint32_t) (uint16_t) (int16_t) b2) << 16);
    od = ((uint32_t) (uint16_t) (int16_t) b1) | (((uint32_t) (uint16_t) (int16_t) b3) << 16);
#endif
}

static __device__ __forceinline__ int q8_dot_vpk_acc(
        const uint32_t ae, const uint32_t ao, const uint32_t be, const uint32_t bo, const int acc) {
#if defined(__gfx900__)
    uint32_t prod;
    asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(prod) : "v"(ae), "v"(be));
    asm("v_pk_mad_i16 %0, %1, %2, %3" : "=v"(prod) : "v"(ao), "v"(bo), "v"(prod));
    int sum;
    asm("v_add_u32_sdwa %0, sext(%1), sext(%1) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_1"
        : "=v"(sum) : "v"(prod));
    return acc + sum;
#else
    const int16_t ae0 = (int16_t) (ae & 0xffffu), ae1 = (int16_t) (ae >> 16);
    const int16_t ao0 = (int16_t) (ao & 0xffffu), ao1 = (int16_t) (ao >> 16);
    const int16_t be0 = (int16_t) (be & 0xffffu), be1 = (int16_t) (be >> 16);
    const int16_t bo0 = (int16_t) (bo & 0xffffu), bo1 = (int16_t) (bo >> 16);
    return acc + (int) ae0 * (int) be0 + (int) ao0 * (int) bo0 + (int) ae1 * (int) be1 + (int) ao1 * (int) bo1;
#endif
}


template <int ncols_dst, int nwarps>
__launch_bounds__(64 * nwarps, 2)
static __global__ void mul_mat_vec_q8_0_wide_k_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst,
        const float    scale = 1.0f,
        const uint32_t total_cols = ncols_dst) {
    const uint32_t row = blockIdx.x;
    if (row >= nrows_x) {
        return;
    }
    const uint32_t col0 = blockIdx.y * (uint32_t) ncols_dst;
    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = wid * 64 + lane;
    // 4 lanes per Q8_0 block (VDR=2, QI=8 -> 8/2=4), 256 threads = 64 blocks per iter
    const int kbx_start = tid >> 2;
    const int kqs       = 2 * (tid & 3);
    const int blocks_per_row = ncols_x / QK8_0;
    constexpr int blocks_per_iter = (64 * nwarps) / 4; // 64 for nwarps=4

    const block_q8_0 * bx_row = reinterpret_cast<const block_q8_0 *>(vx) + (size_t) row * stride_row_x;
    float acc[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        acc[j] = 0.0f;
    }

#if defined(__gfx900__)
    if constexpr (ncols_dst >= 3) {
        const char * base_x = reinterpret_cast<const char *>(bx_row);
        const char * base_y[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const uint32_t cj = (col0 + (uint32_t) j < total_cols) ? (col0 + (uint32_t) j) : (total_cols - 1u);
            base_y[j] = reinterpret_cast<const char *>(vy + (size_t) cj * stride_col_y);
        }
        uint32_t off_xd = (uint32_t) kbx_start * (uint32_t) sizeof(block_q8_0);
        uint32_t off_xq = off_xd + 2u + (uint32_t) (kqs * 4);
        uint32_t off_yd = (uint32_t) kbx_start * (uint32_t) sizeof(block_q8_1);
        uint32_t off_yq = off_yd + 4u + (uint32_t) (kqs * 4);
        constexpr uint32_t STEP_X = (uint32_t) blocks_per_iter * (uint32_t) sizeof(block_q8_0);
        constexpr uint32_t STEP_Y = (uint32_t) blocks_per_iter * (uint32_t) sizeof(block_q8_1);

        for (int kbx = kbx_start; kbx < blocks_per_row; kbx += blocks_per_iter) {
            const int2 xq     = *reinterpret_cast<const int2 *>(base_x + off_xq);
            const uint16_t xd = *reinterpret_cast<const uint16_t *>(base_x + off_xd);
            const float d0    = __half2float(*reinterpret_cast<const __half *>(&xd));
            uint32_t xe0, xo0, xe1, xo1;
            q8_unpack_i8x4_to_i16x2((uint32_t) xq.x, xe0, xo0);
            q8_unpack_i8x4_to_i16x2((uint32_t) xq.y, xe1, xo1);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int2 yq     = *reinterpret_cast<const int2 *>(base_y[j] + off_yq);
                const uint16_t yd = *reinterpret_cast<const uint16_t *>(base_y[j] + off_yd);
                uint32_t ye0, yo0, ye1, yo1;
                q8_unpack_i8x4_to_i16x2((uint32_t) yq.x, ye0, yo0);
                q8_unpack_i8x4_to_i16x2((uint32_t) yq.y, ye1, yo1);
                int sumi = q8_dot_vpk_acc(xe0, xo0, ye0, yo0, 0);
                sumi     = q8_dot_vpk_acc(xe1, xo1, ye1, yo1, sumi);
                const float d8 = __half2float(*reinterpret_cast<const __half *>(&yd));
                acc[j] = fmaf(d0 * d8, (float) sumi, acc[j]);
            }
            off_xd += STEP_X; off_xq += STEP_X;
            off_yd += STEP_Y; off_yq += STEP_Y;
        }
    } else
#endif
    {
        for (int kbx = kbx_start; kbx < blocks_per_row; kbx += blocks_per_iter) {
            const block_q8_0 * bx = bx_row + kbx;
#if defined(__gfx900__) || defined(__gfx906__)
            const int v0 = get_int_b4(bx->qs, kqs + 0);
            const int v1 = get_int_b4(bx->qs, kqs + 1);
#else
            const int v0 = get_int_b2(bx->qs, kqs + 0);
            const int v1 = get_int_b2(bx->qs, kqs + 1);
#endif
            const float d0 = __half2float(bx->d);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const uint32_t cj = (col0 + (uint32_t) j < total_cols) ? (col0 + (uint32_t) j) : (total_cols - 1u);
                const block_q8_1 * by = &vy[(size_t) cj * stride_col_y + kbx];
                const int u0 = get_int_b4(by->qs, kqs + 0);
                const int u1 = get_int_b4(by->qs, kqs + 1);
                int sumi = ggml_cuda_dp4a(v0, u0, 0);
                sumi     = ggml_cuda_dp4a(v1, u1, sumi);
                acc[j]  += (float) sumi * (d0 * __low2float(by->ds));
            }
        }
    }

    __shared__ float smem[nwarps][ncols_dst];
    if constexpr (ncols_dst >= 2) {
        warp_reduce_sum_interleaved<64, ncols_dst>(acc);
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                smem[wid][j] = acc[j];
            }
        }
    } else {
        float wsum = warp_reduce_sum<64, true>(acc[0]);
        if (lane == 0) {
            smem[wid][0] = wsum;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < ncols_dst) {
        const uint32_t col = col0 + (uint32_t) lane;
        if (col < total_cols) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
                tot += smem[w][lane];
            }
            dst[(size_t) col * stride_col_dst + row] = tot * scale;
        }
    }
}

// Dedicated Vega 10 (gfx900) SADDR dense Q8_0 MMVQ kernel:
// - Uniform SGPR base pointers + 32-bit uint32_t byte-offset strides (eliminates all 6x v_mad_i64_i32/v_mad_u64_u32)
// - Drops VGPRs from 40 -> 21-28 (8-10 waves/SIMD, 0 spills)
// - Optional fused SwiGLU gate+up (shared expert [512, 2048]) with hardware rcpf/__expf
// - Lockstep warp_reduce_sum_interleaved (0 s_nop, v_readlane_b32(63))
template <int ncols_dst, int rpb, bool has_gate_swiglu>
__launch_bounds__(128, 2)
static __global__ void mul_mat_vec_q8_0_gcn_saddr_wave64(
        const void * __restrict__ vx_ptr,
        const void * __restrict__ vgate_ptr,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst) {
    const uint32_t row0 = (uint32_t) rpb * blockIdx.x;
    if (row0 >= nrows_x) {
        return;
    }

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = (wid << 6) + lane;
    const uint32_t blk0 = (uint32_t) tid >> 2;
    const uint32_t qoff = (uint32_t) (tid & 3) << 3;
    const uint32_t blocks_per_row = ncols_x >> 5;
    const size_t row_bytes = (size_t) stride_row_x * sizeof(block_q8_0);

    const char * vx = reinterpret_cast<const char *>(vx_ptr);
    const char * vg = reinterpret_cast<const char *>(vgate_ptr);

    const char * base_x[rpb];
    [[maybe_unused]] const char * base_g[rpb];
#pragma unroll
    for (int i = 0; i < rpb; ++i) {
        const uint32_t ri = (row0 + (uint32_t) i < nrows_x) ? (row0 + (uint32_t) i) : (nrows_x - 1u);
        base_x[i] = vx + (size_t) ri * row_bytes;
        if constexpr (has_gate_swiglu) {
            base_g[i] = vg + (size_t) ri * row_bytes;
        }
    }

    const char * base_y[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        base_y[j] = reinterpret_cast<const char *>(vy + (size_t) j * stride_col_y);
    }

    float tmp[ncols_dst][rpb];
    [[maybe_unused]] float tmp_g[ncols_dst][rpb];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] = 0.0f;
            if constexpr (has_gate_swiglu) {
                tmp_g[j][i] = 0.0f;
            }
        }
    }

    uint32_t off_xd = blk0 * (uint32_t) sizeof(block_q8_0);
    uint32_t off_xq = off_xd + 2u + qoff;
    uint32_t off_yd = blk0 * (uint32_t) sizeof(block_q8_1);
    uint32_t off_yq = off_yd + 4u + qoff;

    for (uint32_t kbx = blk0; kbx < blocks_per_row; kbx += 32u) {
        int2 vx_q[rpb];
        uint16_t vx_d[rpb];
        [[maybe_unused]] int2 vg_q[rpb];
        [[maybe_unused]] uint16_t vg_d[rpb];
        int2 vy_q[ncols_dst];
        uint16_t vy_d[ncols_dst];

#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            vx_q[i] = *reinterpret_cast<const int2 *>(base_x[i] + off_xq);
            vx_d[i] = *reinterpret_cast<const uint16_t *>(base_x[i] + off_xd);
            if constexpr (has_gate_swiglu) {
                vg_q[i] = *reinterpret_cast<const int2 *>(base_g[i] + off_xq);
                vg_d[i] = *reinterpret_cast<const uint16_t *>(base_g[i] + off_xd);
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            vy_q[j] = *reinterpret_cast<const int2 *>(base_y[j] + off_yq);
            vy_d[j] = *reinterpret_cast<const uint16_t *>(base_y[j] + off_yd);
        }

        off_xd += 32u * (uint32_t) sizeof(block_q8_0);
        off_xq += 32u * (uint32_t) sizeof(block_q8_0);
        off_yd += 32u * (uint32_t) sizeof(block_q8_1);
        off_yq += 32u * (uint32_t) sizeof(block_q8_1);

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float d8 = __half2float(*reinterpret_cast<const __half *>(&vy_d[j]));
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                int s = ggml_cuda_dp4a(vx_q[i].x, vy_q[j].x, 0);
                s     = ggml_cuda_dp4a(vx_q[i].y, vy_q[j].y, s);
                const float d0 = __half2float(*reinterpret_cast<const __half *>(&vx_d[i]));
                tmp[j][i] = fmaf(d0 * d8, (float) s, tmp[j][i]);
                if constexpr (has_gate_swiglu) {
                    int sg = ggml_cuda_dp4a(vg_q[i].x, vy_q[j].x, 0);
                    sg     = ggml_cuda_dp4a(vg_q[i].y, vy_q[j].y, sg);
                    const float dg = __half2float(*reinterpret_cast<const __half *>(&vg_d[i]));
                    tmp_g[j][i] = fmaf(dg * d8, (float) sg, tmp_g[j][i]);
                }
            }
        }
    }

    __shared__ float smem[ncols_dst][rpb][64];
    [[maybe_unused]] __shared__ float smem_g[has_gate_swiglu ? ncols_dst : 1][has_gate_swiglu ? rpb : 1][has_gate_swiglu ? 64 : 1];

    if (wid == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                smem[j][i][lane] = tmp[j][i];
                if constexpr (has_gate_swiglu) {
                    smem_g[j][i][lane] = tmp_g[j][i];
                }
            }
        }
        __syncthreads();
        return;
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] += smem[j][i][lane];
            if constexpr (has_gate_swiglu) {
                tmp_g[j][i] += smem_g[j][i][lane];
            }
        }
    }

    if constexpr (ncols_dst * rpb >= 2) {
        if constexpr (ncols_dst * rpb >= 2) {
        warp_reduce_sum_interleaved<64, ncols_dst * rpb>(&tmp[0][0]);
    } else {
        tmp[0][0] = warp_reduce_sum<64, true>(tmp[0][0]);
    }
        if constexpr (has_gate_swiglu) {
            warp_reduce_sum_interleaved<64, ncols_dst * rpb>(&tmp_g[0][0]);
        }
    } else if constexpr (has_gate_swiglu) {
        float pair[2] = { tmp[0][0], tmp_g[0][0] };
        warp_reduce_sum_interleaved<64, 2>(pair);
        tmp[0][0]   = pair[0];
        tmp_g[0][0] = pair[1];
    } else {
        tmp[0][0] = warp_reduce_sum<64, true>(tmp[0][0]);
    }

#pragma unroll
    for (int i = 0; i < rpb; ++i) {
        if (lane == i && (rpb == 1 || row0 + (uint32_t) i < nrows_x)) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float res = tmp[j][i];
                if constexpr (has_gate_swiglu) {
                    const float g = tmp_g[j][i];
#if defined(__gfx900__)
                    res *= g * __builtin_amdgcn_rcpf(1.0f + __expf(-g));
#else
                    res *= ggml_cuda_op_silu_single(g);
#endif
                }
                dst[(size_t) j * stride_col_dst + row0 + (uint32_t) i] = res;
            }
        }
    }
}



template <int ncols_dst, int rpb>
__launch_bounds__(128, 2)
static __global__ void mul_mat_vec_q8_0_gcn_vpk_i4_wave64(
        const void * __restrict__ vx_ptr,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst) {
    const uint32_t row0 = (uint32_t) rpb * blockIdx.x;
    if (row0 >= nrows_x) {
        return;
    }

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = (wid << 6) + lane;
    const uint32_t blk0 = (uint32_t) tid >> 1;
    const uint32_t qoff = (uint32_t) (tid & 1) << 4;
    const uint32_t blocks_per_row = ncols_x >> 5;
    const size_t row_bytes = (size_t) stride_row_x * sizeof(block_q8_0);

    const char * vx = reinterpret_cast<const char *>(vx_ptr);
    const char * base_x[rpb];
#pragma unroll
    for (int i = 0; i < rpb; ++i) {
        const uint32_t ri = (row0 + (uint32_t) i < nrows_x) ? (row0 + (uint32_t) i) : (nrows_x - 1u);
        base_x[i] = vx + (size_t) ri * row_bytes;
    }

    const char * base_y[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        base_y[j] = reinterpret_cast<const char *>(vy + (size_t) j * stride_col_y);
    }

    float tmp[ncols_dst][rpb];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] = 0.0f;
        }
    }

    uint32_t off_xd = blk0 * (uint32_t) sizeof(block_q8_0);
    uint32_t off_xq = off_xd + 2u + qoff;
    uint32_t off_yd = blk0 * (uint32_t) sizeof(block_q8_1);
    uint32_t off_yq = off_yd + 4u + qoff;

    for (uint32_t kbx = blk0; kbx < blocks_per_row; kbx += 64u) {
        int4 vx_q[rpb];
        uint16_t vx_d[rpb];
        int4 vy_q[ncols_dst];
        uint16_t vy_d[ncols_dst];

#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            vx_q[i] = *reinterpret_cast<const int4 *>(base_x[i] + off_xq);
            vx_d[i] = *reinterpret_cast<const uint16_t *>(base_x[i] + off_xd);
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            vy_q[j] = *reinterpret_cast<const int4 *>(base_y[j] + off_yq);
            vy_d[j] = *reinterpret_cast<const uint16_t *>(base_y[j] + off_yd);
        }

        off_xd += 64u * (uint32_t) sizeof(block_q8_0);
        off_xq += 64u * (uint32_t) sizeof(block_q8_0);
        off_yd += 64u * (uint32_t) sizeof(block_q8_1);
        off_yq += 64u * (uint32_t) sizeof(block_q8_1);

        int acc[ncols_dst][rpb];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                acc[j][i] = 0;
            }
        }

        auto do_word = [&](auto get_w) {
            uint32_t xe[rpb], xo[rpb], ye[ncols_dst], yo[ncols_dst];
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                q8_unpack_i8x4_to_i16x2((uint32_t) get_w(vx_q[i]), xe[i], xo[i]);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                q8_unpack_i8x4_to_i16x2((uint32_t) get_w(vy_q[j]), ye[j], yo[j]);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rpb; ++i) {
                    acc[j][i] = q8_dot_vpk_acc(xe[i], xo[i], ye[j], yo[j], acc[j][i]);
                }
            }
        };
        do_word([](const int4 & v) { return v.x; });
        do_word([](const int4 & v) { return v.y; });
        do_word([](const int4 & v) { return v.z; });
        do_word([](const int4 & v) { return v.w; });

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float d8 = __half2float(*reinterpret_cast<const __half *>(&vy_d[j]));
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                const float d0 = __half2float(*reinterpret_cast<const __half *>(&vx_d[i]));
                tmp[j][i] = fmaf(d0 * d8, (float) acc[j][i], tmp[j][i]);
            }
        }
    }

    __shared__ float smem[ncols_dst][rpb][64];
    if (wid == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                smem[j][i][lane] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (wid != 0) {
        return;
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] += smem[j][i][lane];
        }
    }

    warp_reduce_sum_interleaved<64, ncols_dst * rpb>(&tmp[0][0]);

#pragma unroll
    for (int i = 0; i < rpb; ++i) {
        if (lane == i && row0 + (uint32_t) i < nrows_x) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                dst[(size_t) j * stride_col_dst + row0 + (uint32_t) i] = tmp[j][i];
            }
        }
    }
}

// Chunked-4-column VOP3P int4 Q8_0 MMVQ for ncols_dst = 5..16 (e.g., MTP eh_proj N=8/16):
// Eliminates rocBLAS MT16x16x24 + dequantize fallback (261us -> ~55us at -np 2) & speeds up N=8 (55us -> ~28us).
template <int rpb>
__launch_bounds__(128, 4)
static __global__ void mul_mat_vec_q8_0_gcn_vpk_i4_chunk4_wave64(
        const void * __restrict__ vx_ptr,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t ncols_dst,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst) {
    const uint32_t row0 = (uint32_t) rpb * blockIdx.x;
    const uint32_t col0 = blockIdx.y * 4u;
    if (row0 >= nrows_x || col0 >= ncols_dst) {
        return;
    }

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = (wid << 6) + lane;
    const uint32_t blk0 = (uint32_t) tid >> 1;
    const uint32_t qoff = (uint32_t) (tid & 1) << 4;
    const uint32_t blocks_per_row = ncols_x >> 5;
    const size_t row_bytes = (size_t) stride_row_x * sizeof(block_q8_0);

    const char * vx = reinterpret_cast<const char *>(vx_ptr);
    const char * base_x[rpb];
#pragma unroll
    for (int i = 0; i < rpb; ++i) {
        const uint32_t ri = (row0 + (uint32_t) i < nrows_x) ? (row0 + (uint32_t) i) : (nrows_x - 1u);
        base_x[i] = vx + (size_t) ri * row_bytes;
    }

    const char * base_y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t cj = (col0 + (uint32_t) j < ncols_dst) ? (col0 + (uint32_t) j) : (ncols_dst - 1u);
        base_y[j] = reinterpret_cast<const char *>(vy + (size_t) cj * stride_col_y);
    }

    float tmp[4][rpb];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] = 0.0f;
        }
    }

    uint32_t off_xd = blk0 * (uint32_t) sizeof(block_q8_0);
    uint32_t off_xq = off_xd + 2u + qoff;
    uint32_t off_yd = blk0 * (uint32_t) sizeof(block_q8_1);
    uint32_t off_yq = off_yd + 4u + qoff;

    for (uint32_t kbx = blk0; kbx < blocks_per_row; kbx += 64u) {
        int4 vx_q[rpb];
        uint16_t vx_d[rpb];
        int4 vy_q[4];
        uint16_t vy_d[4];
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            vx_q[i] = *reinterpret_cast<const int4 *>(base_x[i] + off_xq);
            vx_d[i] = *reinterpret_cast<const uint16_t *>(base_x[i] + off_xd);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vy_q[j] = *reinterpret_cast<const int4 *>(base_y[j] + off_yq);
            vy_d[j] = *reinterpret_cast<const uint16_t *>(base_y[j] + off_yd);
        }
        off_xd += 64u * (uint32_t) sizeof(block_q8_0);
        off_xq += 64u * (uint32_t) sizeof(block_q8_0);
        off_yd += 64u * (uint32_t) sizeof(block_q8_1);
        off_yq += 64u * (uint32_t) sizeof(block_q8_1);

        int acc[4][rpb];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                acc[j][i] = 0;
            }
        }
        auto do_word = [&](auto get_w) {
            uint32_t xe[rpb], xo[rpb], ye[4], yo[4];
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                q8_unpack_i8x4_to_i16x2((uint32_t) get_w(vx_q[i]), xe[i], xo[i]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                q8_unpack_i8x4_to_i16x2((uint32_t) get_w(vy_q[j]), ye[j], yo[j]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < rpb; ++i) {
                    acc[j][i] = q8_dot_vpk_acc(xe[i], xo[i], ye[j], yo[j], acc[j][i]);
                }
            }
        };
        do_word([](const int4 & v) { return v.x; });
        do_word([](const int4 & v) { return v.y; });
        do_word([](const int4 & v) { return v.z; });
        do_word([](const int4 & v) { return v.w; });

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float d8 = __half2float(*reinterpret_cast<const __half *>(&vy_d[j]));
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                const float d0 = __half2float(*reinterpret_cast<const __half *>(&vx_d[i]));
                tmp[j][i] = fmaf(d0 * d8, (float) acc[j][i], tmp[j][i]);
            }
        }
    }

    __shared__ float smem[4][rpb][64];
    if (wid == 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                smem[j][i][lane] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (wid != 0) {
        return;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] += smem[j][i][lane];
        }
    }
    warp_reduce_sum_interleaved<64, 4 * rpb>(&tmp[0][0]);
#pragma unroll
    for (int i = 0; i < rpb; ++i) {
        if (lane == i && (rpb == 1 || row0 + (uint32_t) i < nrows_x)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (col0 + (uint32_t) j < ncols_dst) {
                    dst[(size_t) (col0 + (uint32_t) j) * stride_col_dst + row0 + (uint32_t) i] = tmp[j][i];
                }
            }
        }
    }
}


// Single-pass VOP3P int4 Q8_0 MMVQ for N=5..8 (reads weight matrix vx ONCE for all N columns,
// streaming vy[j] from L1 cache, 0 spills, supports both K>=2048 (nwarps=2) and K<2048 (nwarps=1, 0 LDS)
// and optional fused SwiGLU gate+up!).
template <int ncols_dst, int nwarps, bool has_gate_swiglu>
__launch_bounds__(64 * nwarps, 4)
static __global__ void mul_mat_vec_q8_0_gcn_vpk_i4_stream_y_wave64(
        const void * __restrict__ vx_ptr,
        const void * __restrict__ vgate_ptr,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst) {
    const uint32_t row = blockIdx.x;
    if (row >= nrows_x) {
        return;
    }

    const int lane = threadIdx.x;
    const int wid  = (nwarps == 1) ? 0 : threadIdx.y;
    const int tid  = (nwarps == 1) ? lane : ((wid << 6) + lane);
    const uint32_t blk0 = (uint32_t) tid >> 1;
    const uint32_t qoff = (uint32_t) (tid & 1) << 4;
    const uint32_t blocks_per_row = ncols_x >> 5;
    constexpr uint32_t BLKS_STEP  = (uint32_t) (32 * nwarps);
    const size_t row_off_bytes = (size_t) row * (size_t) stride_row_x * sizeof(block_q8_0);

    const char * base_x = reinterpret_cast<const char *>(vx_ptr) + row_off_bytes;
    const char * base_y[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        base_y[j] = reinterpret_cast<const char *>(vy + (size_t) j * stride_col_y);
    }

    auto dot_row_vpk = [&](const char * bx, float * out_tmp) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            out_tmp[j] = 0.0f;
        }
        uint32_t off_xd = blk0 * (uint32_t) sizeof(block_q8_0);
        uint32_t off_xq = off_xd + 2u + qoff;
        uint32_t off_yd = blk0 * (uint32_t) sizeof(block_q8_1);
        uint32_t off_yq = off_yd + 4u + qoff;

        for (uint32_t kbx = blk0; kbx < blocks_per_row; kbx += BLKS_STEP) {
            const int4 vx_q     = *reinterpret_cast<const int4 *>(bx + off_xq);
            const uint16_t vx_d = *reinterpret_cast<const uint16_t *>(bx + off_xd);
            const float d0      = __half2float(*reinterpret_cast<const __half *>(&vx_d));
            uint32_t xe0, xo0, xe1, xo1, xe2, xo2, xe3, xo3;
            q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.x, xe0, xo0);
            q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.y, xe1, xo1);
            q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.z, xe2, xo2);
            q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.w, xe3, xo3);

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int4 vy_q     = *reinterpret_cast<const int4 *>(base_y[j] + off_yq);
                const uint16_t vy_d = *reinterpret_cast<const uint16_t *>(base_y[j] + off_yd);
                uint32_t ye, yo;
                int acc = 0;
                q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.x, ye, yo); acc = q8_dot_vpk_acc(xe0, xo0, ye, yo, acc);
                q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.y, ye, yo); acc = q8_dot_vpk_acc(xe1, xo1, ye, yo, acc);
                q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.z, ye, yo); acc = q8_dot_vpk_acc(xe2, xo2, ye, yo, acc);
                q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.w, ye, yo); acc = q8_dot_vpk_acc(xe3, xo3, ye, yo, acc);
                const float d8 = __half2float(*reinterpret_cast<const __half *>(&vy_d));
                out_tmp[j] = fmaf(d0 * d8, (float) acc, out_tmp[j]);
            }

            off_xd += BLKS_STEP * (uint32_t) sizeof(block_q8_0);
            off_xq += BLKS_STEP * (uint32_t) sizeof(block_q8_0);
            off_yd += BLKS_STEP * (uint32_t) sizeof(block_q8_1);
            off_yq += BLKS_STEP * (uint32_t) sizeof(block_q8_1);
        }
    };

    float tmp[ncols_dst];
    [[maybe_unused]] float tmp_g[has_gate_swiglu ? ncols_dst : 1];
    dot_row_vpk(base_x, tmp);
    if constexpr (has_gate_swiglu) {
        const char * base_g = reinterpret_cast<const char *>(vgate_ptr) + row_off_bytes;
        dot_row_vpk(base_g, tmp_g);
    }

    if constexpr (nwarps == 2) {
        __shared__ float smem[ncols_dst][64];
        [[maybe_unused]] __shared__ float smem_g[has_gate_swiglu ? ncols_dst : 1][has_gate_swiglu ? 64 : 1];
        if (wid == 1) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                smem[j][lane] = tmp[j];
                if constexpr (has_gate_swiglu) {
                    smem_g[j][lane] = tmp_g[j];
                }
            }
            __syncthreads();
            return;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            tmp[j] += smem[j][lane];
            if constexpr (has_gate_swiglu) {
                tmp_g[j] += smem_g[j][lane];
            }
        }
    }

    warp_reduce_sum_interleaved<64, ncols_dst>(tmp);
    if constexpr (has_gate_swiglu) {
        warp_reduce_sum_interleaved<64, ncols_dst>(tmp_g);
    }

    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float res = tmp[j];
            if constexpr (has_gate_swiglu) {
                const float g = tmp_g[j];
#if defined(__gfx900__)
                res *= g * __builtin_amdgcn_rcpf(1.0f + __expf(-g));
#else
                res *= ggml_cuda_op_silu_single(g);
#endif
            }
            dst[(size_t) j * stride_col_dst + row] = res;
        }
    }
}


// High-throughput rpb=2 paired-vy single-pass VOP3P int4 Q8_0 MMVQ for N=5..8 (K>=2048, M>=2048):
// 2 rows/block halves workgroup count, halves vy loads, halves __syncthreads(), and loads vy in pairs
// alongside vx[0..1] to saturate Vega 10 HBM2 (~370 GB/s on lm_head & ssm_in) with 0 spills!

// Dedicated zero-dead-lane Vega 10 VOP3P Q8_0 MMVQ for K=512, N=5..8 (e.g. ffn_down_shexp [2048, 512]):
// 32 lanes/row = 16 Q8_0 blocks * 2 lanes/block -> 2 rows/wave64, 4 waves/block = 8 rows/block, 100% active lanes, 0 LDS!
template <int ncols_dst>
__launch_bounds__(256, 2)
static __global__ void mul_mat_vec_q8_0_k512_vpk_wave64(
        const void * __restrict__ vx_ptr,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst) {
    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y;
    const int sub_id   = lane >> 5;   // 0 or 1 (2 rows per wave64)
    const int sub_lane = lane & 31;   // 0..31 (16 blocks * 2 halves)
    const uint32_t row = (uint32_t) ((blockIdx.x * 4u + (uint32_t) wid) * 2u + (uint32_t) sub_id);
    if (row >= nrows_x) {
        return;
    }

    const uint32_t kbx  = (uint32_t) (sub_lane >> 1);
    const uint32_t qoff = (uint32_t) (sub_lane & 1) << 4;
    const uint32_t off_xd = kbx * (uint32_t) sizeof(block_q8_0);
    const uint32_t off_xq = off_xd + 2u + qoff;
    const uint32_t off_yd = kbx * (uint32_t) sizeof(block_q8_1);
    const uint32_t off_yq = off_yd + 4u + qoff;

    const char * base_x = reinterpret_cast<const char *>(vx_ptr) + (size_t) row * (size_t) stride_row_x * sizeof(block_q8_0);
    const int4 vx_q     = *reinterpret_cast<const int4 *>(base_x + off_xq);
    const uint16_t vx_d = *reinterpret_cast<const uint16_t *>(base_x + off_xd);
    const float d0      = __half2float(*reinterpret_cast<const __half *>(&vx_d));

    const char * base_y0 = reinterpret_cast<const char *>(vy);
    const size_t col_y_bytes = (size_t) stride_col_y * sizeof(block_q8_1);

    // Pre-unpack X once across all N columns!
    uint32_t xe0, xo0, xe1, xo1, xe2, xo2, xe3, xo3;
    q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.x, xe0, xo0);
    q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.y, xe1, xo1);
    q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.z, xe2, xo2);
    q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.w, xe3, xo3);

    float tmp[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const char * py = base_y0 + (size_t) j * col_y_bytes;
        const int4 vy_q     = *reinterpret_cast<const int4 *>(py + off_yq);
        const uint16_t vy_d = *reinterpret_cast<const uint16_t *>(py + off_yd);
        uint32_t ye, yo;
        int acc = 0;
        q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.x, ye, yo); acc = q8_dot_vpk_acc(xe0, xo0, ye, yo, acc);
        q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.y, ye, yo); acc = q8_dot_vpk_acc(xe1, xo1, ye, yo, acc);
        q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.z, ye, yo); acc = q8_dot_vpk_acc(xe2, xo2, ye, yo, acc);
        q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.w, ye, yo); acc = q8_dot_vpk_acc(xe3, xo3, ye, yo, acc);
        const float d8 = __half2float(*reinterpret_cast<const __half *>(&vy_d));
        tmp[j] = (d0 * d8) * (float) acc;
    }

    warp_reduce_sum_interleaved<32, ncols_dst>(tmp);
    if (sub_lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[(size_t) j * stride_col_dst + row] = tmp[j];
        }
    }
}

template <int ncols_dst>
__launch_bounds__(128, 4)
static __global__ void mul_mat_vec_q8_0_gcn_vpk_i4_rpb2_stream_y_wave64(
        const void * __restrict__ vx_ptr,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst) {
    const uint32_t row0 = 2u * blockIdx.x;
    if (row0 >= nrows_x) {
        return;
    }

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int tid  = (wid << 6) + lane;
    const uint32_t blk0 = (uint32_t) tid >> 1;
    const uint32_t qoff = (uint32_t) (tid & 1) << 4;
    const uint32_t blocks_per_row = ncols_x >> 5;
    const size_t row_bytes = (size_t) stride_row_x * sizeof(block_q8_0);

    const char * vx = reinterpret_cast<const char *>(vx_ptr);
    const char * base_x0 = vx + (size_t) row0 * row_bytes;
    const char * base_x1 = vx + (size_t) ((row0 + 1u < nrows_x) ? (row0 + 1u) : (nrows_x - 1u)) * row_bytes;

    const char * base_y0 = reinterpret_cast<const char *>(vy);
    const size_t col_y_bytes = (size_t) stride_col_y * sizeof(block_q8_1);

    float tmp[ncols_dst][2];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        tmp[j][0] = 0.0f;
        tmp[j][1] = 0.0f;
    }

    uint32_t off_xd = blk0 * (uint32_t) sizeof(block_q8_0);
    uint32_t off_xq = off_xd + 2u + qoff;
    uint32_t off_yd = blk0 * (uint32_t) sizeof(block_q8_1);
    uint32_t off_yq = off_yd + 4u + qoff;

    for (uint32_t kbx = blk0; kbx < blocks_per_row; kbx += 64u) {
        const int4 vx_q0     = *reinterpret_cast<const int4 *>(base_x0 + off_xq);
        const uint16_t vx_d0 = *reinterpret_cast<const uint16_t *>(base_x0 + off_xd);
        const int4 vx_q1     = *reinterpret_cast<const int4 *>(base_x1 + off_xq);
        const uint16_t vx_d1 = *reinterpret_cast<const uint16_t *>(base_x1 + off_xd);
        const float d0_0 = __half2float(*reinterpret_cast<const __half *>(&vx_d0));
        const float d0_1 = __half2float(*reinterpret_cast<const __half *>(&vx_d1));

#pragma unroll
        for (int jb = 0; jb < ncols_dst; jb += 2) {
            const char * py0 = base_y0 + (size_t) jb * col_y_bytes;
            const int4 vy_q0     = *reinterpret_cast<const int4 *>(py0 + off_yq);
            const uint16_t vy_d0 = *reinterpret_cast<const uint16_t *>(py0 + off_yd);
            if constexpr (ncols_dst % 2 == 0) {
                const char * py1 = py0 + col_y_bytes;
                const int4 vy_q1     = *reinterpret_cast<const int4 *>(py1 + off_yq);
                const uint16_t vy_d1 = *reinterpret_cast<const uint16_t *>(py1 + off_yd);
                int a00 = 0, a01 = 0, a10 = 0, a11 = 0;
                auto do_w = [&](uint32_t wx0, uint32_t wx1, uint32_t wy0, uint32_t wy1) {
                    uint32_t xe0, xo0, xe1, xo1, ye0, yo0, ye1, yo1;
                    q8_unpack_i8x4_to_i16x2(wx0, xe0, xo0);
                    q8_unpack_i8x4_to_i16x2(wx1, xe1, xo1);
                    q8_unpack_i8x4_to_i16x2(wy0, ye0, yo0);
                    q8_unpack_i8x4_to_i16x2(wy1, ye1, yo1);
                    a00 = q8_dot_vpk_acc(xe0, xo0, ye0, yo0, a00);
                    a01 = q8_dot_vpk_acc(xe1, xo1, ye0, yo0, a01);
                    a10 = q8_dot_vpk_acc(xe0, xo0, ye1, yo1, a10);
                    a11 = q8_dot_vpk_acc(xe1, xo1, ye1, yo1, a11);
                };
                do_w((uint32_t) vx_q0.x, (uint32_t) vx_q1.x, (uint32_t) vy_q0.x, (uint32_t) vy_q1.x);
                do_w((uint32_t) vx_q0.y, (uint32_t) vx_q1.y, (uint32_t) vy_q0.y, (uint32_t) vy_q1.y);
                do_w((uint32_t) vx_q0.z, (uint32_t) vx_q1.z, (uint32_t) vy_q0.z, (uint32_t) vy_q1.z);
                do_w((uint32_t) vx_q0.w, (uint32_t) vx_q1.w, (uint32_t) vy_q0.w, (uint32_t) vy_q1.w);
                const float d8_0 = __half2float(*reinterpret_cast<const __half *>(&vy_d0));
                const float d8_1 = __half2float(*reinterpret_cast<const __half *>(&vy_d1));
                tmp[jb + 0][0] = fmaf(d0_0 * d8_0, (float) a00, tmp[jb + 0][0]);
                tmp[jb + 0][1] = fmaf(d0_1 * d8_0, (float) a01, tmp[jb + 0][1]);
                tmp[jb + 1][0] = fmaf(d0_0 * d8_1, (float) a10, tmp[jb + 1][0]);
                tmp[jb + 1][1] = fmaf(d0_1 * d8_1, (float) a11, tmp[jb + 1][1]);
            } else {
                if (jb + 1 < ncols_dst) {
                    const char * py1 = py0 + col_y_bytes;
                    const int4 vy_q1     = *reinterpret_cast<const int4 *>(py1 + off_yq);
                    const uint16_t vy_d1 = *reinterpret_cast<const uint16_t *>(py1 + off_yd);
                    int a00 = 0, a01 = 0, a10 = 0, a11 = 0;
                    auto do_w = [&](uint32_t wx0, uint32_t wx1, uint32_t wy0, uint32_t wy1) {
                        uint32_t xe0, xo0, xe1, xo1, ye0, yo0, ye1, yo1;
                        q8_unpack_i8x4_to_i16x2(wx0, xe0, xo0);
                        q8_unpack_i8x4_to_i16x2(wx1, xe1, xo1);
                        q8_unpack_i8x4_to_i16x2(wy0, ye0, yo0);
                        q8_unpack_i8x4_to_i16x2(wy1, ye1, yo1);
                        a00 = q8_dot_vpk_acc(xe0, xo0, ye0, yo0, a00);
                        a01 = q8_dot_vpk_acc(xe1, xo1, ye0, yo0, a01);
                        a10 = q8_dot_vpk_acc(xe0, xo0, ye1, yo1, a10);
                        a11 = q8_dot_vpk_acc(xe1, xo1, ye1, yo1, a11);
                    };
                    do_w((uint32_t) vx_q0.x, (uint32_t) vx_q1.x, (uint32_t) vy_q0.x, (uint32_t) vy_q1.x);
                    do_w((uint32_t) vx_q0.y, (uint32_t) vx_q1.y, (uint32_t) vy_q0.y, (uint32_t) vy_q1.y);
                    do_w((uint32_t) vx_q0.z, (uint32_t) vx_q1.z, (uint32_t) vy_q0.z, (uint32_t) vy_q1.z);
                    do_w((uint32_t) vx_q0.w, (uint32_t) vx_q1.w, (uint32_t) vy_q0.w, (uint32_t) vy_q1.w);
                    const float d8_0 = __half2float(*reinterpret_cast<const __half *>(&vy_d0));
                    const float d8_1 = __half2float(*reinterpret_cast<const __half *>(&vy_d1));
                    tmp[jb + 0][0] = fmaf(d0_0 * d8_0, (float) a00, tmp[jb + 0][0]);
                    tmp[jb + 0][1] = fmaf(d0_1 * d8_0, (float) a01, tmp[jb + 0][1]);
                    tmp[jb + 1][0] = fmaf(d0_0 * d8_1, (float) a10, tmp[jb + 1][0]);
                    tmp[jb + 1][1] = fmaf(d0_1 * d8_1, (float) a11, tmp[jb + 1][1]);
                } else {
                    int a00 = 0, a01 = 0;
                    auto do_w1 = [&](uint32_t wx0, uint32_t wx1, uint32_t wy0) {
                        uint32_t xe0, xo0, xe1, xo1, ye0, yo0;
                        q8_unpack_i8x4_to_i16x2(wx0, xe0, xo0);
                        q8_unpack_i8x4_to_i16x2(wx1, xe1, xo1);
                        q8_unpack_i8x4_to_i16x2(wy0, ye0, yo0);
                        a00 = q8_dot_vpk_acc(xe0, xo0, ye0, yo0, a00);
                        a01 = q8_dot_vpk_acc(xe1, xo1, ye0, yo0, a01);
                    };
                    do_w1((uint32_t) vx_q0.x, (uint32_t) vx_q1.x, (uint32_t) vy_q0.x);
                    do_w1((uint32_t) vx_q0.y, (uint32_t) vx_q1.y, (uint32_t) vy_q0.y);
                    do_w1((uint32_t) vx_q0.z, (uint32_t) vx_q1.z, (uint32_t) vy_q0.z);
                    do_w1((uint32_t) vx_q0.w, (uint32_t) vx_q1.w, (uint32_t) vy_q0.w);
                    const float d8_0 = __half2float(*reinterpret_cast<const __half *>(&vy_d0));
                    tmp[jb][0] = fmaf(d0_0 * d8_0, (float) a00, tmp[jb][0]);
                    tmp[jb][1] = fmaf(d0_1 * d8_0, (float) a01, tmp[jb][1]);
                }
            }
        }

        off_xd += 64u * (uint32_t) sizeof(block_q8_0);
        off_xq += 64u * (uint32_t) sizeof(block_q8_0);
        off_yd += 64u * (uint32_t) sizeof(block_q8_1);
        off_yq += 64u * (uint32_t) sizeof(block_q8_1);
    }

    __shared__ float smem[ncols_dst][2][64];
    if (wid == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            smem[j][0][lane] = tmp[j][0];
            smem[j][1][lane] = tmp[j][1];
        }
        __syncthreads();
        return;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        tmp[j][0] += smem[j][0][lane];
        tmp[j][1] += smem[j][1][lane];
    }

    warp_reduce_sum_interleaved<64, ncols_dst * 2>(&tmp[0][0]);

    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[(size_t) j * stride_col_dst + row0] = tmp[j][0];
        }
    } else if (lane == 1 && (row0 + 1u < nrows_x)) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[(size_t) j * stride_col_dst + row0 + 1u] = tmp[j][1];
        }
    }
}

static bool try_launch_q8_0_gcn_saddr_wave64(
        const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int nsamples_x, const int nsamples_dst,
        const int cc, const int warp_size, cudaStream_t stream) {
    if (!GGML_CUDA_CC_IS_GCN(cc) || warp_size != 64 || type_dst != GGML_TYPE_F32 ||
            ncols_dst < 1 || ncols_dst > 8 || (ncols_x % QK8_0) != 0 ||
            nchannels_x != 1 || nchannels_y != 1 || nchannels_dst != 1 ||
            nsamples_x != 1 || nsamples_dst != 1) {
        return false;
    }
    if (fusion.x_bias != nullptr || fusion.gate_bias != nullptr || fusion.shared_up != nullptr ||
            fusion.x_scale != nullptr || fusion.gate_scale != nullptr) {
        return false;
    }
    const bool has_gate_swiglu = (fusion.gate != nullptr);
    if (has_gate_swiglu && fusion.glu_op != GGML_GLU_OP_SWIGLU) {
        return false;
    }

    // VOP3P Rapid Packed Math int4 dispatch for N=3..4 on large K>=2048, M>=2048 (unfused):
    // Eliminates Vega 10 emulated-dp4a VALU bottleneck on N>=3 (46-56 VGPR, 0 spills, bit-exact).
    // (N=1..2 stays on 16-28 VGPR int2 SDWA where 8-10 waves/SIMD already saturates HBM2.)
    static const bool enable_vpk = []() {
        const char * env = getenv("GGML_HIP_Q8_VPK");
        return !(env != nullptr && env[0] == '0');
    }();

    if (enable_vpk && !has_gate_swiglu && ncols_dst >= 5 && ncols_dst <= 8 && ncols_x >= 2048 && nrows_x >= 2048) {
        uint32_t nblks_r2 = (uint32_t) (((uint32_t) nrows_x + 1u) / 2u);
        if (nblks_r2 >= 1009u && nblks_r2 <= 1024u) {
            nblks_r2 = 1025u;
        }
        const dim3 gdims_r2(nblks_r2, 1, 1);
        const dim3 bdims_r2(64, 2, 1);
        switch (ncols_dst) {
            case 5: mul_mat_vec_q8_0_gcn_vpk_i4_rpb2_stream_y_wave64<5><<<gdims_r2, bdims_r2, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
            case 6: mul_mat_vec_q8_0_gcn_vpk_i4_rpb2_stream_y_wave64<6><<<gdims_r2, bdims_r2, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
            case 7: mul_mat_vec_q8_0_gcn_vpk_i4_rpb2_stream_y_wave64<7><<<gdims_r2, bdims_r2, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
            case 8: mul_mat_vec_q8_0_gcn_vpk_i4_rpb2_stream_y_wave64<8><<<gdims_r2, bdims_r2, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    static const bool opt_k512 = []() {
        const char * e = getenv("GGML_HIP_N6_DENSE_OPT");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (enable_vpk && opt_k512 && !has_gate_swiglu && ncols_dst >= 5 && ncols_dst <= 8 && ncols_x == 512) {
        const dim3 gdims_k512(((uint32_t) nrows_x + 7u) / 8u, 1, 1);
        const dim3 bdims_k512(64, 4, 1);
        switch (ncols_dst) {
            case 5: mul_mat_vec_q8_0_k512_vpk_wave64<5><<<gdims_k512, bdims_k512, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
            case 6: mul_mat_vec_q8_0_k512_vpk_wave64<6><<<gdims_k512, bdims_k512, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
            case 7: mul_mat_vec_q8_0_k512_vpk_wave64<7><<<gdims_k512, bdims_k512, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
            case 8: mul_mat_vec_q8_0_k512_vpk_wave64<8><<<gdims_k512, bdims_k512, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, nrows_x, stride_row_x, stride_col_y, stride_col_dst); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (enable_vpk && ncols_dst >= 5 && ncols_dst <= 8) {
        uint32_t nblks_s = (uint32_t) nrows_x;
        if (nblks_s >= 1009u && nblks_s <= 1024u) {
            nblks_s = 1025u;
        }
        const bool use_2w = (ncols_x >= 2048);
        const dim3 gdims_s(nblks_s, 1, 1);
        const dim3 bdims_s(64, use_2w ? 2 : 1, 1);
        auto dispatch_sy = [&](auto n_tag) {
            constexpr int N = decltype(n_tag)::value;
            if (has_gate_swiglu) {
                if (use_2w) {
                    mul_mat_vec_q8_0_gcn_vpk_i4_stream_y_wave64<N, 2, true><<<gdims_s, bdims_s, 0, stream>>>(
                        vx, fusion.gate, (const block_q8_1 *) vy, (float *) dst,
                        ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
                } else {
                    mul_mat_vec_q8_0_gcn_vpk_i4_stream_y_wave64<N, 1, true><<<gdims_s, bdims_s, 0, stream>>>(
                        vx, fusion.gate, (const block_q8_1 *) vy, (float *) dst,
                        ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
                }
            } else {
                if (use_2w) {
                    mul_mat_vec_q8_0_gcn_vpk_i4_stream_y_wave64<N, 2, false><<<gdims_s, bdims_s, 0, stream>>>(
                        vx, nullptr, (const block_q8_1 *) vy, (float *) dst,
                        ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
                } else {
                    mul_mat_vec_q8_0_gcn_vpk_i4_stream_y_wave64<N, 1, false><<<gdims_s, bdims_s, 0, stream>>>(
                        vx, nullptr, (const block_q8_1 *) vy, (float *) dst,
                        ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
                }
            }
        };
        switch (ncols_dst) {
            case 5: dispatch_sy(std::integral_constant<int, 5>{}); break;
            case 6: dispatch_sy(std::integral_constant<int, 6>{}); break;
            case 7: dispatch_sy(std::integral_constant<int, 7>{}); break;
            case 8: dispatch_sy(std::integral_constant<int, 8>{}); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (ncols_dst > 4) {
        return false;
    }

    if (enable_vpk && !has_gate_swiglu && ncols_dst >= 3 && ncols_dst <= 4 && ncols_x >= 2048 && nrows_x >= 2048) {
        uint32_t nblks_v = (uint32_t) (((uint32_t) nrows_x + 1u) / 2u);
        if (nblks_v >= 1009u && nblks_v <= 1024u) {
            nblks_v = 1025u;
        }
        const dim3 gdims_v(nblks_v, 1, 1);
        const dim3 bdims_v(64, 2, 1);
        if (ncols_dst == 3) {
            mul_mat_vec_q8_0_gcn_vpk_i4_wave64<3, 2><<<gdims_v, bdims_v, 0, stream>>>(
                vx, (const block_q8_1 *) vy, (float *) dst,
                ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
        } else {
            mul_mat_vec_q8_0_gcn_vpk_i4_wave64<4, 2><<<gdims_v, bdims_v, 0, stream>>>(
                vx, (const block_q8_1 *) vy, (float *) dst,
                ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Choose rpb:
    // - Fused gate+up: rpb=1 for M<=1024 (2x CU saturation on [512, 2048], -25.3% measured!), rpb=2 for M>1024.
    // - Unfused N=1: rpb=2 for small K<=512 & M>=1024 (matches small_k), rpb=1 otherwise.
    // - Unfused N>=2: rpb=1 for M<=1024 (CU saturation), rpb=2 for M>1024.
    // On Vega 10 (64 CUs, 28 VGPR = 8 waves/SIMD = 16 blks/CU), gridDim.x in [1009..1024] hits a 2x-4.7x hardware cliff;
    // padding gridDim.x to 1025 (+1 immediate-return block) avoids it completely!
    bool use_rpb2;
    static const bool lmhead_rpb2 = [] {
        const char * e = getenv("GGML_HIP_LMHEAD_RPB2");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (has_gate_swiglu) {
        use_rpb2 = (nrows_x > 1024);
    } else if (ncols_dst == 1) {
        use_rpb2 = (ncols_x <= 512 && nrows_x >= 1024) || (lmhead_rpb2 && nrows_x >= 32768);
    } else {
        use_rpb2 = (nrows_x > 1024);
    }

    uint32_t nblks = use_rpb2 ? (uint32_t) ((nrows_x + 1) / 2) : (uint32_t) nrows_x;
    if (use_rpb2 && nblks >= 1009u && nblks <= 1024u) {
        nblks = 1025u;
    }

    const dim3 gdims(nblks, 1, 1);
    const dim3 bdims(64, 2, 1);

    auto dispatch = [&](auto ncols_tag) {
        constexpr int N = decltype(ncols_tag)::value;
        if (has_gate_swiglu) {
            if (use_rpb2) {
                mul_mat_vec_q8_0_gcn_saddr_wave64<N, 2, true><<<gdims, bdims, 0, stream>>>(
                    vx, fusion.gate, (const block_q8_1 *) vy, (float *) dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
            } else {
                mul_mat_vec_q8_0_gcn_saddr_wave64<N, 1, true><<<gdims, bdims, 0, stream>>>(
                    vx, fusion.gate, (const block_q8_1 *) vy, (float *) dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
            }
        } else {
            if (use_rpb2) {
                mul_mat_vec_q8_0_gcn_saddr_wave64<N, 2, false><<<gdims, bdims, 0, stream>>>(
                    vx, nullptr, (const block_q8_1 *) vy, (float *) dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
            } else {
                mul_mat_vec_q8_0_gcn_saddr_wave64<N, 1, false><<<gdims, bdims, 0, stream>>>(
                    vx, nullptr, (const block_q8_1 *) vy, (float *) dst,
                    ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst);
            }
        }
    };

    switch (ncols_dst) {
        case 1: dispatch(std::integral_constant<int, 1>{}); break;
        case 2: dispatch(std::integral_constant<int, 2>{}); break;
        case 3: dispatch(std::integral_constant<int, 3>{}); break;
        case 4: dispatch(std::integral_constant<int, 4>{}); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}


// ============================================================================
// gfx900 Wave64 SADDR Q8_0 MoE kernels for MTP blk.40 (gate_up K=2048 & down_fused K=512)
// Uses int4 (16B) loads (2 lanes/block), readfirstlane uniform expert base, 0 spills,
// hardware rcpf SiLU, and exact N=2 expert deduplication on down_fused (avoids 1024-block cliff).
// ============================================================================
static __device__ __forceinline__ float q8_0_dot_vdr4_saddr(
        const char * __restrict__ vx_exp,
        const char * __restrict__ vy_e,
        const uint32_t x_d_off,
        const uint32_t x_q_off,
        const uint32_t y_d_off,
        const uint32_t y_q_off) {
    const int4 xq     = *reinterpret_cast<const int4 *>(vx_exp + x_q_off);
    const uint16_t xd = *reinterpret_cast<const uint16_t *>(vx_exp + x_d_off);
    const int4 yq     = *reinterpret_cast<const int4 *>(vy_e + y_q_off);
    const uint16_t yd = *reinterpret_cast<const uint16_t *>(vy_e + y_d_off);
    int sum = ggml_cuda_dp4a(xq.x, yq.x, 0);
    sum     = ggml_cuda_dp4a(xq.y, yq.y, sum);
    sum     = ggml_cuda_dp4a(xq.z, yq.z, sum);
    sum     = ggml_cuda_dp4a(xq.w, yq.w, sum);
    const float d0 = __half2float(*reinterpret_cast<const __half *>(&xd));
    const float d8 = __half2float(*reinterpret_cast<const __half *>(&yd));
    return (d0 * d8) * (float) sum;
}

static __device__ __forceinline__ void q8_0_dot_vdr4_x2_saddr(
        const char * __restrict__ vx_exp,
        const char * __restrict__ vy_e0,
        const char * __restrict__ vy_e1,
        const uint32_t x_d_off,
        const uint32_t x_q_off,
        const uint32_t y_d_off,
        const uint32_t y_q_off,
        float & out0,
        float & out1) {
    const int4 xq     = *reinterpret_cast<const int4 *>(vx_exp + x_q_off);
    const uint16_t xd = *reinterpret_cast<const uint16_t *>(vx_exp + x_d_off);
    const int4 y0     = *reinterpret_cast<const int4 *>(vy_e0 + y_q_off);
    const uint16_t d0 = *reinterpret_cast<const uint16_t *>(vy_e0 + y_d_off);
    const int4 y1     = *reinterpret_cast<const int4 *>(vy_e1 + y_q_off);
    const uint16_t d1 = *reinterpret_cast<const uint16_t *>(vy_e1 + y_d_off);
    int s0 = ggml_cuda_dp4a(xq.x, y0.x, 0);
    s0     = ggml_cuda_dp4a(xq.y, y0.y, s0);
    s0     = ggml_cuda_dp4a(xq.z, y0.z, s0);
    s0     = ggml_cuda_dp4a(xq.w, y0.w, s0);
    int s1 = ggml_cuda_dp4a(xq.x, y1.x, 0);
    s1     = ggml_cuda_dp4a(xq.y, y1.y, s1);
    s1     = ggml_cuda_dp4a(xq.z, y1.z, s1);
    s1     = ggml_cuda_dp4a(xq.w, y1.w, s1);
    const float dx = __half2float(*reinterpret_cast<const __half *>(&xd));
    out0 = (dx * __half2float(*reinterpret_cast<const __half *>(&d0))) * (float) s0;
    out1 = (dx * __half2float(*reinterpret_cast<const __half *>(&d1))) * (float) s1;
}

// Q8_0 MoE fused gate+up SwiGLU (K=2048, 64 blocks = 2 iters of int4 across 64 lanes, 0 LDS)
// Supports N=1..4 with full 1/2/3/4-way exact expert dedup AND optional fused shared_up/shared_gate expert!
template <int nwarps_y>
__launch_bounds__(64 * nwarps_y, 5)
static __global__ void mul_mat_vec_q8_0_moe_gate_up_k2048_wave64(
        const void * __restrict__ vx,
        const void * __restrict__ vg,
        const void * __restrict__ shared_up,
        const void * __restrict__ shared_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        float * __restrict__ shared_dst,
        const uint32_t nrows_x,
        const uint3 nchannels_y_fd,
        const uint32_t nchannels_dst,
        const uint32_t ncols_dst,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_dst,
        const uint32_t stride_col_dst,
        const uint32_t shared_stride_col_dst,
        const uint32_t ids_stride) {
    const uint32_t row = blockIdx.x * nwarps_y + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }
    const uint32_t e = blockIdx.y;
    const uint32_t j = blockIdx.z;
    const bool is_shared = (e == nchannels_dst);
    const int lane = threadIdx.x; // 0..63
    const uint32_t blk0 = (uint32_t) (lane >> 1);       // 0..31
    const uint32_t qoff = (uint32_t) ((lane & 1) * 16); // 0 or 16 bytes
    const uint32_t yd0_off = blk0 * (uint32_t) sizeof(block_q8_1);
    const uint32_t yd1_off = (blk0 + 32u) * (uint32_t) sizeof(block_q8_1);
    const uint32_t xd0_off = (row * stride_row_x + blk0) * (uint32_t) sizeof(block_q8_0);
    const uint32_t xd1_off = xd0_off + 32u * (uint32_t) sizeof(block_q8_0);

    uint32_t m_tok[4];
    uint32_t m_ch[4];
    int cnt = 0;
    const char * x_up_base = nullptr;
    const char * x_gt_base = nullptr;

    if (is_shared) {
        if ((j & 3u) != 0u) {
            return;
        }
        cnt = (int) ((ncols_dst - j) < 4u ? (ncols_dst - j) : 4u);
        for (int k = 0; k < cnt; ++k) {
            m_tok[k] = j + (uint32_t) k;
            m_ch[k]  = 0u;
        }
        x_up_base = (const char *) shared_up;
        x_gt_base = (const char *) shared_gate;
    } else {
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids[(size_t) j * ids_stride + e]);
        if (expert_id < 0) {
            if (lane == 0) {
                dst[(size_t) j * stride_col_dst + (size_t) e * stride_channel_dst + row] = 0.0f;
            }
            return;
        }
        int earlier_cnt = 0;
        for (uint32_t t = 0; t < j; ++t) {
            const int32_t * idst = ids + (size_t) t * ids_stride;
            for (uint32_t c = 0; c < nchannels_dst; ++c) {
                if (__builtin_amdgcn_readfirstlane(idst[c]) == expert_id) {
                    ++earlier_cnt;
                    break;
                }
            }
        }
        if ((earlier_cnt & 3) != 0) {
            return;
        }
        m_tok[0] = j;
        m_ch[0]  = e;
        cnt = 1;
        for (uint32_t t = j + 1; t < ncols_dst && cnt < 4; ++t) {
            const int32_t * idst = ids + (size_t) t * ids_stride;
            for (uint32_t c = 0; c < nchannels_dst; ++c) {
                if (__builtin_amdgcn_readfirstlane(idst[c]) == expert_id) {
                    m_tok[cnt] = t;
                    m_ch[cnt]  = c;
                    ++cnt;
                    break;
                }
            }
        }
        const size_t exp_byte_off = (size_t) expert_id * stride_channel_x * sizeof(block_q8_0);
        x_up_base = (const char *) vx + exp_byte_off;
        x_gt_base = (const char *) vg + exp_byte_off;
    }

    auto dot_x_pass = [&](const char * x_exp, float * out_vals) {
        const int4 xq0     = *reinterpret_cast<const int4 *>(x_exp + xd0_off + 2u + qoff);
        const uint16_t xd0 = *reinterpret_cast<const uint16_t *>(x_exp + xd0_off);
        const int4 xq1     = *reinterpret_cast<const int4 *>(x_exp + xd1_off + 2u + qoff);
        const uint16_t xd1 = *reinterpret_cast<const uint16_t *>(x_exp + xd1_off);
        const float dx0    = __half2float(*reinterpret_cast<const __half *>(&xd0));
        const float dx1    = __half2float(*reinterpret_cast<const __half *>(&xd1));

        for (int k = 0; k < cnt; ++k) {
            const uint32_t y_ch = is_shared ? 0u : fastmodulo(m_ch[k], nchannels_y_fd);
            const char * vy_base = reinterpret_cast<const char *>(vy + (size_t) m_tok[k] * stride_col_y + (size_t) y_ch * stride_channel_y);
            const int4 yq0     = *reinterpret_cast<const int4 *>(vy_base + yd0_off + 4u + qoff);
            const uint16_t yd0 = *reinterpret_cast<const uint16_t *>(vy_base + yd0_off);
            const int4 yq1     = *reinterpret_cast<const int4 *>(vy_base + yd1_off + 4u + qoff);
            const uint16_t yd1 = *reinterpret_cast<const uint16_t *>(vy_base + yd1_off);
#if defined(__gfx900__)
            uint32_t xe, xo, ye, yo;
            int s0 = 0, s1 = 0;
            q8_unpack_i8x4_to_i16x2((uint32_t) xq0.x, xe, xo); q8_unpack_i8x4_to_i16x2((uint32_t) yq0.x, ye, yo); s0 = q8_dot_vpk_acc(xe, xo, ye, yo, s0);
            q8_unpack_i8x4_to_i16x2((uint32_t) xq0.y, xe, xo); q8_unpack_i8x4_to_i16x2((uint32_t) yq0.y, ye, yo); s0 = q8_dot_vpk_acc(xe, xo, ye, yo, s0);
            q8_unpack_i8x4_to_i16x2((uint32_t) xq0.z, xe, xo); q8_unpack_i8x4_to_i16x2((uint32_t) yq0.z, ye, yo); s0 = q8_dot_vpk_acc(xe, xo, ye, yo, s0);
            q8_unpack_i8x4_to_i16x2((uint32_t) xq0.w, xe, xo); q8_unpack_i8x4_to_i16x2((uint32_t) yq0.w, ye, yo); s0 = q8_dot_vpk_acc(xe, xo, ye, yo, s0);
            q8_unpack_i8x4_to_i16x2((uint32_t) xq1.x, xe, xo); q8_unpack_i8x4_to_i16x2((uint32_t) yq1.x, ye, yo); s1 = q8_dot_vpk_acc(xe, xo, ye, yo, s1);
            q8_unpack_i8x4_to_i16x2((uint32_t) xq1.y, xe, xo); q8_unpack_i8x4_to_i16x2((uint32_t) yq1.y, ye, yo); s1 = q8_dot_vpk_acc(xe, xo, ye, yo, s1);
            q8_unpack_i8x4_to_i16x2((uint32_t) xq1.z, xe, xo); q8_unpack_i8x4_to_i16x2((uint32_t) yq1.z, ye, yo); s1 = q8_dot_vpk_acc(xe, xo, ye, yo, s1);
            q8_unpack_i8x4_to_i16x2((uint32_t) xq1.w, xe, xo); q8_unpack_i8x4_to_i16x2((uint32_t) yq1.w, ye, yo); s1 = q8_dot_vpk_acc(xe, xo, ye, yo, s1);
#else
            int s0 = ggml_cuda_dp4a(xq0.x, yq0.x, 0);
            s0     = ggml_cuda_dp4a(xq0.y, yq0.y, s0);
            s0     = ggml_cuda_dp4a(xq0.z, yq0.z, s0);
            s0     = ggml_cuda_dp4a(xq0.w, yq0.w, s0);
            int s1 = ggml_cuda_dp4a(xq1.x, yq1.x, 0);
            s1     = ggml_cuda_dp4a(xq1.y, yq1.y, s1);
            s1     = ggml_cuda_dp4a(xq1.z, yq1.z, s1);
            s1     = ggml_cuda_dp4a(xq1.w, yq1.w, s1);
#endif
            const float fd0 = __half2float(*reinterpret_cast<const __half *>(&yd0));
            const float fd1 = __half2float(*reinterpret_cast<const __half *>(&yd1));
            out_vals[k] = fmaf(dx0 * fd0, (float) s0, (dx1 * fd1) * (float) s1);
        }
    };

    float up_v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float gt_v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    dot_x_pass(x_up_base, up_v);
    dot_x_pass(x_gt_base, gt_v);

    if (cnt == 1) {
        float pair[2] = { up_v[0], gt_v[0] };
        warp_reduce_sum_interleaved<64, 2>(pair);
        up_v[0] = pair[0]; gt_v[0] = pair[1];
    } else if (cnt == 2) {
        float quad[4] = { up_v[0], up_v[1], gt_v[0], gt_v[1] };
        warp_reduce_sum_interleaved<64, 4>(quad);
        up_v[0] = quad[0]; up_v[1] = quad[1];
        gt_v[0] = quad[2]; gt_v[1] = quad[3];
    } else {
        warp_reduce_sum_interleaved<64, 4>(up_v);
        warp_reduce_sum_interleaved<64, 4>(gt_v);
    }

    if (lane == 0) {
        for (int k = 0; k < cnt; ++k) {
            const float g = gt_v[k];
#if defined(__gfx900__)
            const float silu_g = g * __builtin_amdgcn_rcpf(1.0f + __expf(-g));
#else
            const float silu_g = ggml_cuda_op_silu_single(g);
#endif
            if (is_shared) {
                shared_dst[(size_t) m_tok[k] * shared_stride_col_dst + row] = up_v[k] * silu_g;
            } else {
                dst[(size_t) m_tok[k] * stride_col_dst + (size_t) m_ch[k] * stride_channel_dst + row] = up_v[k] * silu_g;
            }
        }
    }
}

// Q8_0 MoE fused down_projection + weighted reduction (K=512, N=1, 0 K-loop, 2 rows/wave64, 256 blocks)
template <int nwarps_y>
__launch_bounds__(64 * nwarps_y, 6)
static __global__ void mul_mat_vec_q8_0_moe_down_fused_k512_n1_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t n_expert_used,
        const uint32_t nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y) {
    const int lane     = threadIdx.x;
    const int sub_id   = lane >> 5;  // 0 or 1 -> 2 rows per wave64
    const int sub_lane = lane & 31;  // 0..31 -> covers all 16 Q8_0 blocks (K=512)
    const uint32_t row = (blockIdx.x * nwarps_y + threadIdx.y) * 2 + sub_id;
    if (row >= nrows_x) {
        return;
    }

    const uint32_t blk  = (uint32_t) (sub_lane >> 1);       // 0..15
    const uint32_t qoff = (uint32_t) ((sub_lane & 1) * 16); // 0 or 16 bytes
    const uint32_t x_d_off = (row * stride_row_x + blk) * (uint32_t) sizeof(block_q8_0);
    const uint32_t x_q_off = x_d_off + 2u + qoff;
    const uint32_t y_d_off = blk * (uint32_t) sizeof(block_q8_1);
    const uint32_t y_q_off = y_d_off + 4u + qoff;

    const size_t exp_stride_bytes = (size_t) stride_channel_x * sizeof(block_q8_0);
    float acc = 0.0f;

#pragma unroll 1
    for (uint32_t e = 0; e < n_expert_used; ++e) {
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids[e]);
        if (expert_id < 0) {
            continue;
        }
        float w = weights[e];
        if (expert_scale != nullptr) {
            w *= expert_scale[e];
        }
        const uint32_t ey = (nchannels_y == 1) ? 0u : e;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e   = (const char *) (vy + (size_t) ey * stride_channel_y);
        acc = fmaf(w, q8_0_dot_vdr4_saddr(vx_exp, vy_e, x_d_off, x_q_off, y_d_off, y_q_off), acc);
    }

    acc = warp_reduce_sum<32, true>(acc);
    if (sub_lane == 0) {
        dst[row] = acc;
    }
}

// Q8_0 MoE fused down_projection + weighted reduction with exact expert dedup (K=512, N=2, 256 blocks)
template <int nwarps_y>
__launch_bounds__(64 * nwarps_y, 6)
static __global__ void mul_mat_vec_q8_0_moe_down_fused_k512_n2_dedup_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t n_expert_used,
        const uint32_t nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t ids_stride) {
    const int lane     = threadIdx.x;
    const int sub_id   = lane >> 5;
    const int sub_lane = lane & 31;
    const uint32_t row = (blockIdx.x * nwarps_y + threadIdx.y) * 2 + sub_id;
    if (row >= nrows_x) {
        return;
    }

    const uint32_t blk  = (uint32_t) (sub_lane >> 1);
    const uint32_t qoff = (uint32_t) ((sub_lane & 1) * 16);
    const uint32_t x_d_off = (row * stride_row_x + blk) * (uint32_t) sizeof(block_q8_0);
    const uint32_t x_q_off = x_d_off + 2u + qoff;
    const uint32_t y_d_off = blk * (uint32_t) sizeof(block_q8_1);
    const uint32_t y_q_off = y_d_off + 4u + qoff;

    const int32_t * ids0 = ids;
    const int32_t * ids1 = ids + ids_stride;
    const size_t exp_stride_bytes = (size_t) stride_channel_x * sizeof(block_q8_0);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint32_t matched1 = 0u;

#pragma unroll 1
    for (uint32_t e0 = 0; e0 < n_expert_used; ++e0) {
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids0[e0]);
        if (expert_id < 0) {
            continue;
        }
        int match_e1 = -1;
        for (uint32_t c = 0; c < n_expert_used; ++c) {
            if (__builtin_amdgcn_readfirstlane(ids1[c]) == expert_id) {
                match_e1 = (int) c;
                break;
            }
        }
        float w0 = weights[e0];
        if (expert_scale != nullptr) {
            w0 *= expert_scale[e0];
        }
        const uint32_t ey0 = (nchannels_y == 1) ? 0u : e0;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e0  = (const char *) (vy + (size_t) ey0 * stride_channel_y);

        if (match_e1 >= 0) {
            matched1 |= (1u << match_e1);
            float w1 = weights[n_expert_used + (uint32_t) match_e1];
            if (expert_scale != nullptr) {
                w1 *= expert_scale[n_expert_used + (uint32_t) match_e1];
            }
            const uint32_t ey1 = (nchannels_y == 1) ? 0u : (uint32_t) match_e1;
            const char * vy_e1 = (const char *) (vy + (size_t) stride_col_y + (size_t) ey1 * stride_channel_y);
            float d0 = 0.0f, d1 = 0.0f;
            q8_0_dot_vdr4_x2_saddr(vx_exp, vy_e0, vy_e1, x_d_off, x_q_off, y_d_off, y_q_off, d0, d1);
            acc0 = fmaf(w0, d0, acc0);
            acc1 = fmaf(w1, d1, acc1);
        } else {
            acc0 = fmaf(w0, q8_0_dot_vdr4_saddr(vx_exp, vy_e0, x_d_off, x_q_off, y_d_off, y_q_off), acc0);
        }
    }

#pragma unroll 1
    for (uint32_t e1 = 0; e1 < n_expert_used; ++e1) {
        if (matched1 & (1u << e1)) {
            continue;
        }
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids1[e1]);
        if (expert_id < 0) {
            continue;
        }
        float w1 = weights[n_expert_used + e1];
        if (expert_scale != nullptr) {
            w1 *= expert_scale[e1 + n_expert_used];
        }
        const uint32_t ey1 = (nchannels_y == 1) ? 0u : e1;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e1  = (const char *) (vy + (size_t) stride_col_y + (size_t) ey1 * stride_channel_y);
        acc1 = fmaf(w1, q8_0_dot_vdr4_saddr(vx_exp, vy_e1, x_d_off, x_q_off, y_d_off, y_q_off), acc1);
    }

    float acc_pair[2] = { acc0, acc1 };
    warp_reduce_sum_interleaved<32, 2>(acc_pair);
    if (sub_lane == 0) {
        dst[row]                    = acc_pair[0];
        dst[(size_t) nrows_x + row] = acc_pair[1];
    }
}

// Q8_0 MoE fused down_projection + weighted reduction for N=3..4 using gdims.y=2 parallel token pairs (512 blocks = 2048 waves, 0 LDS, 0 spills)
template <int nwarps_y>
__launch_bounds__(64 * nwarps_y, 6)
static __global__ void mul_mat_vec_q8_0_moe_down_fused_k512_n34_pair_dedup_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t n_expert_used,
        const uint32_t n_tokens,
        const uint32_t nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t ids_stride) {
    const int lane     = threadIdx.x;
    const int sub_id   = lane >> 5;
    const int sub_lane = lane & 31;
    const uint32_t row = (blockIdx.x * nwarps_y + threadIdx.y) * 2u + (uint32_t) sub_id;
    if (row >= nrows_x) {
        return;
    }

    const uint32_t t_base = blockIdx.y * 2u;
    const bool has_second = (t_base + 1u) < n_tokens;

    const uint32_t blk  = (uint32_t) (sub_lane >> 1);
    const uint32_t qoff = (uint32_t) ((sub_lane & 1) * 16);
    const uint32_t x_d_off = (row * stride_row_x + blk) * (uint32_t) sizeof(block_q8_0);
    const uint32_t x_q_off = x_d_off + 2u + qoff;
    const uint32_t y_d_off = blk * (uint32_t) sizeof(block_q8_1);
    const uint32_t y_q_off = y_d_off + 4u + qoff;

    const int32_t * ids0 = ids + (size_t) t_base * ids_stride;
    const block_q8_1 * vy0_base = vy + (size_t) t_base * stride_col_y;
    const size_t w0_base = (size_t) t_base * n_expert_used;
    const size_t exp_stride_bytes = (size_t) stride_channel_x * sizeof(block_q8_0);

    if (!has_second) {
        float acc0 = 0.0f;
#pragma unroll 1
        for (uint32_t e0 = 0; e0 < n_expert_used; ++e0) {
            const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids0[e0]);
            if (expert_id < 0) continue;
            float w0 = weights[w0_base + e0];
            if (expert_scale != nullptr) w0 *= expert_scale[w0_base + e0];
            const uint32_t ey0 = (nchannels_y == 1) ? 0u : e0;
            const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
            const char * vy_e0  = (const char *) (vy0_base + (size_t) ey0 * stride_channel_y);
            acc0 = fmaf(w0, q8_0_dot_vdr4_saddr(vx_exp, vy_e0, x_d_off, x_q_off, y_d_off, y_q_off), acc0);
        }
        acc0 = warp_reduce_sum<32, true>(acc0);
        if (sub_lane == 0) {
            dst[(size_t) t_base * nrows_x + row] = acc0;
        }
        return;
    }

    const int32_t * ids1 = ids0 + ids_stride;
    const block_q8_1 * vy1_base = vy0_base + stride_col_y;
    const size_t w1_base = w0_base + n_expert_used;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint32_t matched1 = 0u;

#pragma unroll 1
    for (uint32_t e0 = 0; e0 < n_expert_used; ++e0) {
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids0[e0]);
        if (expert_id < 0) continue;
        int match_e1 = -1;
        for (uint32_t c = 0; c < n_expert_used; ++c) {
            if (__builtin_amdgcn_readfirstlane(ids1[c]) == expert_id) {
                match_e1 = (int) c;
                break;
            }
        }
        float w0 = weights[w0_base + e0];
        if (expert_scale != nullptr) w0 *= expert_scale[w0_base + e0];
        const uint32_t ey0 = (nchannels_y == 1) ? 0u : e0;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e0  = (const char *) (vy0_base + (size_t) ey0 * stride_channel_y);
        if (match_e1 >= 0) {
            matched1 |= (1u << match_e1);
            float w1 = weights[w1_base + (uint32_t) match_e1];
            if (expert_scale != nullptr) w1 *= expert_scale[w1_base + (uint32_t) match_e1];
            const uint32_t ey1 = (nchannels_y == 1) ? 0u : (uint32_t) match_e1;
            const char * vy_e1 = (const char *) (vy1_base + (size_t) ey1 * stride_channel_y);
            float d0 = 0.0f, d1 = 0.0f;
            q8_0_dot_vdr4_x2_saddr(vx_exp, vy_e0, vy_e1, x_d_off, x_q_off, y_d_off, y_q_off, d0, d1);
            acc0 = fmaf(w0, d0, acc0);
            acc1 = fmaf(w1, d1, acc1);
        } else {
            acc0 = fmaf(w0, q8_0_dot_vdr4_saddr(vx_exp, vy_e0, x_d_off, x_q_off, y_d_off, y_q_off), acc0);
        }
    }

#pragma unroll 1
    for (uint32_t e1 = 0; e1 < n_expert_used; ++e1) {
        if (matched1 & (1u << e1)) continue;
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids1[e1]);
        if (expert_id < 0) continue;
        float w1 = weights[w1_base + e1];
        if (expert_scale != nullptr) w1 *= expert_scale[w1_base + e1];
        const uint32_t ey1 = (nchannels_y == 1) ? 0u : e1;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e1  = (const char *) (vy1_base + (size_t) ey1 * stride_channel_y);
        acc1 = fmaf(w1, q8_0_dot_vdr4_saddr(vx_exp, vy_e1, x_d_off, x_q_off, y_d_off, y_q_off), acc1);
    }

    float acc_pair[2] = { acc0, acc1 };
    warp_reduce_sum_interleaved<32, 2>(acc_pair);
    if (sub_lane == 0) {
        dst[(size_t) t_base       * nrows_x + row] = acc_pair[0];
        dst[(size_t) (t_base + 1) * nrows_x + row] = acc_pair[1];
    }
}

static bool ggml_hip_moe_q8_fast_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_MOE_Q8_FAST");
        return !(e != nullptr && atoi(e) == 0);
    }();
    return on;
}

#endif // defined(GGML_USE_HIP)

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = mmvq_has_fusion(fusion);

    const auto launch = [&](auto kernel, auto * dst_d) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst_d, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    };

    switch (type_dst) {
        case GGML_TYPE_F32:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_F32>, (float *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_F32>, (float *) dst);
            }
            break;
        case GGML_TYPE_BF16:
            if (has_fusion) {
                launch(mul_mat_vec_q_moe<type, rows_per_block, true,  GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            } else {
                launch(mul_mat_vec_q_moe<type, rows_per_block, false, GGML_TYPE_BF16>, (nv_bfloat16 *) dst);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// The small_k and halve_iters flags of the ncols_dst == 1 kernel, halve_iters not yet masked by can_halve_iters.
template <ggml_type type>
static std::pair<bool, bool> mmvq_flags_ncols_dst_1(const int cc, const mmvq_parameter_table_id table_id, const int warp_size, const int ncols_x,
        const bool has_ids) {
    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&] {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration.
        const int  nwarps = calc_nwarps(type, 1, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x <= nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if (std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end() ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    const bool small_k = should_use_small_k();
    return {small_k, !small_k && should_halve_iters()};
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;


#if defined(GGML_USE_HIP)
    if constexpr (type == GGML_TYPE_Q6_K) {
        if (has_ids && ncols_dst >= 1 && ncols_dst <= 8 && nsamples_dst == 1 && warp_size == 64 && type_dst == GGML_TYPE_F32 &&
                fusion.gate != nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                fusion.shared_up == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr &&
                fusion.glu_op == GGML_GLU_OP_SWIGLU) {
            if (ggml_hip_launch_q6_K_moe_gate_up_dedup(
                    vx, fusion.gate, vy, ids, (float *) dst,
                    ncols_x, nrows_x, nchannels_y_fd, nchannels_dst, ncols_dst,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, ids_stride, stream)) {
                return;
            }
        }
        if (has_ids && ncols_dst == 1 && nsamples_dst == 1 && warp_size == 64 && type_dst == GGML_TYPE_F32 &&
                fusion.gate != nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                fusion.shared_up == nullptr && fusion.x_scale == nullptr && fusion.gate_scale == nullptr &&
                fusion.glu_op == GGML_GLU_OP_SWIGLU) {
            constexpr int nwarps_y = 4;
            const dim3 bdims(64, nwarps_y, 1);
            const dim3 gdims((nrows_x + nwarps_y - 1) / nwarps_y, nchannels_dst, 1);
            mul_mat_vec_q6_K_moe_gate_up_wave64<nwarps_y><<<gdims, bdims, 0, stream>>>(
                vx, fusion.gate, (const block_q8_1 *) vy, ids, (float *) dst,
                ncols_x, nrows_x, nchannels_y_fd,
                stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, ids_stride);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (has_ids && nsamples_dst == 1 && warp_size == 64 && type_dst == GGML_TYPE_F32 &&
                fusion.gate == nullptr && fusion.x_bias == nullptr && fusion.x_scale == nullptr &&
                ggml_hip_is_q6k_soa(vx)) {
            if (ggml_hip_launch_q6_K_moe_unfused_soa(
                    vx, vy, ids, (float *) dst,
                    ncols_x, nrows_x, nchannels_y_fd, nchannels_dst, ncols_dst,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, ids_stride, stream)) {
                return;
            }
        }
    }
    if constexpr (type == GGML_TYPE_Q8_0) {
        if (!has_ids && try_launch_q8_0_gcn_saddr_wave64(
                vx, vy, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_x, nchannels_y, nchannels_dst, nsamples_x, nsamples_dst,
                cc, warp_size, stream)) {
            return;
        }
        if (has_ids && ggml_hip_moe_q8_fast_enabled() &&
                ncols_x == 2048 && ncols_dst >= 1 && ncols_dst <= 8 && nsamples_dst == 1 &&
                warp_size == 64 && type_dst == GGML_TYPE_F32 &&
                fusion.gate != nullptr && fusion.x_bias == nullptr && fusion.gate_bias == nullptr &&
                fusion.x_scale == nullptr && fusion.gate_scale == nullptr &&
                fusion.glu_op == GGML_GLU_OP_SWIGLU &&
                (fusion.shared_up == nullptr || (fusion.shared_gate != nullptr && fusion.shared_dst != nullptr))) {
            constexpr int nwarps_y = 2;
            const bool has_shared = (fusion.shared_up != nullptr);
            const dim3 bdims(64, nwarps_y, 1);
            const dim3 gdims((nrows_x + nwarps_y - 1) / nwarps_y, nchannels_dst + (has_shared ? 1u : 0u), ncols_dst);
            mul_mat_vec_q8_0_moe_gate_up_k2048_wave64<nwarps_y><<<gdims, bdims, 0, stream>>>(
                vx, fusion.gate, fusion.shared_up, fusion.shared_gate,
                (const block_q8_1 *) vy, ids, (float *) dst, (float *) fusion.shared_dst,
                nrows_x, nchannels_y_fd, nchannels_dst, ncols_dst,
                stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
                stride_channel_dst, stride_col_dst, fusion.shared_stride_col_dst, ids_stride);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
#endif
    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    const bool has_fusion = mmvq_has_fusion(fusion);
    GGML_ASSERT((ncols_dst == 1 || (type == GGML_TYPE_Q8_0 && ncols_dst <= 4) || !has_fusion) && "fusion only supported for ncols_dst=1");

    // Avoid compiling a second GB10 kernel for types whose block width does not change.
    static constexpr bool can_halve_iters =
        calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10, false, true) != calc_nwarps(type, 1, MMVQ_PARAMETERS_GB10);
    const auto flags = ncols_dst == 1 ? mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, has_ids) : std::pair<bool, bool>{};
    const bool small_k     = flags.first;
    const bool halve_iters = can_halve_iters && flags.second;

    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb    = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const bool shared_expert = ncols_dst == 1 && fusion.shared_up != nullptr;
    const dim3 block_nums((int64_t(nrows_x) + rpb - 1) / rpb, nchannels_dst + shared_expert, nsamples_dst);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);

    const auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
            vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    };

    if (ncols_dst == 1) {
        const auto launch_single = [&](auto fusion_tag) {
            constexpr bool fused = decltype(fusion_tag)::value;
            if (small_k) {
                launch(mul_mat_vec_q<type, 1, fused, true>);
            } else if (halve_iters) {
                launch(mul_mat_vec_q<type, 1, fused, false, can_halve_iters>);
            } else {
                launch(mul_mat_vec_q<type, 1, fused>);
            }
        };
        if (has_fusion) {
            launch_single(std::true_type{});
        } else {
            launch_single(std::false_type{});
        }
        return;
    }

    if constexpr (type == GGML_TYPE_Q8_0) {
        if (has_fusion) {
            switch (ncols_dst) {
                case 2: launch(mul_mat_vec_q<type, 2, true>); return;
                case 3: launch(mul_mat_vec_q<type, 3, true>); return;
                case 4: launch(mul_mat_vec_q<type, 4, true>); return;
                default: GGML_ABORT("fatal error");
            }
        }
    }

    switch (ncols_dst) {
        case 2: launch(mul_mat_vec_q<type, 2, false>); break;
        case 3: launch(mul_mat_vec_q<type, 3, false>); break;
        case 4: launch(mul_mat_vec_q<type, 4, false>); break;
        case 5: launch(mul_mat_vec_q<type, 5, false>); break;
        case 6: launch(mul_mat_vec_q<type, 6, false>); break;
        case 7: launch(mul_mat_vec_q<type, 7, false>); break;
        case 8: launch(mul_mat_vec_q<type, 8, false>); break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}


// Zero-idle-thread wave64 Q8_0 kernel for K=256 (32 lanes/row = 2 rows/wave) and K=512 (64 lanes/row = 1 row/wave).
// Eliminates LDS, __syncthreads, and idle threads on small-K projections (e.g. hc_*_up, ffn_down_shexp).
template <int ncols_dst, int nwarps_y>
__launch_bounds__(64 * nwarps_y, 2)
static __global__ void mul_mat_vec_q8_0_small_k256_coalesced_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_col_dst,
        const uint32_t total_cols = ncols_dst) {
    const uint32_t col0 = blockIdx.y * (uint32_t) ncols_dst;
#if defined(__gfx900__) || defined(__gfx906__)
    // Vega 10 VDR=4 (16B global_load_dwordx4): 16 lanes/row (8 blocks x 2 lanes/block) = 4 rows/wave!
    // ITERS=2 -> 32 rows/block, SADDR + uint32_t row offsets, 2-row prefetched, single interleaved width=16 DPP (0 s_nop, 0 ds_swizzle!).
    constexpr int ITERS = 2;
    constexpr int ROWS_PER_BLOCK = nwarps_y * ITERS * 4; // 32

    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y;
    const int sub_id   = lane >> 4;   // 0..3
    const int sub_lane = lane & 15;   // 0..15
    const uint32_t blk  = (uint32_t) (sub_lane >> 1);  // 0..7
    const uint32_t hoff = (uint32_t) (sub_lane & 1) << 4; // 0 or 16 bytes
    const uint32_t block_row0 = blockIdx.x * ROWS_PER_BLOCK;
    const uint32_t row_stride_bytes = stride_row_x * (uint32_t) sizeof(block_q8_0);
    const char * base_x = reinterpret_cast<const char *>(vx) + (size_t) block_row0 * row_stride_bytes;

    int4 u_arr[ncols_dst];
    float d8_arr[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const uint32_t cj = (col0 + (uint32_t) j < total_cols) ? (col0 + (uint32_t) j) : (total_cols - 1u);
        const char * py = reinterpret_cast<const char *>(vy + (size_t) cj * stride_col_y) + blk * (uint32_t) sizeof(block_q8_1);
        u_arr[j]  = *reinterpret_cast<const int4 *>(py + 4u + hoff);
        d8_arr[j] = __half2float(*reinterpret_cast<const __half *>(py));
    }

    int4 v_arr[ITERS];
    uint16_t dx_arr[ITERS];
    const uint32_t off_xd = blk * (uint32_t) sizeof(block_q8_0);
    const uint32_t off_xq = off_xd + 2u + hoff;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const uint32_t local_row = (uint32_t) ((wid * ITERS + it) * 4 + sub_id);
        const uint32_t eff_lr    = (block_row0 + local_row < nrows_x) ? local_row : 0u;
        const uint32_t roff      = eff_lr * row_stride_bytes;
        v_arr[it]  = *reinterpret_cast<const int4 *>(base_x + roff + off_xq);
        dx_arr[it] = *reinterpret_cast<const uint16_t *>(base_x + roff + off_xd);
    }

    float acc[ITERS][ncols_dst];
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const float d0 = __half2float(*reinterpret_cast<const __half *>(&dx_arr[it]));
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            int sumi = ggml_cuda_dp4a(v_arr[it].x, u_arr[j].x, 0);
            sumi     = ggml_cuda_dp4a(v_arr[it].y, u_arr[j].y, sumi);
            sumi     = ggml_cuda_dp4a(v_arr[it].z, u_arr[j].z, sumi);
            sumi     = ggml_cuda_dp4a(v_arr[it].w, u_arr[j].w, sumi);
            acc[it][j] = (float) sumi * (d0 * d8_arr[j]);
        }
    }

    warp_reduce_sum_interleaved<16, ITERS * ncols_dst>(&acc[0][0]);

    __shared__ float smem[ncols_dst][ROWS_PER_BLOCK];
    if (sub_lane == 0) {
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int local_row = (wid * ITERS + it) * 4 + sub_id;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                smem[j][local_row] = acc[it][j];
            }
        }
    }

    __syncthreads();

    if (wid == 0 && lane < ROWS_PER_BLOCK) {
        const uint32_t row = block_row0 + (uint32_t) lane;
        if (row < nrows_x) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (col0 + (uint32_t) j < total_cols) {
                    dst[(size_t) (col0 + (uint32_t) j) * stride_col_dst + row] = smem[j][lane];
                }
            }
        }
    }
#else
    constexpr int ITERS = 4;
    constexpr int ROWS_PER_BLOCK = nwarps_y * ITERS * 2; // 32

    const int lane     = threadIdx.x;
    const int wid      = threadIdx.y;
    const int sub_id   = lane >> 5;   // 0 or 1
    const int sub_lane = lane & 31;   // 0..31
    const int kbx      = sub_lane >> 2;
    const int kqs      = 2 * (sub_lane & 3);
    const uint32_t block_row0 = blockIdx.x * ROWS_PER_BLOCK;

    int u0_arr[ncols_dst];
    int u1_arr[ncols_dst];
    float d8_arr[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const uint32_t cj = (col0 + (uint32_t) j < total_cols) ? (col0 + (uint32_t) j) : (total_cols - 1u);
        const block_q8_1 * by = &vy[(size_t) cj * stride_col_y + kbx];
        u0_arr[j] = get_int_b4(by->qs, kqs + 0);
        u1_arr[j] = get_int_b4(by->qs, kqs + 1);
        d8_arr[j] = __low2float(by->ds);
    }

    __shared__ float smem[ncols_dst][ROWS_PER_BLOCK];

#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int local_row = (wid * ITERS + it) * 2 + sub_id;
        const uint32_t row  = block_row0 + local_row;
        if (row < nrows_x) {
            const block_q8_0 * bx = reinterpret_cast<const block_q8_0 *>(vx) + (size_t) row * stride_row_x + kbx;
            const int v0 = get_int_b2(bx->qs, kqs + 0);
            const int v1 = get_int_b2(bx->qs, kqs + 1);
            const float d0 = __half2float(bx->d);

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                int sumi = ggml_cuda_dp4a(v0, u0_arr[j], 0);
                sumi     = ggml_cuda_dp4a(v1, u1_arr[j], sumi);
                float sum = (float) sumi * (d0 * d8_arr[j]);
                sum = warp_reduce_sum<32>(sum);
                if (sub_lane == 0) {
                    smem[j][local_row] = sum;
                }
            }
        }
    }

    __syncthreads();

    if (wid == 0 && lane < ROWS_PER_BLOCK) {
        const uint32_t row = block_row0 + lane;
        if (row < nrows_x) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (col0 + (uint32_t) j < total_cols) {
                    dst[(size_t) (col0 + (uint32_t) j) * stride_col_dst + row] = smem[j][lane];
                }
            }
        }
    }
#endif
}

static bool try_launch_q8_0_small_k_wave64(
        const void * vx, const void * vy, void * dst,
        int64_t ne00, int64_t ne01, int64_t ncols_dst,
        int64_t stride_row_x, int64_t stride_col_y, int64_t stride_col_dst,
        int warp_size, cudaStream_t stream) {
    if (warp_size != 64 || ne00 != 256 || ncols_dst < 1 || ncols_dst > 8) {
        return false;
    }
    constexpr int nwarps_y = 4;
    constexpr int rows_per_block = nwarps_y * 4 * 2; // 32
    const dim3 block_dims(64, nwarps_y, 1);
    static const bool opt_n6 = []() {
        const char * e = getenv("GGML_HIP_N6_DENSE_OPT");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    const uint32_t ny_chunks = (ncols_dst <= (opt_n6 ? 6 : 4)) ? 1u : 2u;
    const dim3 grid_dims((ne01 + rows_per_block - 1) / rows_per_block, ny_chunks, 1);
    switch (ncols_dst) {
        case 1: mul_mat_vec_q8_0_small_k256_coalesced_wave64<1, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ne01, stride_row_x, stride_col_y, stride_col_dst, (uint32_t) ncols_dst); break;
        case 2: mul_mat_vec_q8_0_small_k256_coalesced_wave64<2, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ne01, stride_row_x, stride_col_y, stride_col_dst, (uint32_t) ncols_dst); break;
        case 3: mul_mat_vec_q8_0_small_k256_coalesced_wave64<3, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ne01, stride_row_x, stride_col_y, stride_col_dst, (uint32_t) ncols_dst); break;
        case 5:
            if (opt_n6) mul_mat_vec_q8_0_small_k256_coalesced_wave64<5, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ne01, stride_row_x, stride_col_y, stride_col_dst, (uint32_t) ncols_dst);
            else        mul_mat_vec_q8_0_small_k256_coalesced_wave64<3, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ne01, stride_row_x, stride_col_y, stride_col_dst, (uint32_t) ncols_dst);
            break;
        case 6:
            if (opt_n6) mul_mat_vec_q8_0_small_k256_coalesced_wave64<6, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ne01, stride_row_x, stride_col_y, stride_col_dst, (uint32_t) ncols_dst);
            else        mul_mat_vec_q8_0_small_k256_coalesced_wave64<3, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ne01, stride_row_x, stride_col_y, stride_col_dst, (uint32_t) ncols_dst);
            break;
        case 4:
        case 7:
        case 8: mul_mat_vec_q8_0_small_k256_coalesced_wave64<4, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(vx, (const block_q8_1 *) vy, (float *) dst, ne01, stride_row_x, stride_col_y, stride_col_dst, (uint32_t) ncols_dst); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#if defined(GGML_USE_HIP)
// Strike D1: Fused silu(y_f32) -> LDS Q8_1 + Q8_0 K=256 MMVQ (eliminates all 81 silu_f32_q8_1_kernel launches/step!).
// Uses VOP3P v_pk_mad_i16 for ncols_dst >= 3, SADDR + uint32_t offsets, 0 B spills.
template <int ncols_dst, int nwarps_y>
__launch_bounds__(64 * nwarps_y, 2)
static __global__ void mul_mat_vec_q8_0_small_k256_silu_wave64(
        const void * __restrict__ vx,
        const float * __restrict__ y_f32,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y_f32,
        const uint32_t stride_col_dst,
        const uint32_t total_cols = ncols_dst) {
    const uint32_t col0 = blockIdx.y * (uint32_t) ncols_dst;
    constexpr int ITERS = 2;
    constexpr int ROWS_PER_BLOCK = nwarps_y * ITERS * 4; // 32

    const int lane     = threadIdx.x;                  // 0..63
    const int wid      = threadIdx.y;                  // 0..3
    const int tid      = (wid << 6) + lane;            // 0..255 (1 thread per K element!)
    const int qblk     = tid >> 5;                     // 0..7
    const int qlane    = tid & 31;                     // 0..31

    __shared__ __align__(16) int8_t s_yq[ncols_dst][256];
    __shared__ float s_yd[ncols_dst][8];

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const uint32_t cj = (col0 + (uint32_t) j < total_cols) ? (col0 + (uint32_t) j) : (total_cols - 1u);
        const float x = y_f32[(size_t) cj * stride_col_y_f32 + (uint32_t) tid];
#if defined(__gfx900__)
        const float val = x * __builtin_amdgcn_rcpf(1.0f + __expf(-x));
#else
        const float val = x / (1.0f + __expf(-x));
#endif
        const float amax = warp_reduce_max<32>(fabsf(val));
#if defined(__gfx900__)
        const float d     = amax * (1.0f / 127.0f);
        const float d_inv = (amax == 0.0f) ? 0.0f : 127.0f * __builtin_amdgcn_rcpf(amax);
        const int8_t qi   = (int8_t) rintf(val * d_inv);
#else
        const float d     = amax / 127.0f;
        const int8_t qi   = (amax == 0.0f) ? 0 : (int8_t) roundf(val / d);
#endif
        s_yq[j][tid] = qi;
        if (qlane == 0) {
            s_yd[j][qblk] = __half2float(__float2half(d));
        }
    }

    __syncthreads();

    const int sub_id   = lane >> 4;                    // 0..3
    const int sub_lane = lane & 15;                    // 0..15
    const uint32_t blk  = (uint32_t) (sub_lane >> 1);  // 0..7
    const uint32_t hoff = (uint32_t) (sub_lane & 1) << 4; // 0 or 16 bytes
    const uint32_t block_row0 = blockIdx.x * ROWS_PER_BLOCK;
    const uint32_t row_stride_bytes = stride_row_x * (uint32_t) sizeof(block_q8_0);
    const char * base_x = reinterpret_cast<const char *>(vx) + (size_t) block_row0 * row_stride_bytes;

    int4 u_arr[ncols_dst];
    float d8_arr[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        u_arr[j]  = reinterpret_cast<const int4 *>(s_yq[j])[sub_lane];
        d8_arr[j] = s_yd[j][blk];
    }

    int4 v_arr[ITERS];
    uint16_t dx_arr[ITERS];
    const uint32_t off_xd = blk * (uint32_t) sizeof(block_q8_0);
    const uint32_t off_xq = off_xd + 2u + hoff;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const uint32_t local_row = (uint32_t) ((wid * ITERS + it) * 4 + sub_id);
        const uint32_t eff_lr    = (block_row0 + local_row < nrows_x) ? local_row : 0u;
        const uint32_t roff      = eff_lr * row_stride_bytes;
        v_arr[it]  = *reinterpret_cast<const int4 *>(base_x + roff + off_xq);
        dx_arr[it] = *reinterpret_cast<const uint16_t *>(base_x + roff + off_xd);
    }

    float acc[ITERS][ncols_dst];
#if defined(__gfx900__)
    if constexpr (ncols_dst >= 3) {
        int acci[ITERS][ncols_dst];
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                acci[it][j] = 0;
            }
        }
        auto do_w = [&](auto get_w) {
            uint32_t xe[ITERS], xo[ITERS], ye[ncols_dst], yo[ncols_dst];
#pragma unroll
            for (int it = 0; it < ITERS; ++it) {
                q8_unpack_i8x4_to_i16x2((uint32_t) get_w(v_arr[it]), xe[it], xo[it]);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                q8_unpack_i8x4_to_i16x2((uint32_t) get_w(u_arr[j]), ye[j], yo[j]);
            }
#pragma unroll
            for (int it = 0; it < ITERS; ++it) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    acci[it][j] = q8_dot_vpk_acc(xe[it], xo[it], ye[j], yo[j], acci[it][j]);
                }
            }
        };
        do_w([](const int4 & v) { return v.x; });
        do_w([](const int4 & v) { return v.y; });
        do_w([](const int4 & v) { return v.z; });
        do_w([](const int4 & v) { return v.w; });
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const float d0 = __half2float(*reinterpret_cast<const __half *>(&dx_arr[it]));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                acc[it][j] = (float) acci[it][j] * (d0 * d8_arr[j]);
            }
        }
    } else
#endif
    {
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const float d0 = __half2float(*reinterpret_cast<const __half *>(&dx_arr[it]));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                int sumi = ggml_cuda_dp4a(v_arr[it].x, u_arr[j].x, 0);
                sumi     = ggml_cuda_dp4a(v_arr[it].y, u_arr[j].y, sumi);
                sumi     = ggml_cuda_dp4a(v_arr[it].z, u_arr[j].z, sumi);
                sumi     = ggml_cuda_dp4a(v_arr[it].w, u_arr[j].w, sumi);
                acc[it][j] = (float) sumi * (d0 * d8_arr[j]);
            }
        }
    }

    warp_reduce_sum_interleaved<16, ITERS * ncols_dst>(&acc[0][0]);

    __shared__ float smem[ncols_dst][ROWS_PER_BLOCK];
    if (sub_lane == 0) {
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int local_row = (wid * ITERS + it) * 4 + sub_id;
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                smem[j][local_row] = acc[it][j];
            }
        }
    }

    __syncthreads();

    if (wid == 0 && lane < ROWS_PER_BLOCK) {
        const uint32_t row = block_row0 + (uint32_t) lane;
        if (row < nrows_x) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                if (col0 + (uint32_t) j < total_cols) {
                    dst[(size_t) (col0 + (uint32_t) j) * stride_col_dst + row] = smem[j][lane];
                }
            }
        }
    }
}

bool ggml_cuda_mul_mat_vec_q8_0_small_k256_silu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * silu_src, ggml_tensor * dst) {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_Q8_SMALL_K256_SILU_FUSE");
        return !(e != nullptr && atoi(e) == 0);
    }();
    if (!enabled) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_GCN(cc) || warp_size != 64) {
        return false;
    }
    const int64_t ne00      = src0->ne[0];
    const int64_t ne01      = src0->ne[1];
    const int64_t ncols_dst = silu_src->ne[1];
    if (ne00 != 256 || ncols_dst < 1 || ncols_dst > 8 ||
            src0->type != GGML_TYPE_Q8_0 || silu_src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            silu_src->nb[0] != sizeof(float) || (silu_src->nb[1] % sizeof(float)) != 0) {
        return false;
    }

    constexpr int nwarps_y = 4;
    constexpr int rows_per_block = nwarps_y * 4 * 2; // 32
    const dim3 block_dims(64, nwarps_y, 1);
    const uint32_t ny_chunks = (ncols_dst <= 6) ? 1u : 2u;
    const dim3 grid_dims((ne01 + rows_per_block - 1) / rows_per_block, ny_chunks, 1);
    const uint32_t stride_row_x     = (uint32_t) (src0->nb[1] / ggml_type_size(GGML_TYPE_Q8_0));
    const uint32_t stride_col_y_f32 = (uint32_t) (silu_src->nb[1] / sizeof(float));
    const uint32_t stride_col_dst   = (uint32_t) (dst->nb[1] / sizeof(float));
    cudaStream_t stream = ctx.stream();

    switch (ncols_dst) {
        case 1: mul_mat_vec_q8_0_small_k256_silu_wave64<1, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(src0->data, (const float *) silu_src->data, (float *) dst->data, ne01, stride_row_x, stride_col_y_f32, stride_col_dst, (uint32_t) ncols_dst); break;
        case 2: mul_mat_vec_q8_0_small_k256_silu_wave64<2, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(src0->data, (const float *) silu_src->data, (float *) dst->data, ne01, stride_row_x, stride_col_y_f32, stride_col_dst, (uint32_t) ncols_dst); break;
        case 3: mul_mat_vec_q8_0_small_k256_silu_wave64<3, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(src0->data, (const float *) silu_src->data, (float *) dst->data, ne01, stride_row_x, stride_col_y_f32, stride_col_dst, (uint32_t) ncols_dst); break;
        case 5: mul_mat_vec_q8_0_small_k256_silu_wave64<5, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(src0->data, (const float *) silu_src->data, (float *) dst->data, ne01, stride_row_x, stride_col_y_f32, stride_col_dst, (uint32_t) ncols_dst); break;
        case 6: mul_mat_vec_q8_0_small_k256_silu_wave64<6, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(src0->data, (const float *) silu_src->data, (float *) dst->data, ne01, stride_row_x, stride_col_y_f32, stride_col_dst, (uint32_t) ncols_dst); break;
        case 4:
        case 7:
        case 8: mul_mat_vec_q8_0_small_k256_silu_wave64<4, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(src0->data, (const float *) silu_src->data, (float *) dst->data, ne01, stride_row_x, stride_col_y_f32, stride_col_dst, (uint32_t) ncols_dst); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#else
bool ggml_cuda_mul_mat_vec_q8_0_small_k256_silu(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * silu_src, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, silu_src, dst);
    return false;
}
#endif


#if defined(GGML_USE_HIP)
template <int nwarps_y>
__launch_bounds__(64 * nwarps_y, 2)
static __global__ void mul_mat_vec_q6_K_moe_down_fused_k512_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t n_expert_used,
        const uint32_t nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t ids_stride) {
    const uint32_t token = blockIdx.y;
    const int lane = threadIdx.x;
    const int sub_id = lane >> 5;       // 0 or 1 -> 2 rows per wave64!
    const int sub_lane = lane & 31;     // 0..31 -> covers all 2 Q6_K blocks (K=512) with 0 idle lanes!
    const uint32_t row = (blockIdx.x * nwarps_y + threadIdx.y) * 2 + sub_id;
    if (row >= nrows_x) {
        return;
    }

    const int kbx = sub_lane >> 4;      // 0 or 1
    const int kqs = 2 * (sub_lane & 15);
    const int kby = kbx * (QK_K / QK8_1);

    float acc = 0.0f;
    for (uint32_t e = 0; e < n_expert_used; ++e) {
        const int32_t expert_id = ids[token * ids_stride + e];
        if (expert_id < 0) {
            continue;
        }
        float w = weights[token * n_expert_used + e];
        if (expert_scale != nullptr) {
            w *= expert_scale[token * n_expert_used + e];
        }
        const uint32_t ey = (nchannels_y == 1) ? 0 : e;
        const block_q8_1 * ye = vy + (size_t) token * stride_col_y + (size_t) ey * stride_channel_y + kby;
        const int kbx_idx = (int)((size_t) expert_id * stride_channel_x + (size_t) row * stride_row_x) + kbx;
        acc += w * vec_dot_q6_K_q8_1(vx, ye, kbx_idx, kqs);
    }

    acc = warp_reduce_sum<32>(acc);
    if (sub_lane == 0) {
        dst[(size_t) token * nrows_x + row] = acc;
    }
}
#endif // defined(GGML_USE_HIP)


#if defined(GGML_USE_HIP)
struct ggml_hip_q8_multi_desc {
    const void * vx[3];
    float *      dst[3];
    uint32_t     m_end[3];
    uint32_t     m_off[3];
    uint32_t     stride_row_x[3];
    uint32_t     stride_col_dst[3];
};

// Multi-matrix Q8_0 SADDR wave64 MMVQ (fuses 2 or 3 adjacent Q8_0 MUL_MATs sharing src1:
// e.g. qkvz+beta_alpha on 30 GDN layers and Q+K+V on 10 QSA + 1 MTP layer -> -50..-54 launches/step, 100% bit-exact!).
template <int ncols_dst, int rpb, int n_mat>
__launch_bounds__(128, 4)
static __global__ void mul_mat_vec_q8_0_gcn_saddr_multi_wave64(
        const ggml_hip_q8_multi_desc desc,
        const block_q8_1 * __restrict__ vy,
        const uint32_t ncols_x,
        const uint32_t total_rows,
        const uint32_t stride_col_y) {
    const uint32_t g_row0 = blockIdx.x * rpb;
    if (g_row0 >= total_rows) {
        return;
    }

    int mat = 0;
    if (g_row0 >= desc.m_end[0]) {
        mat = (n_mat == 3 && g_row0 >= desc.m_end[1]) ? 2 : 1;
    }
    const uint32_t row0           = g_row0 - desc.m_off[mat];
    const uint32_t stride_row_x   = desc.stride_row_x[mat];
    const uint32_t stride_col_dst = desc.stride_col_dst[mat];
    const uint32_t blocks_per_row = ncols_x / QK8_0;
    const size_t   row_stride_b   = (size_t) stride_row_x * sizeof(block_q8_0);

    const int tid  = threadIdx.x; // 0..127 (2 wave64s)
    const int wid  = tid >> 6;    // 0 or 1
    const int lane = tid & 63;    // 0..63
    const uint32_t blk0 = (uint32_t) (wid * 16 + (lane >> 2)); // 0..31
    const uint32_t qoff = (uint32_t) ((lane & 3) * 8);         // 0, 8, 16, 24

    const char * base_x[rpb];
    base_x[0] = reinterpret_cast<const char *>(desc.vx[mat]) + (size_t) row0 * row_stride_b;
    if constexpr (rpb == 2) {
        base_x[1] = base_x[0] + row_stride_b;
    }

    const char * base_y[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        base_y[j] = reinterpret_cast<const char *>(vy + (size_t) j * stride_col_y);
    }

    float tmp[ncols_dst][rpb];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] = 0.0f;
        }
    }

    uint32_t off_xd = blk0 * (uint32_t) sizeof(block_q8_0);
    uint32_t off_xq = off_xd + 2u + qoff;
    uint32_t off_yd = blk0 * (uint32_t) sizeof(block_q8_1);
    uint32_t off_yq = off_yd + 4u + qoff;

    for (uint32_t kbx = blk0; kbx < blocks_per_row; kbx += 32u) {
        int2 vx_q[rpb];
        uint16_t vx_d[rpb];
        int2 vy_q[ncols_dst];
        uint16_t vy_d[ncols_dst];

#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            vx_q[i] = *reinterpret_cast<const int2 *>(base_x[i] + off_xq);
            vx_d[i] = *reinterpret_cast<const uint16_t *>(base_x[i] + off_xd);
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            vy_q[j] = *reinterpret_cast<const int2 *>(base_y[j] + off_yq);
            vy_d[j] = *reinterpret_cast<const uint16_t *>(base_y[j] + off_yd);
        }

        off_xd += 32u * (uint32_t) sizeof(block_q8_0);
        off_xq += 32u * (uint32_t) sizeof(block_q8_0);
        off_yd += 32u * (uint32_t) sizeof(block_q8_1);
        off_yq += 32u * (uint32_t) sizeof(block_q8_1);

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float d8 = __half2float(*reinterpret_cast<const __half *>(&vy_d[j]));
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                int s = ggml_cuda_dp4a(vx_q[i].x, vy_q[j].x, 0);
                s     = ggml_cuda_dp4a(vx_q[i].y, vy_q[j].y, s);
                const float d0 = __half2float(*reinterpret_cast<const __half *>(&vx_d[i]));
                tmp[j][i] = fmaf(d0 * d8, (float) s, tmp[j][i]);
            }
        }
    }

    __shared__ float smem[ncols_dst][rpb][64];
    if (wid == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                smem[j][i][lane] = tmp[j][i];
            }
        }
        __syncthreads();
        return;
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] += smem[j][i][lane];
        }
    }

    warp_reduce_sum_interleaved<64, ncols_dst * rpb>(&tmp[0][0]);

    float * dst_m = desc.dst[mat];
#pragma unroll
    for (int i = 0; i < rpb; ++i) {
        if (lane == i) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                dst_m[(size_t) j * stride_col_dst + row0 + (uint32_t) i] = tmp[j][i];
            }
        }
    }
}

// Strike D2A: VOP3P int4 multi-MAT kernel for N=3..4 (replaces int2 emulated dp4a in saddr_multi_wave64!).
template <int ncols_dst, int rpb, int n_mat>
__launch_bounds__(128, 2)
static __global__ void mul_mat_vec_q8_0_gcn_vpk_i4_multi_wave64(
        const ggml_hip_q8_multi_desc desc,
        const block_q8_1 * __restrict__ vy,
        const uint32_t ncols_x,
        const uint32_t total_rows,
        const uint32_t stride_col_y) {
    const uint32_t g_row0 = blockIdx.x * rpb;
    if (g_row0 >= total_rows) {
        return;
    }

    int mat = 0;
    if (g_row0 >= desc.m_end[0]) {
        mat = (n_mat == 3 && g_row0 >= desc.m_end[1]) ? 2 : 1;
    }
    const uint32_t row0           = g_row0 - desc.m_off[mat];
    const uint32_t stride_row_x   = desc.stride_row_x[mat];
    const uint32_t stride_col_dst = desc.stride_col_dst[mat];
    const uint32_t blocks_per_row = ncols_x >> 5;
    const size_t   row_bytes      = (size_t) stride_row_x * sizeof(block_q8_0);

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 6;    // 0 or 1
    const int lane = tid & 63;    // 0..63
    const uint32_t blk0 = (uint32_t) tid >> 1;
    const uint32_t qoff = (uint32_t) (tid & 1) << 4;

    const char * base_x[rpb];
    base_x[0] = reinterpret_cast<const char *>(desc.vx[mat]) + (size_t) row0 * row_bytes;
    if constexpr (rpb == 2) {
        base_x[1] = base_x[0] + row_bytes;
    }

    const char * base_y[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        base_y[j] = reinterpret_cast<const char *>(vy + (size_t) j * stride_col_y);
    }

    float tmp[ncols_dst][rpb];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] = 0.0f;
        }
    }

    uint32_t off_xd = blk0 * (uint32_t) sizeof(block_q8_0);
    uint32_t off_xq = off_xd + 2u + qoff;
    uint32_t off_yd = blk0 * (uint32_t) sizeof(block_q8_1);
    uint32_t off_yq = off_yd + 4u + qoff;

    for (uint32_t kbx = blk0; kbx < blocks_per_row; kbx += 64u) {
        int4 vx_q[rpb];
        uint16_t vx_d[rpb];
        int4 vy_q[ncols_dst];
        uint16_t vy_d[ncols_dst];
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            vx_q[i] = *reinterpret_cast<const int4 *>(base_x[i] + off_xq);
            vx_d[i] = *reinterpret_cast<const uint16_t *>(base_x[i] + off_xd);
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            vy_q[j] = *reinterpret_cast<const int4 *>(base_y[j] + off_yq);
            vy_d[j] = *reinterpret_cast<const uint16_t *>(base_y[j] + off_yd);
        }

        off_xd += 64u * (uint32_t) sizeof(block_q8_0);
        off_xq += 64u * (uint32_t) sizeof(block_q8_0);
        off_yd += 64u * (uint32_t) sizeof(block_q8_1);
        off_yq += 64u * (uint32_t) sizeof(block_q8_1);

        int acc[ncols_dst][rpb];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                acc[j][i] = 0;
            }
        }
        auto do_word = [&](auto get_w) {
            uint32_t xe[rpb], xo[rpb], ye[ncols_dst], yo[ncols_dst];
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                q8_unpack_i8x4_to_i16x2((uint32_t) get_w(vx_q[i]), xe[i], xo[i]);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                q8_unpack_i8x4_to_i16x2((uint32_t) get_w(vy_q[j]), ye[j], yo[j]);
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rpb; ++i) {
                    acc[j][i] = q8_dot_vpk_acc(xe[i], xo[i], ye[j], yo[j], acc[j][i]);
                }
            }
        };
        do_word([](const int4 & v) { return v.x; });
        do_word([](const int4 & v) { return v.y; });
        do_word([](const int4 & v) { return v.z; });
        do_word([](const int4 & v) { return v.w; });

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float d8 = __half2float(*reinterpret_cast<const __half *>(&vy_d[j]));
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                const float d0 = __half2float(*reinterpret_cast<const __half *>(&vx_d[i]));
                tmp[j][i] = fmaf(d0 * d8, (float) acc[j][i], tmp[j][i]);
            }
        }
    }

    __shared__ float smem[ncols_dst][rpb][64];
    if (wid == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rpb; ++i) {
                smem[j][i][lane] = tmp[j][i];
            }
        }
        __syncthreads();
        return;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rpb; ++i) {
            tmp[j][i] += smem[j][i][lane];
        }
    }
    warp_reduce_sum_interleaved<64, ncols_dst * rpb>(&tmp[0][0]);

    float * dst_m = desc.dst[mat];
#pragma unroll
    for (int i = 0; i < rpb; ++i) {
        if (lane == i) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                dst_m[(size_t) j * stride_col_dst + row0 + (uint32_t) i] = tmp[j][i];
            }
        }
    }
}

// Strike D2B: VOP3P int4 rpb=2 paired-Y multi-MAT kernel for N=5..8 (eliminates 50 launches/step at -np 2 N=6!).
template <int ncols_dst, int n_mat>
__launch_bounds__(128, 2)
static __global__ void mul_mat_vec_q8_0_gcn_vpk_i4_rpb2_stream_y_multi_wave64(
        const ggml_hip_q8_multi_desc desc,
        const block_q8_1 * __restrict__ vy,
        const uint32_t ncols_x,
        const uint32_t total_rows,
        const uint32_t stride_col_y) {
    const uint32_t g_row0 = 2u * blockIdx.x;
    if (g_row0 >= total_rows) {
        return;
    }

    int mat = 0;
    if (g_row0 >= desc.m_end[0]) {
        mat = (n_mat == 3 && g_row0 >= desc.m_end[1]) ? 2 : 1;
    }
    const uint32_t row0           = g_row0 - desc.m_off[mat];
    const uint32_t stride_row_x   = desc.stride_row_x[mat];
    const uint32_t stride_col_dst = desc.stride_col_dst[mat];
    const uint32_t blocks_per_row = ncols_x >> 5;
    const size_t   row_bytes      = (size_t) stride_row_x * sizeof(block_q8_0);

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 6;    // 0 or 1
    const int lane = tid & 63;    // 0..63
    const uint32_t blk0 = (uint32_t) tid >> 1;
    const uint32_t qoff = (uint32_t) (tid & 1) << 4;

    const char * base_x0 = reinterpret_cast<const char *>(desc.vx[mat]) + (size_t) row0 * row_bytes;
    const char * base_x1 = base_x0 + row_bytes;
    const char * base_y0 = reinterpret_cast<const char *>(vy);
    const size_t col_y_bytes = (size_t) stride_col_y * sizeof(block_q8_1);

    float tmp[ncols_dst][2];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        tmp[j][0] = 0.0f;
        tmp[j][1] = 0.0f;
    }

    uint32_t off_xd = blk0 * (uint32_t) sizeof(block_q8_0);
    uint32_t off_xq = off_xd + 2u + qoff;
    uint32_t off_yd = blk0 * (uint32_t) sizeof(block_q8_1);
    uint32_t off_yq = off_yd + 4u + qoff;

    for (uint32_t kbx = blk0; kbx < blocks_per_row; kbx += 64u) {
        const int4 vx_q0     = *reinterpret_cast<const int4 *>(base_x0 + off_xq);
        const uint16_t vx_d0 = *reinterpret_cast<const uint16_t *>(base_x0 + off_xd);
        const int4 vx_q1     = *reinterpret_cast<const int4 *>(base_x1 + off_xq);
        const uint16_t vx_d1 = *reinterpret_cast<const uint16_t *>(base_x1 + off_xd);
        const float d0_0 = __half2float(*reinterpret_cast<const __half *>(&vx_d0));
        const float d0_1 = __half2float(*reinterpret_cast<const __half *>(&vx_d1));

#pragma unroll
        for (int jb = 0; jb < ncols_dst; jb += 2) {
            const char * py0 = base_y0 + (size_t) jb * col_y_bytes;
            const int4 vy_q0     = *reinterpret_cast<const int4 *>(py0 + off_yq);
            const uint16_t vy_d0 = *reinterpret_cast<const uint16_t *>(py0 + off_yd);
            if (jb + 1 < ncols_dst) {
                const char * py1 = py0 + col_y_bytes;
                const int4 vy_q1     = *reinterpret_cast<const int4 *>(py1 + off_yq);
                const uint16_t vy_d1 = *reinterpret_cast<const uint16_t *>(py1 + off_yd);
                int a00 = 0, a01 = 0, a10 = 0, a11 = 0;
                auto do_w = [&](uint32_t wx0, uint32_t wx1, uint32_t wy0, uint32_t wy1) {
                    uint32_t xe0, xo0, xe1, xo1, ye0, yo0, ye1, yo1;
                    q8_unpack_i8x4_to_i16x2(wx0, xe0, xo0);
                    q8_unpack_i8x4_to_i16x2(wx1, xe1, xo1);
                    q8_unpack_i8x4_to_i16x2(wy0, ye0, yo0);
                    q8_unpack_i8x4_to_i16x2(wy1, ye1, yo1);
                    a00 = q8_dot_vpk_acc(xe0, xo0, ye0, yo0, a00);
                    a01 = q8_dot_vpk_acc(xe1, xo1, ye0, yo0, a01);
                    a10 = q8_dot_vpk_acc(xe0, xo0, ye1, yo1, a10);
                    a11 = q8_dot_vpk_acc(xe1, xo1, ye1, yo1, a11);
                };
                do_w((uint32_t) vx_q0.x, (uint32_t) vx_q1.x, (uint32_t) vy_q0.x, (uint32_t) vy_q1.x);
                do_w((uint32_t) vx_q0.y, (uint32_t) vx_q1.y, (uint32_t) vy_q0.y, (uint32_t) vy_q1.y);
                do_w((uint32_t) vx_q0.z, (uint32_t) vx_q1.z, (uint32_t) vy_q0.z, (uint32_t) vy_q1.z);
                do_w((uint32_t) vx_q0.w, (uint32_t) vx_q1.w, (uint32_t) vy_q0.w, (uint32_t) vy_q1.w);
                const float d8_0 = __half2float(*reinterpret_cast<const __half *>(&vy_d0));
                const float d8_1 = __half2float(*reinterpret_cast<const __half *>(&vy_d1));
                tmp[jb + 0][0] = fmaf(d0_0 * d8_0, (float) a00, tmp[jb + 0][0]);
                tmp[jb + 0][1] = fmaf(d0_1 * d8_0, (float) a01, tmp[jb + 0][1]);
                tmp[jb + 1][0] = fmaf(d0_0 * d8_1, (float) a10, tmp[jb + 1][0]);
                tmp[jb + 1][1] = fmaf(d0_1 * d8_1, (float) a11, tmp[jb + 1][1]);
            } else {
                int a00 = 0, a01 = 0;
                auto do_w1 = [&](uint32_t wx0, uint32_t wx1, uint32_t wy0) {
                    uint32_t xe0, xo0, xe1, xo1, ye0, yo0;
                    q8_unpack_i8x4_to_i16x2(wx0, xe0, xo0);
                    q8_unpack_i8x4_to_i16x2(wx1, xe1, xo1);
                    q8_unpack_i8x4_to_i16x2(wy0, ye0, yo0);
                    a00 = q8_dot_vpk_acc(xe0, xo0, ye0, yo0, a00);
                    a01 = q8_dot_vpk_acc(xe1, xo1, ye0, yo0, a01);
                };
                do_w1((uint32_t) vx_q0.x, (uint32_t) vx_q1.x, (uint32_t) vy_q0.x);
                do_w1((uint32_t) vx_q0.y, (uint32_t) vx_q1.y, (uint32_t) vy_q0.y);
                do_w1((uint32_t) vx_q0.z, (uint32_t) vx_q1.z, (uint32_t) vy_q0.z);
                do_w1((uint32_t) vx_q0.w, (uint32_t) vx_q1.w, (uint32_t) vy_q0.w);
                const float d8_0 = __half2float(*reinterpret_cast<const __half *>(&vy_d0));
                tmp[jb][0] = fmaf(d0_0 * d8_0, (float) a00, tmp[jb][0]);
                tmp[jb][1] = fmaf(d0_1 * d8_0, (float) a01, tmp[jb][1]);
            }
        }

        off_xd += 64u * (uint32_t) sizeof(block_q8_0);
        off_xq += 64u * (uint32_t) sizeof(block_q8_0);
        off_yd += 64u * (uint32_t) sizeof(block_q8_1);
        off_yq += 64u * (uint32_t) sizeof(block_q8_1);
    }

    __shared__ float smem[ncols_dst][2][64];
    if (wid == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            smem[j][0][lane] = tmp[j][0];
            smem[j][1][lane] = tmp[j][1];
        }
        __syncthreads();
        return;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        tmp[j][0] += smem[j][0][lane];
        tmp[j][1] += smem[j][1][lane];
    }
    warp_reduce_sum_interleaved<64, ncols_dst * 2>(&tmp[0][0]);

    float * dst_m = desc.dst[mat];
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst_m[(size_t) j * stride_col_dst + row0] = tmp[j][0];
        }
    } else if (lane == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst_m[(size_t) j * stride_col_dst + row0 + 1u] = tmp[j][1];
        }
    }
}
#endif



#if defined(GGML_USE_HIP)
// Strike D4: 1-launch fused Q8_1(shexp_glu[512,N]) + ffn_down_shexp[512,2048] + sigmoid(dot(w_gate[2048], cur[2048,N])) * shexp + moe_out!
// Eliminates 40x quantize_q8_1 + 40x dead-lane saddr_wave64 + 40x fused_dot_sigmoid_mul_add = -80 launches/step across ALL modes!
// Uses rows_per_sub=1 (256 WGs) for N=1 and rows_per_sub=2 (128 WGs) for N=2..8 to halve redundant cur/shexp_glu L2 traffic (-10% to -37% kernel time!).
template <int ncols_dst, int rows_per_sub>
__launch_bounds__(256, 2)
static __global__ void mul_mat_vec_q8_0_k512_shexp_add_wave64(
        const void * __restrict__ vx_ptr,
        const float * __restrict__ y_f32,
        const float * __restrict__ w_gate,
        const float * __restrict__ cur_f32,
        const float * __restrict__ moe_out,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y_f32,
        const uint32_t stride_col_cur,
        const uint32_t stride_col_moe,
        const uint32_t stride_col_dst) {
    const int lane = threadIdx.x;          // 0..63
    const int wid  = threadIdx.y;          // 0..3
    const int tid  = (wid << 6) + lane;    // 0..255

    // Shared: Q8_1 of shexp_glu (512 B * N + 64 B * N) + 4-warp gate dot partials (16 B * N)
    __shared__ __align__(16) int8_t s_yq[ncols_dst][512];
    __shared__ float s_yd[ncols_dst][16];
    __shared__ float s_gdot[4][ncols_dst];

    // 1. Preload 2 float4s of w_gate (256 * 8 = 2048 floats, L2-hot!)
    const float4 wg0 = reinterpret_cast<const float4 *>(w_gate)[tid];
    const float4 wg1 = reinterpret_cast<const float4 *>(w_gate)[tid + 256];

    float gacc[ncols_dst];
    const int qblk  = tid >> 4; // 0..15 (16 blocks of 32 elems)
    const int qlane = tid & 15; // 0..15 (16 threads x 2 floats = 32 elems)

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        // 1a. Gate dot product (L2-hot cur)
        const float4 * c4 = reinterpret_cast<const float4 *>(cur_f32 + (size_t) j * stride_col_cur);
        const float4 c0 = c4[tid];
        const float4 c1 = c4[tid + 256];
        gacc[j] = wg0.x * c0.x + wg0.y * c0.y + wg0.z * c0.z + wg0.w * c0.w
                + wg1.x * c1.x + wg1.y * c1.y + wg1.z * c1.z + wg1.w * c1.w;

        // 1b. Inline Q8_1 quantization of shexp_glu[512] into LDS!
        const float2 y2 = reinterpret_cast<const float2 *>(y_f32 + (size_t) j * stride_col_y_f32)[tid];
        const float amax = warp_reduce_max<16>(fmaxf(fabsf(y2.x), fabsf(y2.y)));
#if defined(__gfx900__)
        const float d     = amax * (1.0f / 127.0f);
        const float d_inv = (amax == 0.0f) ? 0.0f : 127.0f * __builtin_amdgcn_rcpf(amax);
        const char2 q2    = make_char2((int8_t) rintf(y2.x * d_inv), (int8_t) rintf(y2.y * d_inv));
#else
        const float d     = amax / 127.0f;
        const char2 q2    = (amax == 0.0f) ? make_char2(0, 0) : make_char2((int8_t) roundf(y2.x / d), (int8_t) roundf(y2.y / d));
#endif
        reinterpret_cast<char2 *>(s_yq[j])[tid] = q2;
        if (qlane == 0) {
            s_yd[j][qblk] = __half2float(__float2half(d));
        }
    }

    warp_reduce_sum_interleaved<64, ncols_dst>(gacc);
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            s_gdot[wid][j] = gacc[j];
        }
    }

    // Single barrier for BOTH s_yq/s_yd AND s_gdot!
    __syncthreads();

    const int sub_id   = lane >> 5;   // 0 or 1 (2 sub-warps per wave64)
    const int sub_lane = lane & 31;   // 0..31 (16 blocks * 2 halves)

    const uint32_t kbx    = (uint32_t) (sub_lane >> 1);
    const uint32_t qoff   = (uint32_t) (sub_lane & 1) << 4;
    const uint32_t off_xd = kbx * (uint32_t) sizeof(block_q8_0);
    const uint32_t off_xq = off_xd + 2u + qoff;

    const uint32_t row_base = (uint32_t) ((blockIdx.x * 4u + (uint32_t) wid) * 2u + (uint32_t) sub_id) * (uint32_t) rows_per_sub;

#pragma unroll
    for (int r = 0; r < rows_per_sub; ++r) {
        const uint32_t row = row_base + (uint32_t) r;
        if (row >= nrows_x) {
            break;
        }

        const char * base_x = reinterpret_cast<const char *>(vx_ptr) + (size_t) row * (size_t) stride_row_x * sizeof(block_q8_0);
        const int4 vx_q     = *reinterpret_cast<const int4 *>(base_x + off_xq);
        const uint16_t vx_d = *reinterpret_cast<const uint16_t *>(base_x + off_xd);
        const float d0      = __half2float(*reinterpret_cast<const __half *>(&vx_d));

        float tmp[ncols_dst];
#if defined(__gfx900__)
        if constexpr (ncols_dst >= 3) {
            uint32_t xe0, xo0, xe1, xo1, xe2, xo2, xe3, xo3;
            q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.x, xe0, xo0);
            q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.y, xe1, xo1);
            q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.z, xe2, xo2);
            q8_unpack_i8x4_to_i16x2((uint32_t) vx_q.w, xe3, xo3);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int4 vy_q = reinterpret_cast<const int4 *>(s_yq[j])[sub_lane];
                const float d8  = s_yd[j][kbx];
                uint32_t ye, yo;
                int acc = 0;
                q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.x, ye, yo); acc = q8_dot_vpk_acc(xe0, xo0, ye, yo, acc);
                q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.y, ye, yo); acc = q8_dot_vpk_acc(xe1, xo1, ye, yo, acc);
                q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.z, ye, yo); acc = q8_dot_vpk_acc(xe2, xo2, ye, yo, acc);
                q8_unpack_i8x4_to_i16x2((uint32_t) vy_q.w, ye, yo); acc = q8_dot_vpk_acc(xe3, xo3, ye, yo, acc);
                tmp[j] = (d0 * d8) * (float) acc;
            }
        } else
#endif
        {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int4 vy_q = reinterpret_cast<const int4 *>(s_yq[j])[sub_lane];
                const float d8  = s_yd[j][kbx];
                int acc = ggml_cuda_dp4a(vx_q.x, vy_q.x, 0);
                acc     = ggml_cuda_dp4a(vx_q.y, vy_q.y, acc);
                acc     = ggml_cuda_dp4a(vx_q.z, vy_q.z, acc);
                acc     = ggml_cuda_dp4a(vx_q.w, vy_q.w, acc);
                tmp[j]  = (d0 * d8) * (float) acc;
            }
        }

        warp_reduce_sum_interleaved<32, ncols_dst>(tmp);

        if (sub_lane == 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float gd  = s_gdot[0][j] + s_gdot[1][j] + s_gdot[2][j] + s_gdot[3][j];
                const float sig = 1.0f / (1.0f + __expf(-gd));
                const float mv  = moe_out[(size_t) j * stride_col_moe + row];
                dst[(size_t) j * stride_col_dst + row] = fmaf(sig, tmp[j], mv);
            }
        }
    }
}

bool ggml_cuda_mul_mat_vec_q8_0_k512_shexp_add(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_down, const ggml_tensor * shexp_glu,
        const ggml_tensor * w_gate, const ggml_tensor * cur, const ggml_tensor * moe_out, ggml_tensor * dst) {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_SHEXP_DOWN_FUSE");
        return !(e != nullptr && atoi(e) == 0);
    }();
    if (!enabled) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_GCN(cc) || warp_size != 64) {
        return false;
    }
    const int64_t ncols_dst = shexp_glu->ne[1];
    if (w_down->type != GGML_TYPE_Q8_0 || w_down->ne[0] != 512 || w_down->ne[1] != 2048 ||
            shexp_glu->type != GGML_TYPE_F32 || shexp_glu->ne[0] != 512 ||
            w_gate->type != GGML_TYPE_F32 || w_gate->ne[0] != 2048 || w_gate->ne[1] != 1 ||
            cur->type != GGML_TYPE_F32 || cur->ne[0] != 2048 ||
            moe_out->type != GGML_TYPE_F32 || moe_out->ne[0] != 2048 ||
            dst->type != GGML_TYPE_F32 || dst->ne[0] != 2048 ||
            ncols_dst < 1 || ncols_dst > 8) {
        return false;
    }
    if ((((uintptr_t) shexp_glu->data & 7) != 0) || (shexp_glu->nb[1] & 7) != 0 ||
        (((uintptr_t) w_gate->data & 15) != 0) ||
        (((uintptr_t) cur->data & 15) != 0) || (cur->nb[1] & 15) != 0) {
        return false;
    }

    const uint32_t nrows_x          = (uint32_t) w_down->ne[1];
    const uint32_t stride_row_x     = (uint32_t) (w_down->nb[1] / ggml_type_size(GGML_TYPE_Q8_0));
    const uint32_t stride_col_y_f32 = (uint32_t) (shexp_glu->nb[1] / sizeof(float));
    const uint32_t stride_col_cur   = (uint32_t) (cur->nb[1] / sizeof(float));
    const uint32_t stride_col_moe   = (uint32_t) (moe_out->nb[1] / sizeof(float));
    const uint32_t stride_col_dst   = (uint32_t) (dst->nb[1] / sizeof(float));
    const uint32_t rows_per_wg      = (ncols_dst == 1) ? 8u : 16u;
    const dim3 gdims((nrows_x + rows_per_wg - 1u) / rows_per_wg, 1, 1);
    const dim3 bdims(64, 4, 1);
    cudaStream_t stream = ctx.stream();

    switch (ncols_dst) {
        case 1: mul_mat_vec_q8_0_k512_shexp_add_wave64<1, 1><<<gdims, bdims, 0, stream>>>(w_down->data, (const float *) shexp_glu->data, (const float *) w_gate->data, (const float *) cur->data, (const float *) moe_out->data, (float *) dst->data, nrows_x, stride_row_x, stride_col_y_f32, stride_col_cur, stride_col_moe, stride_col_dst); break;
        case 2: mul_mat_vec_q8_0_k512_shexp_add_wave64<2, 2><<<gdims, bdims, 0, stream>>>(w_down->data, (const float *) shexp_glu->data, (const float *) w_gate->data, (const float *) cur->data, (const float *) moe_out->data, (float *) dst->data, nrows_x, stride_row_x, stride_col_y_f32, stride_col_cur, stride_col_moe, stride_col_dst); break;
        case 3: mul_mat_vec_q8_0_k512_shexp_add_wave64<3, 2><<<gdims, bdims, 0, stream>>>(w_down->data, (const float *) shexp_glu->data, (const float *) w_gate->data, (const float *) cur->data, (const float *) moe_out->data, (float *) dst->data, nrows_x, stride_row_x, stride_col_y_f32, stride_col_cur, stride_col_moe, stride_col_dst); break;
        case 4: mul_mat_vec_q8_0_k512_shexp_add_wave64<4, 2><<<gdims, bdims, 0, stream>>>(w_down->data, (const float *) shexp_glu->data, (const float *) w_gate->data, (const float *) cur->data, (const float *) moe_out->data, (float *) dst->data, nrows_x, stride_row_x, stride_col_y_f32, stride_col_cur, stride_col_moe, stride_col_dst); break;
        case 5: mul_mat_vec_q8_0_k512_shexp_add_wave64<5, 2><<<gdims, bdims, 0, stream>>>(w_down->data, (const float *) shexp_glu->data, (const float *) w_gate->data, (const float *) cur->data, (const float *) moe_out->data, (float *) dst->data, nrows_x, stride_row_x, stride_col_y_f32, stride_col_cur, stride_col_moe, stride_col_dst); break;
        case 6: mul_mat_vec_q8_0_k512_shexp_add_wave64<6, 2><<<gdims, bdims, 0, stream>>>(w_down->data, (const float *) shexp_glu->data, (const float *) w_gate->data, (const float *) cur->data, (const float *) moe_out->data, (float *) dst->data, nrows_x, stride_row_x, stride_col_y_f32, stride_col_cur, stride_col_moe, stride_col_dst); break;
        case 7: mul_mat_vec_q8_0_k512_shexp_add_wave64<7, 2><<<gdims, bdims, 0, stream>>>(w_down->data, (const float *) shexp_glu->data, (const float *) w_gate->data, (const float *) cur->data, (const float *) moe_out->data, (float *) dst->data, nrows_x, stride_row_x, stride_col_y_f32, stride_col_cur, stride_col_moe, stride_col_dst); break;
        case 8: mul_mat_vec_q8_0_k512_shexp_add_wave64<8, 2><<<gdims, bdims, 0, stream>>>(w_down->data, (const float *) shexp_glu->data, (const float *) w_gate->data, (const float *) cur->data, (const float *) moe_out->data, (float *) dst->data, nrows_x, stride_row_x, stride_col_y_f32, stride_col_cur, stride_col_moe, stride_col_dst); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#else
bool ggml_cuda_mul_mat_vec_q8_0_k512_shexp_add(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_down, const ggml_tensor * shexp_glu,
        const ggml_tensor * w_gate, const ggml_tensor * cur, const ggml_tensor * moe_out, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, w_down, shexp_glu, w_gate, cur, moe_out, dst);
    return false;
}
#endif

bool ggml_cuda_mul_mat_vec_q8_0_multi(ggml_backend_cuda_context & ctx, int n_mat, ggml_tensor * const * nodes) {
#if defined(GGML_USE_HIP)
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_Q8_MULTI_FUSE");
        return !(e != nullptr && atoi(e) == 0);
    }();
    if (!enabled || (n_mat != 2 && n_mat != 3)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (warp_size != 64 || !GGML_CUDA_CC_IS_GCN(cc)) {
        return false;
    }
    const ggml_tensor * src1 = nodes[0]->src[1];
    static const bool use_vpk_n34 = []() {
        const char * e = getenv("GGML_HIP_Q8_MULTI_VPK");
        return !(e != nullptr && atoi(e) == 0);
    }();
    static const bool use_n8 = []() {
        const char * e = getenv("GGML_HIP_Q8_MULTI_N8");
        return !(e != nullptr && atoi(e) == 0);
    }();
    const int64_t ncols_x    = src1->ne[0];
    const int64_t ncols_dst  = src1->ne[1];
    const bool k_mod64       = (ncols_x % (64 * QK8_0)) == 0;
    const int64_t max_n      = (use_n8 && cc == GGML_CUDA_CC_VEGA && k_mod64) ? 8 : 4;
    if (ncols_x < 2048 || (ncols_x % (32 * QK8_0)) != 0 || ncols_dst < 1 || ncols_dst > max_n) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ncols_x, MATRIX_ROW_PADDING);
    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        const size_t ts_src1 = ggml_type_size(src1->type);
        src1_q8_1.alloc((size_t) ncols_dst * ne10_padded * sizeof(block_q8_1) / QK8_1);
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(),
            ncols_x, src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
            ne10_padded, ncols_dst, 1, 1, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    ggml_hip_q8_multi_desc desc{};
    uint32_t total_rows = 0;
    const size_t ts_src0 = ggml_type_size(GGML_TYPE_Q8_0);
    const size_t ts_dst  = sizeof(float);
    for (int m = 0; m < n_mat; ++m) {
        const ggml_tensor * s0 = nodes[m]->src[0];
        ggml_tensor * d        = nodes[m];
        desc.vx[m]             = s0->data;
        desc.dst[m]            = (float *) d->data;
        desc.m_off[m]          = total_rows;
        total_rows            += (uint32_t) s0->ne[1];
        desc.m_end[m]          = total_rows;
        desc.stride_row_x[m]   = (uint32_t) (s0->nb[1] / ts_src0);
        desc.stride_col_dst[m] = (uint32_t) (d->nb[1] / ts_dst);
    }

    const uint32_t rpb_u = (ncols_dst == 1) ? 1u : 2u;
    uint32_t nblks = total_rows / rpb_u;
    if (nblks >= 1009u && nblks <= 1024u) {
        nblks = 1025u;
    }
    const uint32_t stride_col_y = (uint32_t) (ne10_padded / QK8_1);

    const bool do_vpk_n34 = use_vpk_n34 && cc == GGML_CUDA_CC_VEGA && k_mod64;
    auto launch = [&](auto n_tag, auto r_tag, auto m_tag) {
        constexpr int N = decltype(n_tag)::value;
        constexpr int R = decltype(r_tag)::value;
        constexpr int M = decltype(m_tag)::value;
        if constexpr (N >= 5) {
            mul_mat_vec_q8_0_gcn_vpk_i4_rpb2_stream_y_multi_wave64<N, M>
                <<<dim3(nblks, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                    desc, (const block_q8_1 *) src1_q8_1_d, (uint32_t) ncols_x, total_rows, stride_col_y);
        } else if constexpr (N >= 3) {
            if (do_vpk_n34) {
                mul_mat_vec_q8_0_gcn_vpk_i4_multi_wave64<N, R, M>
                    <<<dim3(nblks, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                        desc, (const block_q8_1 *) src1_q8_1_d, (uint32_t) ncols_x, total_rows, stride_col_y);
            } else {
                mul_mat_vec_q8_0_gcn_saddr_multi_wave64<N, R, M>
                    <<<dim3(nblks, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                        desc, (const block_q8_1 *) src1_q8_1_d, (uint32_t) ncols_x, total_rows, stride_col_y);
            }
        } else {
            mul_mat_vec_q8_0_gcn_saddr_multi_wave64<N, R, M>
                <<<dim3(nblks, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                    desc, (const block_q8_1 *) src1_q8_1_d, (uint32_t) ncols_x, total_rows, stride_col_y);
        }
    };

    if (n_mat == 2) {
        switch (ncols_dst) {
            case 1: launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}); break;
        }
    } else {
        switch (ncols_dst) {
            case 1: launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}); break;
            case 5: launch(std::integral_constant<int, 5>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}); break;
            case 6: launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}); break;
            case 7: launch(std::integral_constant<int, 7>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}); break;
            case 8: launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}); break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, n_mat, nodes);
    return false;
#endif
}

// [TAG_CONVERT_SCRATCH] the q8_1 rows of src1 for MMVQ: the ones its producer wrote, else src1 quantized into src1_q8_1
static const void * mmvq_get_src1_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & src1_q8_1, cudaStream_t stream) {
    if (const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1)) {
        return src1_q8_1_d;
    }
    const size_t  ts_src1     = ggml_type_size(src1->type);
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    src1_q8_1.alloc(src1->ne[3]*src1->ne[2] * src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1);
    quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), src1->ne[0], src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
        ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], stream);
    return src1_q8_1.get();
}

// Grouped MMVQ is only used on NVIDIA GPUs, see ggml_cuda_mul_mat_vec_q_group_supported.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_group_launch(
        mmvq_group_args args, const void * vy, const int ncols_x, const int stride_col_y,
        const int warp_size, const mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id, small_k);
    const int rpb    = calc_rows_per_block(type, c_ncols_dst, table_id, small_k, nwarps);
    uint32_t nblocks = 0;
    for (int m = 0; m < args.n; ++m) {
        nblocks += (args.stride_col_dst[m] + rpb - 1) / rpb;
        args.block_end[m] = nblocks;
    }

    const dim3 block_nums(nblocks, 1, 1);
    const dim3 block_dims(warp_size, nwarps);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, 0, stream);
    // x, dst and their strides come from args, a group has no ids, fusion, channels or samples
    const uint3 one = init_fastdiv_values(1);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, false, mmvq_group_args>, launch_params,
        nullptr, vy, nullptr, ggml_cuda_mm_fusion_args_device{}, nullptr, GGML_TYPE_F32, (uint32_t) ncols_x, 0u, one, 0u, (uint32_t) stride_col_y, 0u,
        one, 0u, 0u, 0u, one, 0u, 0u, 0u, 0u, args);
}

template <ggml_type type>
static void mul_mat_vec_q_group_switch_ncols_dst(
        const mmvq_group_args & args, const void * vy, const int ncols_x, const int ncols_dst, const int stride_col_y,
        cudaStream_t stream) {
    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);

    const int                     device    = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int                     warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    static_assert(MMVQ_MAX_GROUP_BATCH_SIZE <= 4, "the switch below handles 1 to 4 src1 columns");
    switch (ncols_dst) {
        case 1:
            // small_k as each MUL_MAT alone gets it, so the outputs match the ungrouped launch; halve_iters needs the cc 12.1 table, which groups never get
            if (mmvq_flags_ncols_dst_1<type>(cc, table_id, warp_size, ncols_x, /*has_ids =*/ false).first) {
                mul_mat_vec_q_group_launch<type, 1, true>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            } else {
                mul_mat_vec_q_group_launch<type, 1>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream);
            }
            break;
        case 2: mul_mat_vec_q_group_launch<type, 2>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 3: mul_mat_vec_q_group_launch<type, 3>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        case 4: mul_mat_vec_q_group_launch<type, 4>(args, vy, ncols_x, stride_col_y, warp_size, table_id, stream); break;
        default: GGML_ABORT("fatal error");
    }
}

// Calls f with type as an std::integral_constant if MMVQ groups support it, returns whether they do.
template <typename F>
static bool mul_mat_vec_q_group_switch_type(const ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});    return true;
        case GGML_TYPE_Q8_0:    f(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});    return true;
        case GGML_TYPE_MXFP4:   f(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});   return true;
        case GGML_TYPE_Q2_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});    return true;
        case GGML_TYPE_Q3_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});    return true;
        case GGML_TYPE_Q4_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});    return true;
        case GGML_TYPE_Q5_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});    return true;
        case GGML_TYPE_Q6_K:    f(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});    return true;
        case GGML_TYPE_IQ2_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{}); return true;
        case GGML_TYPE_IQ2_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});  return true;
        case GGML_TYPE_IQ3_XXS: f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{}); return true;
        case GGML_TYPE_IQ4_NL:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});  return true;
        case GGML_TYPE_IQ4_XS:  f(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});  return true;
        case GGML_TYPE_IQ3_S:   f(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});   return true;
        // a subset of weight types to limit compile time, the others run each MUL_MAT alone; not NVFP4: its MUL_MATs always carry a scale in src[2], which groups do not take
        default:                return false;
    }
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    return mul_mat_vec_q_group_switch_type(type, [](auto) {});
}

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_ASSERT(n >= 1 && n <= MMVQ_MAX_GROUP_SIZE);

    const ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t       ne10 = src1->ne[0];
    const int64_t       ne11 = src1->ne[1];
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
    GGML_ASSERT(ne11 <= MMVQ_MAX_GROUP_BATCH_SIZE && src1->ne[2] == 1 && src1->ne[3] == 1);

    for (int i = 0; i < n; ++i) {
        const ggml_tensor * src0 = dsts[i]->src[0];
        GGML_ASSERT(dsts[i]->src[1] == src1 && ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(src0->type));
        // the weight padding is not cleared here, see ggml_cuda_mul_mat_vec_q
        GGML_ASSERT(ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        GGML_ASSERT(dsts[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(dsts[i]) && dsts[i]->ne[0] == src0->ne[1]);
    }

    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    // one launch per weight type, in the order of first appearance
    bool done[MMVQ_MAX_GROUP_SIZE] = {};
    for (int i = 0; i < n; ++i) {
        if (done[i]) {
            continue;
        }
        const ggml_type type = dsts[i]->src[0]->type;

        mmvq_group_args args = {};
        for (int j = i; j < n; ++j) {
            const ggml_tensor * src0 = dsts[j]->src[0];
            if (done[j] || src0->type != type) {
                continue;
            }
            args.x[args.n]              = src0->data;
            args.dst[args.n]            = (float *) dsts[j]->data;
            args.stride_row_x[args.n]   = src0->nb[1] / ggml_type_size(type);
            args.stride_col_dst[args.n] = dsts[j]->ne[0];
            args.n++;
            done[j] = true;
        }

        const bool supported = mul_mat_vec_q_group_switch_type(type, [&](auto type_tag) {
            mul_mat_vec_q_group_switch_ncols_dst<decltype(type_tag)::value>(args, src1_q8_1_d, ne10, ne11, ne10_padded/QK8_1, stream);
        });
        GGML_ASSERT(supported);
    }
}

#else // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
    GGML_UNUSED_VARS(ctx, dsts, n);
    GGML_ABORT("MMVQ groups are not supported on HIP and MUSA");
}

bool ggml_cuda_mul_mat_vec_q_group_supports_type(const ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1 || (src0->type == GGML_TYPE_Q8_0 && dst->ne[1] <= 8));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }


    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = mmvq_get_src1_q8_1(ctx, src1, src1_q8_1, stream);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (src0->type == GGML_TYPE_Q8_0 && ids == nullptr && fusion == nullptr && dst->type == GGML_TYPE_F32 &&
            ne02 == 1 && ne03 == 1 && ne2 == 1 && ne3 == 1 &&
            try_launch_q8_0_small_k_wave64(src0->data, src1_q8_1_d, dst_d, ne00, ne01, ncols_dst,
                s01, stride_col_y, stride_col_dst, ggml_cuda_info().devices[ctx.device].warp_size, stream)) {
        return;
    }
#if defined(GGML_USE_HIP)
    if (src0->type == GGML_TYPE_Q8_0 && ids == nullptr && fusion == nullptr && dst->type == GGML_TYPE_F32 &&
            ne02 == 1 && ne03 == 1 && ne2 == 1 && ne3 == 1 &&
            ne00 >= 4096 && ne01 <= 512 && ncols_dst >= 1 && ncols_dst <= 8 &&
            ggml_cuda_info().devices[ctx.device].warp_size == 64) {
        constexpr int nwarps = 4;
        const dim3 bdims(64, nwarps, 1);
        const dim3 gdims(ne01, 1, 1);
        switch (ncols_dst) {
            case 1: mul_mat_vec_q8_0_wide_k_wave64<1, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst_d, ne00, ne01, s01, stride_col_y, stride_col_dst, 1.0f, 1u); break;
            case 2: mul_mat_vec_q8_0_wide_k_wave64<2, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst_d, ne00, ne01, s01, stride_col_y, stride_col_dst, 1.0f, 2u); break;
            case 3: mul_mat_vec_q8_0_wide_k_wave64<3, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst_d, ne00, ne01, s01, stride_col_y, stride_col_dst, 1.0f, 3u); break;
            case 4: mul_mat_vec_q8_0_wide_k_wave64<4, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst_d, ne00, ne01, s01, stride_col_y, stride_col_dst, 1.0f, 4u); break;
            case 5: mul_mat_vec_q8_0_wide_k_wave64<5, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst_d, ne00, ne01, s01, stride_col_y, stride_col_dst, 1.0f, 5u); break;
            case 6: mul_mat_vec_q8_0_wide_k_wave64<6, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst_d, ne00, ne01, s01, stride_col_y, stride_col_dst, 1.0f, 6u); break;
            case 7: mul_mat_vec_q8_0_wide_k_wave64<7, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst_d, ne00, ne01, s01, stride_col_y, stride_col_dst, 1.0f, 7u); break;
            case 8: mul_mat_vec_q8_0_wide_k_wave64<8, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst_d, ne00, ne01, s01, stride_col_y, stride_col_dst, 1.0f, 8u); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif


    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}


// Fused MoE down-projection (MUL_MAT_ID) + weighted reduction across active experts.
// Each wave computes rows_per_warp output rows across all n_expert_used experts in registers,
// performing only a single warp reduction per row and zero intermediate HBM traffic.
template <ggml_type type, int rows_per_warp, int nwarps_y>
__launch_bounds__(ggml_cuda_get_physical_warp_size() * nwarps_y, 2)
static __global__ void mul_mat_vec_q_moe_down_fused_kernel(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t n_expert_used,
        const uint32_t nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t ids_stride) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const uint32_t token = blockIdx.y;
    const uint32_t row0  = (blockIdx.x * nwarps_y + threadIdx.y) * rows_per_warp;
    if (row0 >= nrows_x) {
        return;
    }

    const int lane = threadIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    const int kbx_start = lane / (qi / vdr);
    const int kqs = vdr * (lane % (qi / vdr));

    float acc[rows_per_warp] = { 0.0f };

    for (uint32_t e = 0; e < n_expert_used; ++e) {
        const int32_t expert_id = ids[token * ids_stride + e];
        if (expert_id < 0) {
            continue;
        }
        float w = weights[token * n_expert_used + e];
        if (expert_scale != nullptr) {
            w *= expert_scale[token * n_expert_used + e];
        }
        const uint32_t ey = (nchannels_y == 1) ? 0 : e;
        const block_q8_1 * ye = vy + token * stride_col_y + ey * stride_channel_y;
        const int kbx_base = expert_id * stride_channel_x + row0 * stride_row_x;

        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk / QK8_1);
#pragma unroll
            for (int r = 0; r < rows_per_warp; ++r) {
                if (row0 + r < nrows_x) {
                    acc[r] += w * vec_dot_q_cuda(vx, &ye[kby], kbx_base + r * stride_row_x + kbx, kqs);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < rows_per_warp; ++r) {
        acc[r] = warp_reduce_sum<warp_size, true>(acc[r]);
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < rows_per_warp; ++r) {
            if (row0 + r < nrows_x) {
                dst[token * nrows_x + row0 + r] = acc[r];
            }
        }
    }
}

void ggml_cuda_mul_mat_vec_q_moe_down_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * expert_scale, const ggml_tensor * weights, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  ts_src0     = ggml_type_size(src0->type);
    const size_t  ts_src1     = ggml_type_size(src1->type);

    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const uint32_t nrows_x          = (uint32_t) ne01;
    const uint32_t ncols_x          = (uint32_t) ne00;
    const uint32_t n_expert_used    = (uint32_t) ids->ne[0];
    const uint32_t n_tokens         = (uint32_t) ids->ne[1];
    const uint32_t nchannels_y      = (uint32_t) ne11;
    const uint32_t stride_row_x     = (uint32_t) (src0->nb[1] / ts_src0);
    const uint32_t stride_channel_x = (uint32_t) (src0->nb[2] / ts_src0);
    const uint32_t stride_channel_y = (uint32_t) (ne10_padded / QK8_1);
    const uint32_t stride_col_y     = (uint32_t) (ne11 * stride_channel_y);
    const uint32_t ids_stride       = (uint32_t) (ids->nb[1] / ggml_type_size(ids->type));

    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    constexpr int rows_per_warp = 1;
    constexpr int nwarps_y = 4;
    const dim3 block_dims(warp_size, nwarps_y, 1);
    const dim3 grid_dims((nrows_x + rows_per_warp * nwarps_y - 1) / (rows_per_warp * nwarps_y), n_tokens, 1);

    const float * escale_d  = expert_scale ? (const float *) expert_scale->data : nullptr;
    const float * weights_d = (const float *) weights->data;
    const int32_t * ids_d   = (const int32_t *) ids->data;
    float * dst_d           = (float *) dst->data;

    // If the graph allocator placed dst overlapping the dead ids tensor (<=256B),
    // stage ids to a tiny D2D pool buffer so down_fused can safely fuse all 40/40 layers!
    ggml_cuda_pool_alloc<int32_t> ids_tmp(ctx.pool());
    if (ggml_cuda_tensors_overlap(ids, dst)) {
        const size_t ids_ne = (n_tokens > 0) ? ((size_t)(n_tokens - 1) * ids_stride + n_expert_used) : 0;
        if (ids_ne > 0) {
            ids_tmp.alloc(ids_ne);
            CUDA_CHECK(cudaMemcpyAsync(ids_tmp.get(), ids_d, ids_ne * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            ids_d = ids_tmp.get();
        }
    }

#if defined(GGML_USE_HIP)
    if (src0->type == GGML_TYPE_Q6_K && ncols_x == 512 && warp_size == 64) {
        if (((n_tokens >= 2 && n_tokens <= 8) || (n_tokens == 1 && ggml_hip_is_q6k_soa(src0->data))) &&
                ggml_hip_launch_q6_K_moe_down_fused_k512_dedup(
                    src0->data, src1_q8_1_d, ids_d, escale_d, weights_d, dst_d,
                    nrows_x, n_expert_used, n_tokens, nchannels_y,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride, stream)) {
            return;
        }
        constexpr int nw_k512 = 4;
        const dim3 bdims(64, nw_k512, 1);
        const dim3 gdims((nrows_x + 2 * nw_k512 - 1) / (2 * nw_k512), n_tokens, 1);
        mul_mat_vec_q6_K_moe_down_fused_k512_wave64<nw_k512><<<gdims, bdims, 0, stream>>>(
            src0->data, (const block_q8_1 *) src1_q8_1_d, ids_d, escale_d, weights_d, dst_d,
            nrows_x, n_expert_used, nchannels_y,
            stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (src0->type == GGML_TYPE_Q8_0 && ncols_x == 512 && warp_size == 64 && ggml_hip_moe_q8_fast_enabled()) {
        if (n_tokens == 1) {
            constexpr int nw = 4;
            const dim3 bdims(64, nw, 1);
            const dim3 gdims((nrows_x + 2 * nw - 1) / (2 * nw), 1, 1);
            mul_mat_vec_q8_0_moe_down_fused_k512_n1_wave64<nw><<<gdims, bdims, 0, stream>>>(
                src0->data, (const block_q8_1 *) src1_q8_1_d, ids_d, escale_d, weights_d, dst_d,
                nrows_x, n_expert_used, nchannels_y, stride_row_x, stride_channel_x, stride_channel_y);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (n_tokens == 2 && n_expert_used <= 32) {
            constexpr int nw = 4;
            const dim3 bdims(64, nw, 1);
            const dim3 gdims((nrows_x + 2 * nw - 1) / (2 * nw), 1, 1);
            mul_mat_vec_q8_0_moe_down_fused_k512_n2_dedup_wave64<nw><<<gdims, bdims, 0, stream>>>(
                src0->data, (const block_q8_1 *) src1_q8_1_d, ids_d, escale_d, weights_d, dst_d,
                nrows_x, n_expert_used, nchannels_y, stride_row_x, stride_channel_x, stride_channel_y,
                stride_col_y, ids_stride);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (n_tokens >= 3 && n_tokens <= 8 && n_expert_used <= 32) {
            constexpr int nw = 4;
            const dim3 bdims(64, nw, 1);
            const dim3 gdims((nrows_x + 2 * nw - 1) / (2 * nw), (n_tokens + 1u) / 2u, 1);
            mul_mat_vec_q8_0_moe_down_fused_k512_n34_pair_dedup_wave64<nw><<<gdims, bdims, 0, stream>>>(
                src0->data, (const block_q8_1 *) src1_q8_1_d, ids_d, escale_d, weights_d, dst_d,
                nrows_x, n_expert_used, n_tokens, nchannels_y, stride_row_x, stride_channel_x, stride_channel_y,
                stride_col_y, ids_stride);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
#endif
    switch (src0->type) {
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_moe_down_fused_kernel<GGML_TYPE_Q6_K, rows_per_warp, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(
                src0->data, (const block_q8_1 *) src1_q8_1_d, ids_d, escale_d, weights_d, dst_d,
                ncols_x, nrows_x, n_expert_used, nchannels_y,
                stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_moe_down_fused_kernel<GGML_TYPE_Q8_0, rows_per_warp, nwarps_y><<<grid_dims, block_dims, 0, stream>>>(
                src0->data, (const block_q8_1 *) src1_q8_1_d, ids_d, escale_d, weights_d, dst_d,
                ncols_x, nrows_x, n_expert_used, nchannels_y,
                stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride);
            break;
        default:
            GGML_ABORT("unsupported type in ggml_cuda_mul_mat_vec_q_moe_down_fused");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mul_mat_vec_q8_0_wide_k_scaled(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, float scale) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  ts_src0     = ggml_type_size(src0->type);
    const size_t  ts_src1     = ggml_type_size(src1->type);

    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const int64_t s01 = nb01 / ts_src0;
    const int64_t stride_col_y   = ne10_padded / QK8_1;
    const int64_t stride_col_dst = nb1 / sizeof(float);

#if defined(GGML_USE_HIP)
    constexpr int nwarps = 4;
    const dim3 bdims(64, nwarps, 1);
    const dim3 gdims(ne01, 1, 1);
    switch (ne1) {
        case 1: mul_mat_vec_q8_0_wide_k_wave64<1, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data, ne00, ne01, s01, stride_col_y, stride_col_dst, scale, 1u); break;
        case 2: mul_mat_vec_q8_0_wide_k_wave64<2, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data, ne00, ne01, s01, stride_col_y, stride_col_dst, scale, 2u); break;
        case 3: mul_mat_vec_q8_0_wide_k_wave64<3, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data, ne00, ne01, s01, stride_col_y, stride_col_dst, scale, 3u); break;
        case 4: mul_mat_vec_q8_0_wide_k_wave64<4, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data, ne00, ne01, s01, stride_col_y, stride_col_dst, scale, 4u); break;
        case 5: mul_mat_vec_q8_0_wide_k_wave64<5, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data, ne00, ne01, s01, stride_col_y, stride_col_dst, scale, 5u); break;
        case 6: mul_mat_vec_q8_0_wide_k_wave64<6, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data, ne00, ne01, s01, stride_col_y, stride_col_dst, scale, 6u); break;
        case 7: mul_mat_vec_q8_0_wide_k_wave64<7, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data, ne00, ne01, s01, stride_col_y, stride_col_dst, scale, 7u); break;
        case 8: mul_mat_vec_q8_0_wide_k_wave64<8, nwarps><<<gdims, bdims, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data, ne00, ne01, s01, stride_col_y, stride_col_dst, scale, 8u); break;
        default: GGML_ABORT("unsupported ne1 in wide_k_scaled");
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_ABORT("wide_k_scaled HIP only");
#endif
}

bool ggml_cuda_mul_mat_vec_q8_0_chunked_saddr(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    static const bool enabled = []() {
        const char * env = getenv("GGML_HIP_Q8_CHUNKED");
        return !(env != nullptr && env[0] == '0');
    }();
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!enabled || !GGML_CUDA_CC_IS_GCN(cc) || warp_size != 64) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    if (ne00 != ne10 || (ne00 % QK8_0) != 0 || ne11 < 5 || ne11 > 16 || ne00 < 2048 || ne01 > 4096) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const void * src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (src1_q8_1_d == nullptr) {
        src1_q8_1.alloc(ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, 1, 1, stream);
        src1_q8_1_d = src1_q8_1.get();
    }

    const uint32_t stride_row_x   = (uint32_t) (src0->nb[1] / ts_src0);
    const uint32_t stride_col_y   = (uint32_t) (ne10_padded / QK8_1);
    const uint32_t stride_col_dst = (uint32_t) (dst->nb[1] / ts_dst);

    const dim3 gdims((uint32_t) ne01, (uint32_t) ((ne11 + 3) / 4), 1);
    const dim3 bdims(64, 2, 1);
    mul_mat_vec_q8_0_gcn_vpk_i4_chunk4_wave64<1><<<gdims, bdims, 0, stream>>>(
        src0->data, (const block_q8_1 *) src1_q8_1_d, (float *) dst->data,
        (uint32_t) ne00, (uint32_t) ne01, (uint32_t) ne11,
        stride_row_x, stride_col_y, stride_col_dst);
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst);
    return false;
#endif
}
