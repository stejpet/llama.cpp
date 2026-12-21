#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

// Coalesced float4 vectorized MoE weighted reduction (4x fewer mem ops + SGPR-cached weights).
template <int N_EXP_STATIC>
static __global__ void moe_weighted_reduction_f32_vec4(
        const float4 * __restrict__ experts,
        const float *  __restrict__ expert_scale,
        const float *  __restrict__ weights,
        float4 *       __restrict__ dst,
        const int64_t               n_embd4,
        const int64_t               n_tokens,
        const int                   n_expert_used) {
    const int64_t col4  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }

    const int n_exp = (N_EXP_STATIC > 0) ? N_EXP_STATIC : n_expert_used;
    for (int64_t token = blockIdx.x; token < n_tokens; token += gridDim.x) {
    const uint64_t first_row = (uint64_t) token * n_exp;
    const float4 * exp_base  = experts + first_row * (uint64_t) n_embd4 + col4;

    if constexpr (N_EXP_STATIC > 0) {
        float w[N_EXP_STATIC];
#pragma unroll
        for (int e = 0; e < N_EXP_STATIC; ++e) {
            const float sc = expert_scale != nullptr ? expert_scale[first_row + e] : 1.0f;
            w[e] = sc * weights[first_row + e];
        }
        float4 v0 = exp_base[0];
        float4 acc = make_float4(v0.x * w[0], v0.y * w[0], v0.z * w[0], v0.w * w[0]);
#pragma unroll
        for (int e = 1; e < N_EXP_STATIC; ++e) {
            const float4 v = exp_base[(uint64_t) e * (uint64_t) n_embd4];
            const float we = w[e];
            acc.x = fmaf(v.x, we, acc.x);
            acc.y = fmaf(v.y, we, acc.y);
            acc.z = fmaf(v.z, we, acc.z);
            acc.w = fmaf(v.w, we, acc.w);
        }
        dst[token * n_embd4 + col4] = acc;
    } else {
        const float w0 = (expert_scale != nullptr ? expert_scale[first_row] : 1.0f) * weights[first_row];
        const float4 v0 = exp_base[0];
        float4 acc = make_float4(v0.x * w0, v0.y * w0, v0.z * w0, v0.w * w0);
        for (int e = 1; e < n_exp; ++e) {
            const float we = (expert_scale != nullptr ? expert_scale[first_row + e] : 1.0f) * weights[first_row + e];
            const float4 v = exp_base[(uint64_t) e * (uint64_t) n_embd4];
            acc.x = fmaf(v.x, we, acc.x);
            acc.y = fmaf(v.y, we, acc.y);
            acc.z = fmaf(v.z, we, acc.z);
            acc.w = fmaf(v.w, we, acc.w);
        }
        dst[token * n_embd4 + col4] = acc;
    }
    }
}

template <typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    if constexpr (std::is_same<T, float>::value) {
        if ((n_embd & 3) == 0 && ((uintptr_t) experts & 15) == 0 && ((uintptr_t) dst & 15) == 0) {
            const int64_t n_embd4 = n_embd >> 2;
            // On Vega 10, capping total blocks to <=256 (256 threads/WG) avoids both the 512-WG/512-thr and 1024-WG dispatch cliffs.
            const int vec4_threads = threads;
            const int64_t by = (n_embd4 + vec4_threads - 1) / vec4_threads;
#if defined(GGML_USE_HIP)
            const int64_t max_bx = std::max<int64_t>(1, 256 / by);
            const int64_t bx = std::min<int64_t>(n_tokens, max_bx);
#else
            const int64_t bx = n_tokens;
#endif
            const dim3 blocks(bx, by, 1);
            if (n_expert_used == 8) {
                moe_weighted_reduction_f32_vec4<8><<<blocks, vec4_threads, 0, stream>>>(
                    (const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4, n_tokens, 8);
            } else {
                moe_weighted_reduction_f32_vec4<0><<<blocks, vec4_threads, 0, stream>>>(
                    (const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4, n_tokens, n_expert_used);
            }
            return;
        }
    }
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
