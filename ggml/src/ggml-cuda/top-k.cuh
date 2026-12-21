#include "common-context.cuh"

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_topk_logits_async(
        ggml_backend_cuda_context & ctx,
        const float *               logits_d,
        int                         ncols,
        int                         nrows,
        int                         k,
        float *                     host_vals,
        int32_t *                   host_ids);

bool ggml_cuda_topk_logits_in_graph(
        ggml_backend_cuda_context & ctx,
        const float *               logits_d,
        int                         ncols,
        int                         nrows,
        int                         k,
        float *                     coherent_vals,
        int32_t *                   coherent_ids,
        uint32_t *                  coherent_flag);
