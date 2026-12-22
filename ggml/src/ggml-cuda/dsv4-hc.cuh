#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
// prefill-only fused dsv4_hc_post (nocomb) -> rms_norm -> mul(w_norm), writing both live cur and xn
bool ggml_cuda_op_dsv4_hc_post_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out,
        ggml_tensor * rms_norm, ggml_tensor * mul_dst);
// prefill-only fused MUL_MAT(w_up Q8_0, lo F32) -> DSV4_HC_PRE_GATED(xn, gate), skipping 16 MiB gate write/read
bool ggml_cuda_op_dsv4_hc_pre_gated_gemm_q8_0(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up, const ggml_tensor * lo,
        const ggml_tensor * xn_3d, ggml_tensor * pre_dst);
