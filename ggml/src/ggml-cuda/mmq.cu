#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "q6k-soa-hip.cuh"

#include <climits>
#include <cstdint>

#if defined(GGML_USE_HIP)
bool ggml_hip_moe_q6k_down_128_enabled();
bool ggml_hip_moe_q6k_j32_enabled();
void ggml_hip_launch_moe_q6k_soa_128x32(
    const void * x, const int * y_in,
    const ggml_cuda_mm_id_tile_spec * tile_spec, const int32_t * ids_dst,
    float * dst, const int nrows_x, const int stride_row_x, const int ncols_y,
    const int stride_col_dst, const int n_kb, const int soa_n_blks_exp,
    const int ntj, cudaStream_t stream);
void ggml_hip_launch_moe_q6k_soa_128x16(
        const void * x, const int * y_in,
        const ggml_cuda_mm_id_tile_spec * tile_spec, const int32_t * ids_dst,
        float * dst, const int nrows_x, const int stride_row_x, const int ncols_y,
        const int stride_col_dst, const int n_kb, const int soa_n_blks_exp,
        const int ntj, cudaStream_t stream);
#endif

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_q_case<GGML_TYPE_TQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_q_case<GGML_TYPE_TQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
#if defined(GGML_USE_HIP)
            if (args.x_is_soa && args.ids_dst != nullptr && args.tile_spec != nullptr &&
                    (args.J_best == 16 || args.J_best == 32) && args.type_dst == GGML_TYPE_F32 && args.fusion.gate == nullptr &&
                    (args.nrows_x % 128) == 0 && (args.ncols_x % QK_K) == 0 &&
                    args.nchannels_y == 1 && args.nsamples_x == 1 && args.nsamples_y == 1 &&
                    ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VEGA &&
                    ggml_hip_moe_q6k_down_128_enabled()) {
                if (args.J_best == 32) {
                    ggml_hip_launch_moe_q6k_soa_128x32(
                        args.x, args.y, args.tile_spec, args.ids_dst, (float *) args.dst,
                        (int) args.nrows_x, (int) args.stride_row_x, (int) args.ncols_y,
                        (int) args.nrows_dst, (int) (args.ncols_x / QK_K), (int) args.stride_channel_x,
                        (int) args.ntj, stream);
                } else {
                    ggml_hip_launch_moe_q6k_soa_128x16(
                        args.x, args.y, args.tile_spec, args.ids_dst, (float *) args.dst,
                        (int) args.nrows_x, (int) args.stride_row_x, (int) args.ncols_y,
                        (int) args.nrows_dst, (int) (args.ncols_x / QK_K), (int) args.stride_channel_x,
                        (int) args.ntj, stream);
                }
                break;
            }
#endif
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

#if defined(GGML_USE_HIP)
static inline int64_t ggml_hip_q6k_mmq_adjust_ncols(const ggml_type type, const void * x_data, const bool fallback, const int cc, int64_t ncols_opt) {
    if (cc != GGML_CUDA_CC_VEGA || fallback) {
        return ncols_opt;
    }
    if (type == GGML_TYPE_Q6_K && ggml_hip_is_q6k_soa(x_data)) {
        static const bool j16_tail = []() {
            const char * e = getenv("GGML_HIP_Q6K_MMQ_J16_TAIL");
            return e ? atoi(e) != 0 : true;
        }();
        if (j16_tail && ncols_opt <= 8) {
            return 16;
        }
    } else if (type == GGML_TYPE_Q8_0) {
        static const bool q8_j16_tail = []() {
            const char * e = getenv("GGML_HIP_Q8_MMQ_J16_TAIL");
            return e ? atoi(e) != 0 : true;
        }();
        if (q8_j16_tail && ncols_opt <= 8) {
            return 16;
        }
    }
    return ncols_opt;
}
#endif

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
#if defined(GGML_USE_HIP)
            ncols_opt = ggml_hip_q6k_mmq_adjust_ncols(src0->type, src0->data, fallback, cc, ncols_opt);
#endif
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    bool x_is_soa = false;
#if defined(GGML_USE_HIP)
    x_is_soa = (src0->type == GGML_TYPE_Q6_K) && ggml_hip_is_q6k_soa(src0->data);
#endif
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device, x_is_soa};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}


static __global__ void moe_mmq_zero_skipped_f32(
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int n_tokens,
        const int n_expert_used,
        const int si1,
        const int nrows,
        const int64_t stride_channel_dst,
        const int64_t stride_col_dst) {
    for (int it = blockIdx.x; it < n_tokens; it += gridDim.x) {
        for (int iex = 0; iex < n_expert_used; ++iex) {
            if (ids[it * si1 + iex] >= 0) {
                continue;
            }
            float * dst_row = dst + it * stride_col_dst + iex * stride_channel_dst;
            for (int i = threadIdx.x; i < nrows; i += blockDim.x) {
                dst_row[i] = 0.0f;
            }
        }
    }
}

#if defined(GGML_USE_HIP)
bool ggml_hip_moe_q6k_gu_swiglu_enabled();
void ggml_hip_launch_moe_q6k_gu_swiglu_q8_1_j32(
    const void * x_up, const void * x_gate, const int * y_in,
    const ggml_cuda_mm_id_tile_spec * tile_spec, void * y_out,
    const int nrows_x, const int stride_row_x, const int ncols_y,
    const int n_kb, const int soa_n_blks_exp, const int ntj, cudaStream_t stream);
void ggml_hip_launch_moe_q6k_gu_swiglu_q8_1(
        const void * x_up, const void * x_gate, const int * y_in,
        const ggml_cuda_mm_id_tile_spec * tile_spec, void * y_out,
        const int nrows_x, const int stride_row_x, const int ncols_y,
        const int n_kb, const int soa_n_blks_exp, const int ntj, cudaStream_t stream);
#endif

bool ggml_cuda_mul_mat_id_moe_mmq_fused(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * up,
        ggml_tensor * gate,
        ggml_tensor * glu,
        ggml_tensor * down) {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_MOE_MMQ_FUSE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (!enabled) {
        return false;
    }

    const ggml_tensor * w_up   = up->src[0];
    const ggml_tensor * w_gate = gate->src[0];
    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * src1   = up->src[1];
    const ggml_tensor * ids    = up->src[2];

    if (!w_up || !w_gate || !w_down || !src1 || !ids) {
        return false;
    }
    if (w_up->type != w_gate->type || w_down->type != w_up->type) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
        glu->type != GGML_TYPE_F32 || down->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(up) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(glu)) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[3] != 1 || up->ne[0] != gate->ne[0] || (up->ne[0] & 3) != 0) {
        return false;
    }
    if ((((uintptr_t) up->data & 15) != 0) || (((uintptr_t) gate->data & 15) != 0)) {
        return false;
    }
    if (w_up->ne[0] != w_gate->ne[0] || w_up->ne[1] != w_gate->ne[1] ||
        w_up->ne[2] != w_gate->ne[2] || w_up->ne[2] != w_down->ne[2] ||
        w_up->ne[3] != 1 || w_gate->ne[3] != 1 || w_down->ne[3] != 1) {
        return false;
    }
    if (w_down->ne[0] != up->ne[0]) {
        return false;
    }

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne02 = w_up->ne[2];
    if (n_expert_used <= 1 || down->src[1] != glu || glu->ne[1] != n_expert_used || glu->ne[2] != ne12) {
        return false;
    }
    if (up->ne[1] != n_expert_used || gate->ne[1] != n_expert_used || down->ne[1] != n_expert_used) {
        return false;
    }
    if (up->nb[1] != gate->nb[1] || up->nb[2] != up->nb[1] * n_expert_used ||
        gate->nb[2] != gate->nb[1] * n_expert_used || glu->nb[2] != glu->nb[1] * n_expert_used) {
        return false;
    }
    if (ids->nb[0] != ggml_element_size(ids) || src1->nb[2] % src1->nb[1] != 0 ||
        up->nb[2] % up->nb[1] != 0 || down->nb[2] % down->nb[1] != 0) {
        return false;
    }

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    cudaStream_t stream = ctx.stream();

    const bool fb_up   = ggml_cuda_mmq_needs_fallback(w_up->ne[1]);
    const bool fb_down = ggml_cuda_mmq_needs_fallback(w_down->ne[1]);
    const ggml_prec prec_up   = ggml_cuda_mmq_get_prec_src1(w_up->type,   ggml_prec_get_src(up,   1), cc);
    const ggml_prec prec_gate = ggml_cuda_mmq_get_prec_src1(w_gate->type, ggml_prec_get_src(gate, 1), cc);
    const ggml_prec prec_down = ggml_cuda_mmq_get_prec_src1(w_down->type, ggml_prec_get_src(down, 1), cc);
    if (prec_up != prec_gate || prec_up != prec_down || prec_up == GGML_PREC_Q4) {
        return false;
    }

    int64_t ncols_opt = (ne12 * n_expert_used + ne02 - 1) / ne02;
#if defined(GGML_USE_HIP)
    if (w_up->type == w_down->type && !fb_up && !fb_down &&
            ggml_hip_is_q6k_soa(w_up->data) && ggml_hip_is_q6k_soa(w_down->data)) {
        ncols_opt = ggml_hip_q6k_mmq_adjust_ncols(w_up->type, w_up->data, false, cc, ncols_opt);
    }
#endif
    int nthreads_gu = 0, nthreads_down = 0;
    const int J_gu   = ggml_cuda_mmq_get_J_best(w_up->type,   ncols_opt, fb_up,   cc, smpbo, prec_up,   &nthreads_gu);
    const int J_down = ggml_cuda_mmq_get_J_best(w_down->type, ncols_opt, fb_down, cc, smpbo, prec_down, &nthreads_down);
    if (J_gu <= 0 || J_gu != J_down) {
        return false;
    }
    int J_best = J_gu;
    const int nthreads_max = std::max(nthreads_gu, nthreads_down);
#if defined(GGML_USE_HIP)
    const int64_t ne10_down_pad_chk = GGML_PAD(w_down->ne[0], MATRIX_ROW_PADDING);
    const bool use_q6k_j32 =
        J_best == 16 &&
        cc == GGML_CUDA_CC_VEGA &&
        ggml_hip_moe_q6k_j32_enabled() &&
        ggml_hip_moe_q6k_gu_swiglu_enabled() &&
        ggml_hip_moe_q6k_down_128_enabled() &&
        w_up->type == GGML_TYPE_Q6_K &&
        w_gate->type == GGML_TYPE_Q6_K &&
        w_down->type == GGML_TYPE_Q6_K &&
        !fb_up && !fb_down &&
        ggml_hip_is_q6k_soa(w_up->data) &&
        ggml_hip_is_q6k_soa(w_gate->data) &&
        ggml_hip_is_q6k_soa(w_down->data) &&
        (w_up->ne[1] % 128) == 0 &&
        w_up->ne[1] == ne10_down_pad_chk &&
        w_up->ne[1] == w_gate->ne[1] &&
        w_up->ne[0] == w_gate->ne[0] &&
        (w_up->ne[0] % QK_K) == 0 &&
        w_up->nb[1] == w_gate->nb[1] &&
        w_up->nb[2] == w_gate->nb[2] &&
        (w_down->ne[1] % 128) == 0 &&
        (w_down->ne[0] % QK_K) == 0 &&
        down->type == GGML_TYPE_F32 &&
        (ne12 * n_expert_used) >= 8 * ne02;
    if (use_q6k_j32) {
        J_best = 32;
    }
#endif

    // Clear padding if any weight is in a compute buffer
    for (const ggml_tensor * t : { w_up, w_gate, w_down }) {
        if (ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne_get_rows = ne12 * n_expert_used;
    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best - 1);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    auto ptr_overlap = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
        const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a);
        const uintptr_t b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    const bool down_overlaps_gu = ptr_overlap(down, up) || ptr_overlap(down, gate);
    const int si1  = ids->nb[1] / ggml_element_size(ids);
    const int sis1 = src1->nb[2] / src1->nb[1];

    // Step 1: Single mm_ids_helper for all 3 MoE GEMMs (up, gate, down)!
    ggml_cuda_launch_mm_ids_helper(
        (const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
        ne02, ne12, n_expert_used, /*ne11=*/1, J_best, si1, sis1, /*write_inverse=*/true,
        down_overlaps_gu ? nullptr : down->data, down->ne[0],
        down->nb[1] / sizeof(float), down->nb[2] / sizeof(float), down->type, stream);
    CUDA_CHECK(cudaGetLastError());

    const int64_t ne10_gu_pad   = GGML_PAD(w_up->ne[0],   MATRIX_ROW_PADDING);
    const int64_t ne10_down_pad = GGML_PAD(w_down->ne[0], MATRIX_ROW_PADDING);
    const size_t src1_load_chunk = (size_t) nthreads_max * sizeof(int);
    const size_t src1_q8_1_pad = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk - 1) / src1_load_chunk) * src1_load_chunk;
    const size_t nbytes_gu   = (size_t) ne_get_rows * ne10_gu_pad   * sizeof(block_q8_1_mmq) / QK8_1_MMQ + src1_q8_1_pad;
    const size_t nbytes_down = (size_t) ne_get_rows * ne10_down_pad * sizeof(block_q8_1_mmq) / QK8_1_MMQ + src1_q8_1_pad;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), std::max(nbytes_gu, nbytes_down));

    // Step 2: Single quantize_scatter_mmq_q8_1 for BOTH up and gate!
    const int64_t s12_in = src1->nb[2] / sizeof(float);
    quantize_scatter_mmq_q8_1_cuda(
        src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), w_up->type,
        w_up->ne[0], s12_in, ne10_gu_pad, ne12, ne_get_rows, n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());

    const size_t ts_src0 = ggml_type_size(w_up->type);
    const ggml_cuda_mm_fusion_args_device fusion_device{};

    auto launch_mmq_one = [&](const ggml_tensor * w, ggml_tensor * out, int64_t ne10_pad, int64_t ne11_orig, const int * y_ptr) {
        const int64_t s01 = w->nb[1] / ts_src0;
        const int64_t s02 = w->nb[2] / ts_src0;
        const int64_t s03 = w->nb[3] / ts_src0;
        const int64_t s1  = out->nb[1] / sizeof(float);
        const int64_t s2  = out->nb[2] / sizeof(float);
        const int64_t s3  = out->nb[3] / sizeof(float);
        const int64_t s12 = ne11_orig * ne10_pad * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12 * s12;
        bool x_is_soa = false;
#if defined(GGML_USE_HIP)
        x_is_soa = (w->type == GGML_TYPE_Q6_K) && ggml_hip_is_q6k_soa(w->data);
#endif
        const mmq_args args = {
            (const char *) w->data, w->type, y_ptr, ids_dst.get(), tile_spec.get(),
            out->data, out->type, nullptr,
            w->ne[0], w->ne[1], ne_get_rows, s01, ne_get_rows, s1,
            ne02, 1, s02, s12, s2,
            1, 1, s03, s13, s3,
            ntj, J_best, fusion_device, x_is_soa};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_up);
    };

#if defined(GGML_USE_HIP)
    const bool use_q6k_gu_swiglu =
        ggml_hip_moe_q6k_gu_swiglu_enabled() &&
        cc == GGML_CUDA_CC_VEGA &&
        (J_best == 16 || J_best == 32) &&
        w_up->type == GGML_TYPE_Q6_K &&
        w_gate->type == GGML_TYPE_Q6_K &&
        w_down->type == GGML_TYPE_Q6_K &&
        !fb_up && !fb_down &&
        ggml_hip_is_q6k_soa(w_up->data) &&
        ggml_hip_is_q6k_soa(w_gate->data) &&
        (w_up->ne[1] % 128) == 0 &&
        w_up->ne[1] == ne10_down_pad &&
        w_up->ne[1] == w_gate->ne[1] &&
        w_up->ne[0] == w_gate->ne[0] &&
        (w_up->ne[0] % QK_K) == 0 &&
        w_up->nb[1] == w_gate->nb[1] &&
        w_up->nb[2] == w_gate->nb[2];
    if (use_q6k_gu_swiglu) {
        ggml_cuda_pool_alloc<char> src1_q8_1_down(ctx.pool(), nbytes_down);
        const int s01_gu = (int) (w_up->nb[1] / ts_src0);
        const int s02_gu = (int) (w_up->nb[2] / ts_src0);
        const int n_kb   = (int) (w_up->ne[0] / QK_K);
        if (J_best == 32) {
            ggml_hip_launch_moe_q6k_gu_swiglu_q8_1_j32(
                w_up->data, w_gate->data, (const int *) src1_q8_1.get(), tile_spec.get(),
                src1_q8_1_down.get(), (int) w_up->ne[1], s01_gu, (int) ne_get_rows,
                n_kb, s02_gu, ntj, stream);
        } else {
            ggml_hip_launch_moe_q6k_gu_swiglu_q8_1(
                w_up->data, w_gate->data, (const int *) src1_q8_1.get(), tile_spec.get(),
                src1_q8_1_down.get(), (int) w_up->ne[1], s01_gu, (int) ne_get_rows,
                n_kb, s02_gu, ntj, stream);
        }
        CUDA_CHECK(cudaGetLastError());

        if (down_overlaps_gu && ggml_backend_buffer_is_host(w_down->buffer)) {
            const int64_t bx = std::min<int64_t>(ne12, 64);
            moe_mmq_zero_skipped_f32<<<bx, 64, 0, stream>>>(
                (const int32_t *) ids->data, (float *) down->data, ne12, n_expert_used, si1,
                down->ne[0], down->nb[1] / sizeof(float), down->nb[2] / sizeof(float));
            CUDA_CHECK(cudaGetLastError());
        }

        launch_mmq_one(w_down, down, ne10_down_pad, n_expert_used, (const int *) src1_q8_1_down.get());
        return true;
    }
#endif

    // Step 3 & 4: up and gate GEMMs sharing src1_q8_1, ids_dst, tile_spec!
    launch_mmq_one(w_up,   up,   ne10_gu_pad, 1, (const int *) src1_q8_1.get());
    launch_mmq_one(w_gate, gate, ne10_gu_pad, 1, (const int *) src1_q8_1.get());

    // Step 5: Fused SwiGLU(gate, up) -> Q8_1_MMQ directly into src1_q8_1 (eliminates swiglu_out F32 buffer!)
    const int64_t s01_gu = up->nb[1] / sizeof(float);
    quantize_swiglu_mmq_q8_1_cuda(
        (const float *) gate->data, (const float *) up->data, ids_dst.get(), src1_q8_1.get(),
        w_down->type, w_down->ne[0], s01_gu, ne10_down_pad, ne_get_rows, stream);
    CUDA_CHECK(cudaGetLastError());

    // If down overlapped up/gate, zero any skipped slots (id == -1) only after up/gate are consumed
    if (down_overlaps_gu && ggml_backend_buffer_is_host(w_down->buffer)) {
        const int64_t bx = std::min<int64_t>(ne12, 64);
        moe_mmq_zero_skipped_f32<<<bx, 64, 0, stream>>>(
            (const int32_t *) ids->data, (float *) down->data, ne12, n_expert_used, si1,
            down->ne[0], down->nb[1] / sizeof(float), down->nb[2] / sizeof(float));
        CUDA_CHECK(cudaGetLastError());
    }

    // Step 6: down GEMM reusing ids_dst, tile_spec, and fused src1_q8_1!
    launch_mmq_one(w_down, down, ne10_down_pad, n_expert_used, (const int *) src1_q8_1.get());
    return true;
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !GGML_CUDA_CC_IS_AMD(cc);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_TQ1_0:
                return ne11 < 192;
            case GGML_TYPE_Q1_0:
                return ne11 < 512;
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_TQ2_0:
                return ne11 < 384;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
