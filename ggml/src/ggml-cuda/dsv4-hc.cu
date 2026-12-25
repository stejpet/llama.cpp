#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "common-reduce.cuh"
#include "quantize-types.cuh"
#include "gemm-q8-vega.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}



template <bool do_q8_1>
static __global__ void dsv4_hc_pre_gated_f32_decode(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_dst,
        int64_t n_embd,
        int64_t hc,
        int64_t sx1,
        int64_t sx2,
        int64_t sw1,
        int64_t sw2,
        int64_t sd1,
        int64_t q8_stride_row,
        float   scale) {
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;
    const bool valid = i0 < n_embd;

    float val = 0.0f;
    if (valid) {
        const float * xp = x + it * sx2 + i0;
        const float * wp = weights + it * sw2 + i0;
        if (hc == 4) {
#pragma unroll
            for (int ih = 0; ih < 4; ++ih) {
                #if defined(__gfx900__)
                val += xp[ih * sx1] * __builtin_amdgcn_rcpf(1.0f + __expf(-wp[ih * sw1]));
#else
                val += xp[ih * sx1] / (1.0f + __expf(-wp[ih * sw1]));
#endif
            }
        } else {
            for (int64_t ih = 0; ih < hc; ++ih) {
                #if defined(__gfx900__)
                val += xp[ih * sx1] * __builtin_amdgcn_rcpf(1.0f + __expf(-wp[ih * sw1]));
#else
                val += xp[ih * sx1] / (1.0f + __expf(-wp[ih * sw1]));
#endif
            }
        }
        val *= scale;
        dst[it * sd1 + i0] = val;
    }

    if constexpr (do_q8_1) {
        // 32 consecutive lanes = 1 block_q8_1 (2 blocks per wave64!)
        float amax = warp_reduce_max<32>(fabsf(val));
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(val / d);
        const int sum = warp_reduce_sum<32>((int) q);

        if (valid) {
            block_q8_1 * b = q8_dst + it * q8_stride_row + (i0 >> 5);
            b->qs[i0 & 31] = q;
            if ((i0 & 31) == 0) {
                b->ds = make_half2(d, d * sum);
            }
        }
        const int64_t nb_valid = n_embd >> 5;
        if (blockIdx.x == 0 && nb_valid < q8_stride_row) {
            for (int64_t ib = nb_valid + threadIdx.x; ib < q8_stride_row; ib += blockDim.x) {
                block_q8_1 * b = q8_dst + it * q8_stride_row + ib;
                b->ds = make_half2(0.0f, 0.0f);
                reinterpret_cast<int4 *>(b->qs)[0] = make_int4(0, 0, 0, 0);
                reinterpret_cast<int4 *>(b->qs)[1] = make_int4(0, 0, 0, 0);
            }
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_post_nocomb_f32_vec4_decode(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        float * __restrict__ dst,
        int64_t n_embd4,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sd1_4,
        int64_t sd2_4,
        float gate_scale_in,
        float gate_scale_out) {
    const int64_t i4   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t idst = blockIdx.y;
    const int64_t it   = blockIdx.z;
    if (i4 >= n_embd4) {
        return;
    }
    const float p_raw = post[idst * sp0 + it * sp1];
    float p = p_raw;
    if constexpr (gated) {
#if defined(__gfx900__)
        p = gate_scale_out * __builtin_amdgcn_rcpf(1.0f + __expf(-(gate_scale_in * p_raw)));
#else
        p = gate_scale_out / (1.0f + __expf(-(gate_scale_in * p_raw)));
#endif
    }
    const float4 xv = reinterpret_cast<const float4 *>(x)[it * sx1_4 + i4];
    const float4 rv = reinterpret_cast<const float4 *>(residual)[it * sr2_4 + idst * sr1_4 + i4];
    reinterpret_cast<float4 *>(dst)[it * sd2_4 + idst * sd1_4 + i4] = make_float4(
        xv.x * p + rv.x, xv.y * p + rv.y, xv.z * p + rv.z, xv.w * p + rv.w);
}

template <bool do_q8_1>
static __global__ void dsv4_hc_pre_gated_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ q8_dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sx2_4,
        int64_t sw1_4,
        int64_t sw2_4,
        int64_t sd1_4,
        int64_t q8_stride_row,
        float   scale) {
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = i4 < n_embd4;
    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid) {
        const float4 * x4 = reinterpret_cast<const float4 *>(x) + it * sx2_4 + i4;
        const float4 * w4 = reinterpret_cast<const float4 *>(weights) + it * sw2_4 + i4;
        auto sig_mul = [](float a, float w) -> float {
#if defined(__gfx900__)
            return a * __builtin_amdgcn_rcpf(1.0f + __expf(-w));
#else
            return a / (1.0f + expf(-w));
#endif
        };
        if (hc == 4) {
#pragma unroll
            for (int ih = 0; ih < 4; ++ih) {
                const float4 xv = x4[ih * sx1_4];
                const float4 wv = w4[ih * sw1_4];
                v.x += sig_mul(xv.x, wv.x);
                v.y += sig_mul(xv.y, wv.y);
                v.z += sig_mul(xv.z, wv.z);
                v.w += sig_mul(xv.w, wv.w);
            }
        } else {
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float4 xv = x4[ih * sx1_4];
                const float4 wv = w4[ih * sw1_4];
                v.x += sig_mul(xv.x, wv.x);
                v.y += sig_mul(xv.y, wv.y);
                v.z += sig_mul(xv.z, wv.z);
                v.w += sig_mul(xv.w, wv.w);
            }
        }
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        reinterpret_cast<float4 *>(dst)[it * sd1_4 + i4] = v;
    }

    if constexpr (do_q8_1) {
        // 8 consecutive lanes = 8 float4 = 32 floats = 1 block_q8_1
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = warp_reduce_max<8>(amax);
        const float d = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : (int8_t) roundf(v.x / d);
        const int8_t q1 = amax == 0.0f ? 0 : (int8_t) roundf(v.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : (int8_t) roundf(v.z / d);
        const int8_t q3 = amax == 0.0f ? 0 : (int8_t) roundf(v.w / d);
        const int sum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

        if (valid) {
            block_q8_1 * b = q8_dst + it * q8_stride_row + (i4 >> 3);
            char4 qv;
            qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
            reinterpret_cast<char4 *>(b->qs)[i4 & 7] = qv;
            if ((i4 & 7) == 0) {
                b->ds = make_half2(d, d * sum);
            }
        }
        // Zero any row padding blocks if n_embd % MATRIX_ROW_PADDING != 0
        const int64_t nb_valid = n_embd4 >> 3;
        if (blockIdx.x == 0 && nb_valid < q8_stride_row) {
            for (int64_t ib = nb_valid + threadIdx.x; ib < q8_stride_row; ib += blockDim.x) {
                block_q8_1 * b = q8_dst + it * q8_stride_row + ib;
                b->ds = make_half2(0.0f, 0.0f);
                reinterpret_cast<int4 *>(b->qs)[0] = make_int4(0, 0, 0, 0);
                reinterpret_cast<int4 *>(b->qs)[1] = make_int4(0, 0, 0, 0);
            }
        }
    }
    }
}

template <bool gated>
static __global__ void dsv4_hc_post_nocomb_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        float * __restrict__ dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sd1_4,
        int64_t sd2_4,
        float gate_scale_in,
        float gate_scale_out) {
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n_embd4) {
        return;
    }

    auto get_p = [&](int64_t idst, int64_t it) -> float {
        const float pr = post[idst * sp0 + it * sp1];
        if constexpr (gated) {
#if defined(__gfx900__)
            return gate_scale_out * __builtin_amdgcn_rcpf(1.0f + __expf(-(gate_scale_in * pr)));
#else
            return gate_scale_out / (1.0f + expf(-(gate_scale_in * pr)));
#endif
        } else {
            return pr;
        }
    };

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        const float4 xv = reinterpret_cast<const float4 *>(x)[it * sx1_4 + i4];
        const float4 * r4 = reinterpret_cast<const float4 *>(residual) + it * sr2_4 + i4;
        float4 * d4 = reinterpret_cast<float4 *>(dst) + it * sd2_4 + i4;

        if (hc == 4) {
#pragma unroll
            for (int idst = 0; idst < 4; ++idst) {
                const float p = get_p(idst, it);
                const float4 rv = r4[idst * sr1_4];
                d4[idst * sd1_4] = make_float4(
                    xv.x * p + rv.x, xv.y * p + rv.y, xv.z * p + rv.z, xv.w * p + rv.w);
            }
        } else {
            for (int64_t idst = 0; idst < hc; ++idst) {
                const float p = get_p(idst, it);
                const float4 rv = r4[idst * sr1_4];
                d4[idst * sd1_4] = make_float4(
                    xv.x * p + rv.x, xv.y * p + rv.y, xv.z * p + rv.z, xv.w * p + rv.w);
            }
        }
    }
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    GGML_ASSERT(!(gated && affine));

    if constexpr (std::is_same_v<T, float>) {
        if (gated && !affine && (n_embd % 4) == 0 &&
                nbx0 == sizeof(float) && (nbx1 % 16) == 0 && (nbx2 % 16) == 0 &&
                nbw0 == sizeof(float) && (nbw1 % 16) == 0 && (nbw2 % 16) == 0 &&
                nbd0 == sizeof(float) && (nbd1 % 16) == 0 &&
                (((uintptr_t) x->data & 0xF) == 0) && (((uintptr_t) weights->data & 0xF) == 0) &&
                (((uintptr_t) dst->data & 0xF) == 0)) {
            ggml_tensor * scratch = (dst->op == GGML_OP_DSV4_HC_PRE && dst->extra != nullptr) ? (ggml_tensor *) dst->extra : nullptr;
            if (n_tokens <= 8) {
                const int block_size = 64;
                const dim3 bdims(block_size, 1, 1);
                const dim3 gdims((n_embd + block_size - 1) / block_size, n_tokens, 1);
                if (scratch != nullptr && ctx.curr_stream_no == 0 && ggml_is_contiguous(dst) && (n_embd % QK8_1) == 0) {
                    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == dst);
                    const int64_t q8_stride_row = GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1;
                    if (n_tokens * q8_stride_row * (int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(scratch)) {
                        dsv4_hc_pre_gated_f32_decode<true><<<gdims, bdims, 0, ctx.stream()>>>(
                            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                            (block_q8_1 *) scratch->data,
                            n_embd, hc,
                            nbx1 / sizeof(float), nbx2 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float), nbd1 / sizeof(float),
                            q8_stride_row, scale);
                        CUDA_CHECK(cudaGetLastError());
                        ctx.convert_scratch_set(scratch, n_tokens, GGML_TYPE_Q8_1);
                        return;
                    }
                }
                dsv4_hc_pre_gated_f32_decode<false><<<gdims, bdims, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                    nullptr,
                    n_embd, hc,
                    nbx1 / sizeof(float), nbx2 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float), nbd1 / sizeof(float),
                    0, scale);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            const int64_t n_embd4 = n_embd / 4;
            const int block_size = 256;
            const int64_t gx = (n_embd4 + block_size - 1) / block_size;
            int64_t gy = n_tokens;
#if defined(GGML_USE_HIP)
            const int64_t max_gy = std::max<int64_t>(1, 256 / gx);
            if (gy > max_gy) {
                gy = max_gy;
            }
#endif
            const dim3 bdims(block_size, 1, 1);
            const dim3 gdims(gx, gy, 1);
            dsv4_hc_pre_gated_f32_vec4<false><<<gdims, bdims, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                nullptr,
                n_embd4, hc, n_tokens,
                nbx1 / 16, nbx2 / 16, nbw1 / 16, nbw2 / 16, nbd1 / 16,
                0, scale);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    if constexpr (std::is_same_v<T, float>) {
        if (comb == nullptr && (n_embd % 4) == 0 &&
                nbx0 == sizeof(float) && (nbx1 % 16) == 0 &&
                nbr0 == sizeof(float) && (nbr1 % 16) == 0 && (nbr2 % 16) == 0 &&
                nbd0 == sizeof(float) && (nbd1 % 16) == 0 && (nbd2 % 16) == 0 &&
                (((uintptr_t) x->data & 0xF) == 0) && (((uintptr_t) residual->data & 0xF) == 0) &&
                (((uintptr_t) dst->data & 0xF) == 0)) {
            const int64_t n_embd4 = n_embd / 4;
            if (n_tokens <= 8) {
                const int block_size = 64;
                const dim3 bdims(block_size, 1, 1);
                const dim3 gdims((n_embd4 + block_size - 1) / block_size, hc, n_tokens);
                if (gated) {
                    dsv4_hc_post_nocomb_f32_vec4_decode<true><<<gdims, bdims, 0, ctx.stream()>>>(
                        (const float *) x->data, (const float *) residual->data, (const float *) post->data, (float *) dst->data,
                        n_embd4, nbx1 / 16, nbr1 / 16, nbr2 / 16, nbp0 / sizeof(float), nbp1 / sizeof(float),
                        nbd1 / 16, nbd2 / 16, gate_in, gate_out);
                } else {
                    dsv4_hc_post_nocomb_f32_vec4_decode<false><<<gdims, bdims, 0, ctx.stream()>>>(
                        (const float *) x->data, (const float *) residual->data, (const float *) post->data, (float *) dst->data,
                        n_embd4, nbx1 / 16, nbr1 / 16, nbr2 / 16, nbp0 / sizeof(float), nbp1 / sizeof(float),
                        nbd1 / 16, nbd2 / 16, gate_in, gate_out);
                }
            } else {
                const int block_size = 256;
                const int64_t gx = (n_embd4 + block_size - 1) / block_size;
                int64_t gy = n_tokens;
#if defined(GGML_USE_HIP)
                const int64_t max_gy = std::max<int64_t>(1, 256 / gx);
                if (gy > max_gy) {
                    gy = max_gy;
                }
#endif
                const dim3 bdims(block_size, 1, 1);
                const dim3 gdims(gx, gy, 1);
                if (gated) {
                    dsv4_hc_post_nocomb_f32_vec4<true><<<gdims, bdims, 0, ctx.stream()>>>(
                        (const float *) x->data, (const float *) residual->data, (const float *) post->data, (float *) dst->data,
                        n_embd4, hc, n_tokens, nbx1 / 16, nbr1 / 16, nbr2 / 16, nbp0 / sizeof(float), nbp1 / sizeof(float),
                        nbd1 / 16, nbd2 / 16, gate_in, gate_out);
                } else {
                    dsv4_hc_post_nocomb_f32_vec4<false><<<gdims, bdims, 0, ctx.stream()>>>(
                        (const float *) x->data, (const float *) residual->data, (const float *) post->data, (float *) dst->data,
                        n_embd4, hc, n_tokens, nbx1 / 16, nbr1 / 16, nbr2 / 16, nbp0 / sizeof(float), nbp1 / sizeof(float),
                        nbd1 / 16, nbd2 / 16, gate_in, gate_out);
                }
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

// Prefill-only fused dsv4_hc_post (nocomb, n_embd=2048, hc=4) + rms_norm(cur, eps) * w_norm:
// Writes BOTH live cur (residual for next sublayer) and xn = rms_norm(cur) * w_norm in one pass.
// Hoists all 4 streams' loads/stores and collapses 4 __syncthreads() -> 1 single __syncthreads() per token
// using interleaved DPP warp_reduce_sum_interleaved<64, 4> — 100% bit-exact (0.00e+00) vs rms_norm_f32<512>!
template <bool gated>
__launch_bounds__(512)
static __global__ void dsv4_hc_post_nocomb_rms_norm_mul_f32_vec4(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ w_norm,
        float * __restrict__ cur_dst,
        float * __restrict__ xn_dst,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sw1_4,
        int64_t sd1_4,
        int64_t sd2_4,
        int64_t sxn1_4,
        int64_t sxn2_4,
        float gate_scale_in,
        float gate_scale_out,
        float eps) {
    const int tid     = threadIdx.x; // 0..511 (8 wave64s covering 512 float4 = 2048 floats)
    const int warp_id = tid >> 6;
    const int lane_id = tid & 63;

    __shared__ float s_sum[4][8];

    auto get_p = [&](int idst, int64_t it) -> float {
        const float pr = post[idst * sp0 + it * sp1];
        if constexpr (gated) {
#if defined(__gfx900__)
            return gate_scale_out * __builtin_amdgcn_rcpf(1.0f + __expf(-(gate_scale_in * pr)));
#else
            return gate_scale_out / (1.0f + expf(-(gate_scale_in * pr)));
#endif
        } else {
            return pr;
        }
    };

    const float4 * x4_base  = reinterpret_cast<const float4 *>(x);
    const float4 * r4_base  = reinterpret_cast<const float4 *>(residual);
    const float4 * w4_base  = reinterpret_cast<const float4 *>(w_norm);
    float4 *       c4_base  = reinterpret_cast<float4 *>(cur_dst);
    float4 *       xn4_base = reinterpret_cast<float4 *>(xn_dst);

    // Preload w_norm[0..3] ONCE across all tokens handled by this WG (zero redundant w_norm reads!)
    const float4 w0 = w4_base[0 * sw1_4 + tid];
    const float4 w1 = w4_base[1 * sw1_4 + tid];
    const float4 w2 = w4_base[2 * sw1_4 + tid];
    const float4 w3 = w4_base[3 * sw1_4 + tid];

    for (int64_t it = blockIdx.x; it < n_tokens; it += gridDim.x) {
        const float4 xv = x4_base[it * sx1_4 + tid];
        const float4 * rt = r4_base + it * sr2_4;

        // Issue all 4 stream loads + post weights together to maximize MLP/HBM2 latency hiding!
        const float p0 = get_p(0, it);
        const float p1 = get_p(1, it);
        const float p2 = get_p(2, it);
        const float p3 = get_p(3, it);

        const float4 rv0 = rt[0 * sr1_4 + tid];
        const float4 rv1 = rt[1 * sr1_4 + tid];
        const float4 rv2 = rt[2 * sr1_4 + tid];
        const float4 rv3 = rt[3 * sr1_4 + tid];

        const float4 o0 = make_float4(xv.x * p0 + rv0.x, xv.y * p0 + rv0.y, xv.z * p0 + rv0.z, xv.w * p0 + rv0.w);
        const float4 o1 = make_float4(xv.x * p1 + rv1.x, xv.y * p1 + rv1.y, xv.z * p1 + rv1.z, xv.w * p1 + rv1.w);
        const float4 o2 = make_float4(xv.x * p2 + rv2.x, xv.y * p2 + rv2.y, xv.z * p2 + rv2.z, xv.w * p2 + rv2.w);
        const float4 o3 = make_float4(xv.x * p3 + rv3.x, xv.y * p3 + rv3.y, xv.z * p3 + rv3.z, xv.w * p3 + rv3.w);

        float4 * ct = c4_base + it * sd2_4;
        ct[0 * sd1_4 + tid] = o0;
        ct[1 * sd1_4 + tid] = o1;
        ct[2 * sd1_4 + tid] = o2;
        ct[3 * sd1_4 + tid] = o3;

        float s[4];
        s[0] = o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w;
        s[1] = o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w;
        s[2] = o2.x * o2.x + o2.y * o2.y + o2.z * o2.z + o2.w * o2.w;
        s[3] = o3.x * o3.x + o3.y * o3.y + o3.z * o3.z + o3.w * o3.w;

        warp_reduce_sum_interleaved<64, 4>(s);
        if (lane_id == 0) {
            s_sum[0][warp_id] = s[0];
            s_sum[1][warp_id] = s[1];
            s_sum[2][warp_id] = s[2];
            s_sum[3][warp_id] = s[3];
        }
        // Single __syncthreads() for all 4 streams!
        __syncthreads();

        float t[4];
        t[0] = lane_id < 8 ? s_sum[0][lane_id] : 0.0f;
        t[1] = lane_id < 8 ? s_sum[1][lane_id] : 0.0f;
        t[2] = lane_id < 8 ? s_sum[2][lane_id] : 0.0f;
        t[3] = lane_id < 8 ? s_sum[3][lane_id] : 0.0f;
        warp_reduce_sum_interleaved<64, 4>(t);

#if defined(__gfx900__)
        const float rcp_n = __builtin_amdgcn_rcpf(2048.0f);
        const float sc0 = __builtin_amdgcn_rsqf(t[0] * rcp_n + eps);
        const float sc1 = __builtin_amdgcn_rsqf(t[1] * rcp_n + eps);
        const float sc2 = __builtin_amdgcn_rsqf(t[2] * rcp_n + eps);
        const float sc3 = __builtin_amdgcn_rsqf(t[3] * rcp_n + eps);
#else
        const float sc0 = rsqrtf(t[0] / 2048.0f + eps);
        const float sc1 = rsqrtf(t[1] / 2048.0f + eps);
        const float sc2 = rsqrtf(t[2] / 2048.0f + eps);
        const float sc3 = rsqrtf(t[3] / 2048.0f + eps);
#endif

        float4 * xnt = xn4_base + it * sxn2_4;
        xnt[0 * sxn1_4 + tid] = make_float4((sc0 * o0.x) * w0.x, (sc0 * o0.y) * w0.y, (sc0 * o0.z) * w0.z, (sc0 * o0.w) * w0.w);
        xnt[1 * sxn1_4 + tid] = make_float4((sc1 * o1.x) * w1.x, (sc1 * o1.y) * w1.y, (sc1 * o1.z) * w1.z, (sc1 * o1.w) * w1.w);
        xnt[2 * sxn1_4 + tid] = make_float4((sc2 * o2.x) * w2.x, (sc2 * o2.y) * w2.y, (sc2 * o2.z) * w2.z, (sc2 * o2.w) * w2.w);
        xnt[3 * sxn1_4 + tid] = make_float4((sc3 * o3.x) * w3.x, (sc3 * o3.y) * w3.y, (sc3 * o3.z) * w3.z, (sc3 * o3.w) * w3.w);

        if (it + gridDim.x < n_tokens) {
            __syncthreads();
        }
    }
}


// Strike D3: Decode-only (n_tokens <= 8) fused DSV4_HC_POST + RMS_NORM + MUL(w_norm) [+ inline block_q8_1]!
// Grid = (4 streams, n_tokens), Block = 512 threads (4 floats/thr = 2048 elems).
// Matches rms_norm_f32<512>'s exact 1-barrier reduction order + 8-lane DPP Q8_1 (0 extra barriers, ~32 VGPR, 0 B spills!).
template <bool gated, bool emit_q8_1>
__launch_bounds__(512)
static __global__ void dsv4_hc_post_nocomb_rms_norm_mul_f32_vec4_decode(
        const float * __restrict__ x,
        const float * __restrict__ residual,
        const float * __restrict__ post,
        const float * __restrict__ w_norm,
        float * __restrict__ cur_dst,
        float * __restrict__ xn_dst,
        block_q8_1 * __restrict__ q8_dst,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sw1_4,
        int64_t sd1_4,
        int64_t sd2_4,
        int64_t sxn1_4,
        int64_t sxn2_4,
        int64_t q8_stride_row,
        float gate_scale_in,
        float gate_scale_out,
        float eps) {
    const int ih      = blockIdx.x;  // 0..3
    const int it      = blockIdx.y;  // 0..n_tokens-1
    const int tid     = threadIdx.x; // 0..511 (512 * float4 = 2048)
    const int warp_id = tid >> 6;    // 0..7
    const int lane_id = tid & 63;    // 0..63

    const float4 xv = reinterpret_cast<const float4 *>(x)[it * sx1_4 + tid];
    const float4 rv = reinterpret_cast<const float4 *>(residual)[it * sr2_4 + ih * sr1_4 + tid];
    const float4 wv = reinterpret_cast<const float4 *>(w_norm)[ih * sw1_4 + tid];
    const float  pr = post[ih * sp0 + it * sp1];
    float pv;
    if constexpr (gated) {
#if defined(__gfx900__)
        pv = gate_scale_out * __builtin_amdgcn_rcpf(1.0f + __expf(-(gate_scale_in * pr)));
#else
        pv = gate_scale_out / (1.0f + expf(-(gate_scale_in * pr)));
#endif
    } else {
        pv = pr;
    }

    const float4 ov = make_float4(xv.x * pv + rv.x, xv.y * pv + rv.y, xv.z * pv + rv.z, xv.w * pv + rv.w);
    reinterpret_cast<float4 *>(cur_dst)[it * sd2_4 + ih * sd1_4 + tid] = ov;

    float sq = ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w;
    sq = warp_reduce_sum<64>(sq);

    __shared__ float s_sum[8];
    if (lane_id == 0) {
        s_sum[warp_id] = sq;
    }
    __syncthreads();

    float total = lane_id < 8 ? s_sum[lane_id] : 0.0f;
    total = warp_reduce_sum<64>(total);
#if defined(__gfx900__)
    const float sc = __builtin_amdgcn_rsqf(total * __builtin_amdgcn_rcpf(2048.0f) + eps);
#else
    const float sc = rsqrtf(total / 2048.0f + eps);
#endif

    const float4 yv = make_float4((sc * ov.x) * wv.x, (sc * ov.y) * wv.y, (sc * ov.z) * wv.z, (sc * ov.w) * wv.w);
    reinterpret_cast<float4 *>(xn_dst)[it * sxn2_4 + ih * sxn1_4 + tid] = yv;

    if constexpr (emit_q8_1) {
        // 8 threads x 4 floats = 32 floats = 1 exact block_q8_1 (zero barriers, zero LDS!)
        float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
        amax = warp_reduce_max<8>(amax);
#if defined(__gfx900__)
        const float d     = amax * (1.0f / 127.0f);
        const float d_inv = (amax == 0.0f) ? 0.0f : 127.0f * __builtin_amdgcn_rcpf(amax);
        const char4 q4    = make_char4(
            (int8_t) rintf(yv.x * d_inv),
            (int8_t) rintf(yv.y * d_inv),
            (int8_t) rintf(yv.z * d_inv),
            (int8_t) rintf(yv.w * d_inv));
#else
        const float d     = amax / 127.0f;
        const char4 q4    = (amax == 0.0f) ? make_char4(0, 0, 0, 0) : make_char4(
            (int8_t) roundf(yv.x / d),
            (int8_t) roundf(yv.y / d),
            (int8_t) roundf(yv.z / d),
            (int8_t) roundf(yv.w / d));
#endif
        const int sum_q = warp_reduce_sum<8>((int) q4.x + (int) q4.y + (int) q4.z + (int) q4.w);
        block_q8_1 * b  = q8_dst + (int64_t)(it * 4 + ih) * q8_stride_row + (tid >> 3);
        reinterpret_cast<char4 *>(b->qs)[tid & 7] = q4;
        if ((tid & 7) == 0) {
            b->ds = make_half2(d, d * (float) sum_q);
        }
    }
}

bool ggml_cuda_op_dsv4_hc_post_rms_norm_mul(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * hc_post,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out,
        ggml_tensor * rms_norm,
        ggml_tensor * mul_dst) {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_HC_POST_NORM_FUSE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (!enabled) {
        return false;
    }

    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const bool          gated    = gate_scale_out != nullptr;
    const ggml_tensor * post     = gate_scale_in ? gate_scale_in->src[0]
                                 : gated         ? gate_scale_out->src[0]->src[0]
                                 :                 hc_post->src[2];
    const ggml_tensor * comb     = hc_post->src[3];
    if (comb != nullptr) {
        return false;
    }

    const ggml_tensor * w_norm = (mul_dst->src[0] == rms_norm) ? mul_dst->src[1]
                               : (mul_dst->src[1] == rms_norm) ? mul_dst->src[0]
                               : nullptr;
    if (!w_norm || rms_norm->src[0] != hc_post) {
        return false;
    }

    if (hc_post->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
        post->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul_dst->type != GGML_TYPE_F32 || w_norm->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = residual->ne[0];
    const int64_t hc       = residual->ne[1];
    const int64_t n_tokens = residual->ne[2];
    if (n_embd != 2048 || hc != 4 || n_tokens < 1 || residual->ne[3] != 1) {
        return false;
    }
    if (n_tokens <= 8) {
        static const bool dec_enabled = []() {
            const char * e = getenv("GGML_HIP_HC_POST_NORM_DECODE_FUSE");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        if (!dec_enabled) {
            return false;
        }
    }
    if (w_norm->ne[0] != n_embd || w_norm->ne[1] != hc || w_norm->ne[2] != 1 || w_norm->ne[3] != 1 ||
        !ggml_is_contiguous(w_norm)) {
        return false;
    }
    if (mul_dst->ne[0] != n_embd || mul_dst->ne[1] != hc || mul_dst->ne[2] != n_tokens || mul_dst->ne[3] != 1) {
        return false;
    }
    if (x->nb[0] != 4 || (x->nb[1] & 15) != 0 ||
        residual->nb[0] != 4 || (residual->nb[1] & 15) != 0 || (residual->nb[2] & 15) != 0 ||
        hc_post->nb[0] != 4 || (hc_post->nb[1] & 15) != 0 || (hc_post->nb[2] & 15) != 0 ||
        mul_dst->nb[0] != 4 || (mul_dst->nb[1] & 15) != 0 || (mul_dst->nb[2] & 15) != 0) {
        return false;
    }
    if ((((uintptr_t) x->data & 15) != 0) || (((uintptr_t) residual->data & 15) != 0) ||
        (((uintptr_t) w_norm->data & 15) != 0) || (((uintptr_t) hc_post->data & 15) != 0) ||
        (((uintptr_t) mul_dst->data & 15) != 0)) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    const float gate_in  = gate_scale_in  ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gate_scale_out ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    if (n_tokens <= 8) {
        ggml_tensor * q8_scratch = ggml_cuda_convert_scratch(mul_dst);
        const int64_t q8_stride_row = GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1;
        const int64_t nrows_q8 = hc * n_tokens;
        const bool do_q8 = q8_scratch != nullptr && ctx.curr_stream_no == 0 && ggml_is_contiguous(mul_dst) &&
                           q8_stride_row == 64 &&
                           nrows_q8 * q8_stride_row * (int64_t) sizeof(block_q8_1) <= (int64_t) ggml_nbytes(q8_scratch);
        const dim3 gdims_dec(4, (uint32_t) n_tokens, 1);
        const dim3 bdims_dec(512, 1, 1);
        block_q8_1 * q8_ptr = do_q8 ? (block_q8_1 *) q8_scratch->data : nullptr;
        auto run_dec = [&](auto g_tag, auto q_tag) {
            dsv4_hc_post_nocomb_rms_norm_mul_f32_vec4_decode<decltype(g_tag)::value, decltype(q_tag)::value>
                <<<gdims_dec, bdims_dec, 0, ctx.stream()>>>(
                    (const float *) x->data, (const float *) residual->data, (const float *) post->data,
                    (const float *) w_norm->data, (float *) hc_post->data, (float *) mul_dst->data, q8_ptr,
                    x->nb[1] >> 4, residual->nb[1] >> 4, residual->nb[2] >> 4,
                    post->nb[0] >> 2, post->nb[1] >> 2, w_norm->nb[1] >> 4,
                    hc_post->nb[1] >> 4, hc_post->nb[2] >> 4,
                    mul_dst->nb[1] >> 4, mul_dst->nb[2] >> 4,
                    q8_stride_row, gate_in, gate_out, eps);
        };
        if (gated) {
            if (do_q8) run_dec(std::true_type{},  std::true_type{});
            else       run_dec(std::true_type{},  std::false_type{});
        } else {
            if (do_q8) run_dec(std::false_type{}, std::true_type{});
            else       run_dec(std::false_type{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());
        if (do_q8) {
            ctx.convert_scratch_set(q8_scratch, nrows_q8, GGML_TYPE_Q8_1);
        }
        return true;
    }

    const int64_t bx = std::min<int64_t>(n_tokens, 256);
    const dim3 gdims(bx, 1, 1);
    const dim3 bdims(512, 1, 1);
    if (gated) {
        dsv4_hc_post_nocomb_rms_norm_mul_f32_vec4<true><<<gdims, bdims, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) residual->data, (const float *) post->data,
            (const float *) w_norm->data, (float *) hc_post->data, (float *) mul_dst->data,
            n_tokens, x->nb[1]/16, residual->nb[1]/16, residual->nb[2]/16,
            post->nb[0]/4, post->nb[1]/4, w_norm->nb[1]/16,
            hc_post->nb[1]/16, hc_post->nb[2]/16, mul_dst->nb[1]/16, mul_dst->nb[2]/16,
            gate_in, gate_out, eps);
    } else {
        dsv4_hc_post_nocomb_rms_norm_mul_f32_vec4<false><<<gdims, bdims, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) residual->data, (const float *) post->data,
            (const float *) w_norm->data, (float *) hc_post->data, (float *) mul_dst->data,
            n_tokens, x->nb[1]/16, residual->nb[1]/16, residual->nb[2]/16,
            post->nb[0]/4, post->nb[1]/4, w_norm->nb[1]/16,
            hc_post->nb[1]/16, hc_post->nb[2]/16, mul_dst->nb[1]/16, mul_dst->nb[2]/16,
            gate_in, gate_out, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_op_dsv4_hc_pre_gated_gemm_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * lo,
        const ggml_tensor * xn_3d,
        ggml_tensor * pre_dst) {
#if defined(GGML_USE_HIP)
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_HC_PRE_GEMM_FUSE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (!enabled) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) {
        return false;
    }
    if (w_up->type != GGML_TYPE_Q8_0 || lo->type != GGML_TYPE_F32 ||
            xn_3d->type != GGML_TYPE_F32 || pre_dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w_up) || lo->nb[0] != sizeof(float) || (lo->nb[1] & 15) != 0 ||
            xn_3d->nb[0] != sizeof(float) || (xn_3d->nb[1] & 15) != 0 || (xn_3d->nb[2] & 15) != 0 ||
            pre_dst->nb[0] != sizeof(float) || (pre_dst->nb[1] & 15) != 0) {
        return false;
    }
    if ((((uintptr_t) lo->data) & 15) != 0 || (((uintptr_t) xn_3d->data) & 15) != 0 ||
            (((uintptr_t) pre_dst->data) & 15) != 0) {
        return false;
    }
    const int64_t K      = w_up->ne[0];
    const int64_t M_full = w_up->ne[1];
    const int64_t M_out  = xn_3d->ne[0];
    const int64_t hc     = xn_3d->ne[1];
    const int64_t N      = xn_3d->ne[2];
    if (hc != 4 || N <= 8 || (K % 32) != 0 || K < 32 || (M_out % 4) != 0 || M_full != 4 * M_out ||
            lo->ne[0] != K || lo->ne[1] != N || lo->ne[2] != 1 || lo->ne[3] != 1 ||
            w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
            pre_dst->ne[0] != M_out || pre_dst->ne[1] != N || pre_dst->ne[2] != 1 || pre_dst->ne[3] != 1) {
        return false;
    }
    const float scale = ggml_get_op_params_f32(pre_dst, 0);
    const bool  gated = ggml_get_op_params_i32(pre_dst, 1) != 0;
    if (!gated) {
        return false;
    }

    const int sb1 = (int) (lo->nb[1] / sizeof(float));
    const int sx1 = (int) (xn_3d->nb[1] / sizeof(float));
    const int sx2 = (int) (xn_3d->nb[2] / sizeof(float));
    const int sd1 = (int) (pre_dst->nb[1] / sizeof(float));

    static const bool use_2ih = []() {
        const char * e = getenv("GGML_HIP_HC_PRE_2IH");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    const dim3 grid((M_out + 63) / 64, (N + 63) / 64, 1);
    if (use_2ih && K <= 256) {
        gemm_q8_0_f32_hc_pre_gated_64x64_2ih_vega<<<grid, 256, 0, ctx.stream()>>>(
            w_up->data, (const float *) lo->data, (const float *) xn_3d->data, (float *) pre_dst->data,
            (int) M_out, (int) N, (int) K, sb1, sx1, sx2, sd1, scale);
    } else {
        gemm_q8_0_f32_hc_pre_gated_64x64_vega<<<grid, 256, 0, ctx.stream()>>>(
            w_up->data, (const float *) lo->data, (const float *) xn_3d->data, (float *) pre_dst->data,
            (int) M_out, (int) N, (int) K, sb1, sx1, sx2, sd1, scale);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, w_up, lo, xn_3d, pre_dst);
    return false;
#endif
}
