#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "common-reduce.cuh"
#include "quantize-types.cuh"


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
