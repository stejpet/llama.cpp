#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

// T: the type of the input and the result, the weights and the bias are F32
template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv(const T * src0_ptr, const float * src1_ptr,
                                const float * bias_ptr,
                                const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                T * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    T           * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = ggml_cuda_cast<float>(x_block[tid * stride_x + j]);
            }
        } else {
            x[(i - 1) % d_conv] = ggml_cuda_cast<float>(x_block[tid * stride_x + i + d_conv - 1]);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token(const T * __restrict__ src0, const float * __restrict__ src1,
                                           const float * __restrict__ bias,
                                           const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                           const int src1_nb1, T * __restrict__ dst, const int dst_nb0,
                                           const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);
    const int n_cols   = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    // Load weights & bias into registers ONCE across all z-chunks
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }
    const float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    const int64_t n_chunks = (n_t + split_n_t - 1) / split_n_t;
    for (int64_t bidz = blockIdx.z; bidz < n_chunks; bidz += gridDim.z) {
        const T * x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                         bidz * split_n_t * src0_nb0);
        T *       y_block =
            (T *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);
        const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);

        constexpr int load_cols   = d_conv - 1 + split_n_t;
        constexpr int total_elems = split_d_inner * load_cols;
        int row = tid / load_cols;
        int col = tid % load_cols;
#pragma unroll 1
        for (int idx = 0; idx < total_elems; idx += split_d_inner) {
            if (row < (int)split_d_inner) {
                smem[row * n_cols + col] = ggml_cuda_cast<float>(x_block[row * stride_x + col]);
            }

            col += split_d_inner;
            row += col / load_cols;
            col  = col % load_cols;
            if ((size_t) idx >= total_elems - tid - split_d_inner) {
                break;
            }
        }
        __syncthreads();

        for (int64_t i = 0; i < local_n_t; i++) {
            float sumf = 0.0f;
#pragma unroll
            for (size_t j = 0; j < d_conv; j++) {
                sumf += smem[tid * n_cols + i + j] * w[j];
            }
            sumf += b;
            float out = sumf;
            if constexpr (apply_silu) {
#if defined(__gfx900__)
                out = sumf * __builtin_amdgcn_rcpf(1.0f + __expf(-sumf));
#else
                out = ggml_cuda_op_silu_single(sumf);
#endif
            }
            y_block[i * stride_y + tid] = ggml_cuda_cast<T>(out);
        }
        if (bidz + gridDim.z < n_chunks) {
            __syncthreads();
        }
    }
}

// the arithmetic of ssm_conv<T, true, ...>, column k of [window | x] is read from where it is stored
// the window is rounded to T as the copy of the state to T does
static constexpr int64_t conv_state_seg = 64;

template <typename T, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state(const ggml_cuda_ssm_conv_state<T> args, const float * w_ptr, const int src1_nb1,
                                      T * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t t_begin = (int64_t) blockIdx.z * conv_state_seg;
    const int64_t t_end   = min(n_t, t_begin + conv_state_seg);
    if (t_begin >= n_t) {
        return;
    }

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const T *     x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // only tile 0 reads window columns, and reads them before writing the state store
    float win[d_conv - 1];
    if (t_begin == 0) {
#pragma unroll
        for (size_t j = 0; j < d_conv - 1; j++) {
            const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
            win[j] = ggml_cuda_cast<float>(ggml_cuda_cast<T>(s_seq[jc * args.state_sj]));
        }
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : ggml_cuda_cast<float>(x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st]);
    };

    const float b = 0.0f;

    for (int64_t i = t_begin; i < t_end; i++) {
        float sumf = 0.0f;

        if (i == t_begin) {
            for (size_t j = 0; j < d_conv; j++) {
                x[(i + j) % d_conv] = col(i + j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(ggml_cuda_op_silu_single(sumf));
    }

    if (t_begin > 0) {
        return;
    }
    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

#if defined(GGML_USE_HIP)
// High-throughput prefill fused ssm_conv + silu reading [state | x] directly in [C, n_t, S] layout (n_t > 32):
// Eliminates concat_dim0_transpose_src1_u32_flat (36.1 ms) + 16 MB temp buffer + ssm_conv_long_token (43.1 ms)!
// Zero LDS, 100% coalesced channel-major reads & writes, race-free via stream-ordered ssm_conv_state_store_f32 epilogue.
template <size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_state_long_f32(
        const ggml_cuda_ssm_conv_state<float> args,
        const float * __restrict__ w_ptr,
        const int src1_nb1,
        float * __restrict__ dst,
        const int dst_nb1,
        const int dst_nb2,
        const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / (int) sizeof(float);
    const int stride_y = dst_nb1  / (int) sizeof(float);

    const float * w_block = w_ptr + c * stride_w;
    const float w0 = w_block[0];
    const float w1 = w_block[1];
    const float w2 = w_block[2];
    const float w3 = w_block[3];

    const float * s_seq = args.state + bidx * args.state_ss + c * args.state_sc;
    const int32_t * cols_seq = args.cols ? args.cols + bidx * args.cols_ss : nullptr;
    const float * x_seq = args.x + bidx * args.x_ss + c;
    float * y_seq = (float *) ((char *) dst + bidx * dst_nb2) + c;

    auto read_hist = [&](int64_t j) -> float {
        const int64_t sj = cols_seq ? (int64_t) cols_seq[j] : j;
        return s_seq[sj * args.state_sj];
    };

    const int64_t n_chunks = (n_t + split_n_t - 1) / split_n_t;
    for (int64_t bidz = blockIdx.z; bidz < n_chunks; bidz += gridDim.z) {
        const int64_t t0 = bidz * split_n_t;
        const int64_t t1 = min(t0 + split_n_t, n_t);

        float x0, x1, x2;
        if (t0 == 0) {
            x0 = read_hist(0);
            x1 = read_hist(1);
            x2 = read_hist(2);
        } else {
            x0 = x_seq[(t0 - 3) * args.x_st];
            x1 = x_seq[(t0 - 2) * args.x_st];
            x2 = x_seq[(t0 - 1) * args.x_st];
        }

        for (int64_t t = t0; t < t1; ++t) {
            const float x3 = x_seq[t * args.x_st];
            const float sumf = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
#if defined(__gfx900__)
            const float out = sumf * __builtin_amdgcn_rcpf(1.0f + __expf(-sumf));
#else
            const float out = ggml_cuda_op_silu_single(sumf);
#endif
            y_seq[t * stride_y] = out;
            x0 = x1;
            x1 = x2;
            x2 = x3;
        }
    }
}


template <size_t threads, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_state_long_f32_vec4(
        const ggml_cuda_ssm_conv_state<float> args,
        const float * __restrict__ w_ptr,
        const int src1_nb1,
        float * __restrict__ dst,
        const int dst_nb1,
        const int dst_nb2,
        const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int64_t c4 = (int64_t) bidy * threads + tid;
    const int64_t c0 = c4 * 4;

    const int stride_w = src1_nb1 / (int) sizeof(float);
    const int64_t x_st4 = args.x_st >> 2;
    const int64_t y_st4 = (dst_nb1 / (int) sizeof(float)) >> 2;

    float4 w0, w1, w2, w3;
    if (stride_w == 4 && (((uintptr_t) w_ptr & 15) == 0)) {
        const float4 * w4p = reinterpret_cast<const float4 *>(w_ptr);
        const float4 wc0 = w4p[c0 + 0];
        const float4 wc1 = w4p[c0 + 1];
        const float4 wc2 = w4p[c0 + 2];
        const float4 wc3 = w4p[c0 + 3];
        w0 = make_float4(wc0.x, wc1.x, wc2.x, wc3.x);
        w1 = make_float4(wc0.y, wc1.y, wc2.y, wc3.y);
        w2 = make_float4(wc0.z, wc1.z, wc2.z, wc3.z);
        w3 = make_float4(wc0.w, wc1.w, wc2.w, wc3.w);
    } else {
        const float * wb0 = w_ptr + (c0 + 0) * stride_w;
        const float * wb1 = w_ptr + (c0 + 1) * stride_w;
        const float * wb2 = w_ptr + (c0 + 2) * stride_w;
        const float * wb3 = w_ptr + (c0 + 3) * stride_w;
        w0 = make_float4(wb0[0], wb1[0], wb2[0], wb3[0]);
        w1 = make_float4(wb0[1], wb1[1], wb2[1], wb3[1]);
        w2 = make_float4(wb0[2], wb1[2], wb2[2], wb3[2]);
        w3 = make_float4(wb0[3], wb1[3], wb2[3], wb3[3]);
    }

    const float4 * x_seq4 = reinterpret_cast<const float4 *>(args.x + bidx * args.x_ss) + c4;
    float4 * y_seq4 = reinterpret_cast<float4 *>((char *) dst + bidx * dst_nb2) + c4;

    const float * s_base = args.state + bidx * args.state_ss;
    const int32_t * cols_seq = args.cols ? args.cols + bidx * args.cols_ss : nullptr;
    auto read_hist4 = [&](int64_t j) -> float4 {
        const int64_t sj = (cols_seq ? (int64_t) cols_seq[j] : j) * args.state_sj;
        return make_float4(
            s_base[(c0 + 0) * args.state_sc + sj],
            s_base[(c0 + 1) * args.state_sc + sj],
            s_base[(c0 + 2) * args.state_sc + sj],
            s_base[(c0 + 3) * args.state_sc + sj]);
    };

    auto fast_silu = [](float v) -> float {
#if defined(__gfx900__)
        return v * __builtin_amdgcn_rcpf(1.0f + __expf(-v));
#else
        return ggml_cuda_op_silu_single(v);
#endif
    };

    const int64_t n_chunks = (n_t + split_n_t - 1) / split_n_t;
    for (int64_t bidz = blockIdx.z; bidz < n_chunks; bidz += gridDim.z) {
        const int64_t t0 = bidz * split_n_t;
        const int64_t t1 = min(t0 + split_n_t, n_t);

        float4 x0, x1, x2;
        if (t0 == 0) {
            x0 = read_hist4(0);
            x1 = read_hist4(1);
            x2 = read_hist4(2);
        } else {
            x0 = x_seq4[(t0 - 3) * x_st4];
            x1 = x_seq4[(t0 - 2) * x_st4];
            x2 = x_seq4[(t0 - 1) * x_st4];
        }

        for (int64_t t = t0; t < t1; ++t) {
            const float4 x3 = x_seq4[t * x_st4];
            const float s0 = x0.x * w0.x + x1.x * w1.x + x2.x * w2.x + x3.x * w3.x;
            const float s1 = x0.y * w0.y + x1.y * w1.y + x2.y * w2.y + x3.y * w3.y;
            const float s2 = x0.z * w0.z + x1.z * w1.z + x2.z * w2.z + x3.z * w3.z;
            const float s3 = x0.w * w0.w + x1.w * w1.w + x2.w * w2.w + x3.w * w3.w;
            y_seq4[t * y_st4] = make_float4(fast_silu(s0), fast_silu(s1), fast_silu(s2), fast_silu(s3));
            x0 = x1;
            x1 = x2;
            x2 = x3;
        }
    }
}

template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_store_f32(
        const ggml_cuda_ssm_conv_state<float> args,
        const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const float * x_seq = args.x + bidx * args.x_ss + c;
    float * store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t x_first = n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; ++k) {
        store[k * args.store_sj] = x_seq[(x_first + k) * args.x_st];
    }
}

#endif

template <typename T>
void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state<T> & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(n_t <= conv_state_seg || args.n_dst <= n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->nb[0] == sizeof(T));

#if defined(GGML_USE_HIP)
    if constexpr (std::is_same_v<T, float>) {
        static const bool ssm_prefill_fuse = []() {
            const char * e = getenv("GGML_HIP_SSM_CONV_PREFILL_FUSE");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        if (ssm_prefill_fuse && n_t > 32 && n_t >= args.n_dst) {
            constexpr int64_t split_n_t = 32;
            const int64_t ny_store = nr / threads;
            const dim3 blocks_store(n_s, ny_store, 1);
            const bool can_vec4 = (nr % 256 == 0) &&
                                  ((args.x_st & 3) == 0) && ((args.x_ss & 3) == 0) &&
                                  ((silu_dst->nb[1] & 15) == 0) && ((silu_dst->nb[2] & 15) == 0) &&
                                  ((((uintptr_t) args.x) & 15) == 0) &&
                                  ((((uintptr_t) silu_dst->data) & 15) == 0);
            if (can_vec4) {
                constexpr int v_threads = 64;
                const int64_t ny_v = nr / (v_threads * 4);
                const int64_t nz_v = (n_t + split_n_t - 1) / split_n_t;
                const dim3 blocks_conv_v(n_s, ny_v, nz_v);
                ssm_conv_state_long_f32_vec4<v_threads, 4, split_n_t><<<blocks_conv_v, v_threads, 0, ctx.stream()>>>(
                    args, (const float *) conv_w->data, (int) conv_w->nb[1],
                    (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
            } else {
                const int64_t nz = (n_t + split_n_t - 1) / split_n_t;
                const dim3 blocks_conv(n_s, ny_store, nz);
                ssm_conv_state_long_f32<threads, 4, split_n_t><<<blocks_conv, threads, 0, ctx.stream()>>>(
                    args, (const float *) conv_w->data, (int) conv_w->nb[1],
                    (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
            }
            ssm_conv_state_store_f32<threads, 4><<<blocks_store, threads, 0, ctx.stream()>>>(args, n_t);
            return;
        }
    }
#endif
    const dim3 blocks(n_s, nr / threads, (n_t + conv_state_seg - 1) / conv_state_seg);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state<T, threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (T *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

template void ggml_cuda_op_ssm_conv_state<float>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<float> &, const ggml_tensor *, ggml_tensor *);
template void ggml_cuda_op_ssm_conv_state<nv_bfloat16>(ggml_backend_cuda_context &, const ggml_cuda_ssm_conv_state<nv_bfloat16> &, const ggml_tensor *, ggml_tensor *);

template <typename T, bool apply_silu>
static void ssm_conv_cuda(const T * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                          const int src0_nb2, const int src1_nb1, T * dst, const int dst_nb0, const int dst_nb1,
                          const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                          const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv<T, apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            const int64_t ny = (nr + threads - 1) / threads;
            int64_t       nz = (n_t + split_n_t - 1) / split_n_t;
#if defined(GGML_USE_HIP)
            const int64_t max_nz = std::max<int64_t>(1, 256 / std::max<int64_t>(1, n_s * ny));
            if (nz > max_nz) {
                nz = max_nz;
            }
#endif
            dim3          blocks(n_s, ny, nz);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token<T, apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * ggml_element_size(src0));

    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == src0->type);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        const T * src0_d = (const T *) src0->data;
        T *       dst_d  = (T *) out->data;
        if (fuse_silu) {
            ssm_conv_cuda<T, true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                   out->nb[2], nc, nr, n_t, n_s, stream);
        } else {
            ssm_conv_cuda<T, false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                    out->nb[2], nc, nr, n_t, n_s, stream);
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}
