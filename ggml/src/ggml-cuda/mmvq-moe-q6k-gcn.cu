// Dedicated gfx900/GCN wave64 Q6_K MoE fused gate+up kernels for n_tokens = 2..4.
// Split up/gate loops achieve 48 VGPR (20 waves/CU, 0 spills) + inline exact expert dedup.
// Lives in its own translation unit to avoid perturbing mmvq.cu code layout.

#include "common.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "vecdotq.cuh"

#if defined(GGML_USE_HIP)

#include <cstdlib>

// Load one block_q6_K once from HBM2 and dot against TWO Q8_1 vectors (streaming y0, y1 from L1).
static __device__ __forceinline__ void q6k_dot_x2(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ bq8_0,
        const block_q8_1 * __restrict__ bq8_1,
        const int kbx,
        const int iqs,
        float & acc0,
        float & acc1) {
    const block_q6_K * bq6_K = (const block_q6_K *) vbq + kbx;
    const int bq8_offset   = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_base      = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 4));
    const int qs_idx       = iqs % QI8_1;

    const block_q8_1 & ya0 = bq8_0[bq8_offset + 0];
    const block_q8_1 & ya1 = bq8_0[bq8_offset + 2];
    const block_q8_1 & yb0 = bq8_1[bq8_offset + 0];
    const block_q8_1 & yb1 = bq8_1[bq8_offset + 2];

    int sa0 = 0, sa1 = 0, sb0 = 0, sb1 = 0;

#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        const int vl = get_int_b4(bq6_K->ql, iqs + j);
        const int vh = get_int_b4(bq6_K->qh, qh_base + j) >> vh_shift;
        {
            const uint32_t q6_u = (uint32_t)((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int)((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa0 = ggml_cuda_dp4a(q6_s, get_int_b4(ya0.qs, qs_idx + j), sa0);
            sb0 = ggml_cuda_dp4a(q6_s, get_int_b4(yb0.qs, qs_idx + j), sb0);
        }
        {
            const uint32_t q6_u = (uint32_t)(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int)((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa1 = ggml_cuda_dp4a(q6_s, get_int_b4(ya1.qs, qs_idx + j), sa1);
            sb1 = ggml_cuda_dp4a(q6_s, get_int_b4(yb1.qs, qs_idx + j), sb1);
        }
    }

    const int sc0 = bq6_K->scales[scale_offset];
    const int sc1 = bq6_K->scales[scale_offset + 4];
    const float d = __half2float(bq6_K->d);
    acc0 += d * (__low2float(ya0.ds) * (float)(sa0 * sc0) + __low2float(ya1.ds) * (float)(sa1 * sc1));
    acc1 += d * (__low2float(yb0.ds) * (float)(sb0 * sc0) + __low2float(yb1.ds) * (float)(sb1 * sc1));
}

template <int nwarps_y, int min_waves_eu>
__launch_bounds__(64 * nwarps_y, min_waves_eu)
static __global__ void mul_mat_vec_q6_K_moe_gate_up_n2_split_wave64(
        const void * __restrict__ vx_up,
        const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint3 nchannels_y,
        const uint32_t nchannels_dst,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_dst,
        const uint32_t stride_col_dst,
        const uint32_t ids_stride) {
    const uint32_t row = blockIdx.x * nwarps_y + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }
    const uint32_t token       = blockIdx.z;
    const uint32_t channel_dst = blockIdx.y;
    const int      lane        = threadIdx.x;

    const int32_t expert_id = ids[(size_t) token * ids_stride + channel_dst];
    if (expert_id < 0) {
        if (lane == 0) {
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    int match_ch1 = -1;
    if (token == 1) {
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            if (ids[c] == expert_id) {
                return;
            }
        }
    } else {
        const int32_t * ids1 = ids + ids_stride;
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            if (ids1[c] == expert_id) {
                match_ch1 = (int) c;
                break;
            }
        }
    }

    const int kbx_start        = lane >> 4;
    const int kqs              = 2 * (lane & 15);
    const int blocks_per_row_x = (int)(ncols_x / QK_K);
    const int kbx_base         = (int)((size_t) expert_id * stride_channel_x + (size_t) row * stride_row_x);

    const uint32_t cy0 = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * ye0 = vy + (size_t) token * stride_col_y + (size_t) cy0 * stride_channel_y;

    if (match_ch1 < 0) {
        float sum_up = 0.0f;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            sum_up += vec_dot_q6_K_q8_1(vx_up, ye0 + kbx * (QK_K / QK8_1), kbx_base + kbx, kqs);
        }
        sum_up = warp_reduce_sum<64, true>(sum_up);

        float sum_gate = 0.0f;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            sum_gate += vec_dot_q6_K_q8_1(vx_gate, ye0 + kbx * (QK_K / QK8_1), kbx_base + kbx, kqs);
        }
        sum_gate = warp_reduce_sum<64, true>(sum_gate);

        if (lane == 0) {
            const float g_act = sum_gate / (1.0f + exp2f(-sum_gate * 1.4426950408889634f));
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g_act * sum_up;
        }
    } else {
        const uint32_t cy1 = fastmodulo((uint32_t) match_ch1, nchannels_y);
        const block_q8_1 * ye1 = vy + (size_t) stride_col_y + (size_t) cy1 * stride_channel_y;

        float sum_up0 = 0.0f, sum_up1 = 0.0f;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            const int y_off = kbx * (QK_K / QK8_1);
            q6k_dot_x2(vx_up, ye0 + y_off, ye1 + y_off, kbx_base + kbx, kqs, sum_up0, sum_up1);
        }
        sum_up0 = warp_reduce_sum<64, true>(sum_up0);
        sum_up1 = warp_reduce_sum<64, true>(sum_up1);

        float sum_gt0 = 0.0f, sum_gt1 = 0.0f;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            const int y_off = kbx * (QK_K / QK8_1);
            q6k_dot_x2(vx_gate, ye0 + y_off, ye1 + y_off, kbx_base + kbx, kqs, sum_gt0, sum_gt1);
        }
        sum_gt0 = warp_reduce_sum<64, true>(sum_gt0);
        sum_gt1 = warp_reduce_sum<64, true>(sum_gt1);

        if (lane == 0) {
            const float g0 = sum_gt0 / (1.0f + exp2f(-sum_gt0 * 1.4426950408889634f));
            const float g1 = sum_gt1 / (1.0f + exp2f(-sum_gt1 * 1.4426950408889634f));
            dst[(size_t) channel_dst * stride_channel_dst + row] = g0 * sum_up0;
            dst[(size_t) stride_col_dst + (size_t) match_ch1 * stride_channel_dst + row] = g1 * sum_up1;
        }
    }
}

template <int nwarps_y>
__launch_bounds__(64 * nwarps_y, 4)
static __global__ void mul_mat_vec_q6_K_moe_gate_up_n34_split_wave64(
        const void * __restrict__ vx_up,
        const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint3 nchannels_y,
        const uint32_t nchannels_dst,
        const uint32_t ncols_dst,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_dst,
        const uint32_t stride_col_dst,
        const uint32_t ids_stride) {
    const uint32_t row = blockIdx.x * nwarps_y + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t token       = blockIdx.z;
    const int      lane        = threadIdx.x;

    const int32_t expert_id = ids[(size_t) token * ids_stride + channel_dst];
    if (expert_id < 0) {
        if (lane == 0) {
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    int earlier_cnt = 0;
    for (uint32_t t = 0; t < token; ++t) {
        const int32_t * idst = ids + (size_t) t * ids_stride;
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            if (idst[c] == expert_id) {
                ++earlier_cnt;
                break;
            }
        }
    }
    if ((earlier_cnt & 1) != 0) {
        return;
    }
    int match_tok = -1, match_ch = -1;
    for (uint32_t t = token + 1; t < ncols_dst; ++t) {
        const int32_t * idst = ids + (size_t) t * ids_stride;
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            if (idst[c] == expert_id) {
                match_tok = (int) t;
                match_ch  = (int) c;
                break;
            }
        }
        if (match_tok >= 0) break;
    }

    const int kbx_start        = lane >> 4;
    const int kqs              = 2 * (lane & 15);
    const int blocks_per_row_x = (int)(ncols_x / QK_K);
    const int kbx_base         = (int)((size_t) expert_id * stride_channel_x + (size_t) row * stride_row_x);

    const uint32_t cy0 = fastmodulo(channel_dst, nchannels_y);
    const block_q8_1 * ye0 = vy + (size_t) token * stride_col_y + (size_t) cy0 * stride_channel_y;

    if (match_tok < 0) {
        float sum_up = 0.0f;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            sum_up += vec_dot_q6_K_q8_1(vx_up, ye0 + kbx * (QK_K / QK8_1), kbx_base + kbx, kqs);
        }
        sum_up = warp_reduce_sum<64, true>(sum_up);

        float sum_gate = 0.0f;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            sum_gate += vec_dot_q6_K_q8_1(vx_gate, ye0 + kbx * (QK_K / QK8_1), kbx_base + kbx, kqs);
        }
        sum_gate = warp_reduce_sum<64, true>(sum_gate);

        if (lane == 0) {
            const float g_act = sum_gate / (1.0f + exp2f(-sum_gate * 1.4426950408889634f));
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g_act * sum_up;
        }
    } else {
        const uint32_t cy1 = fastmodulo((uint32_t) match_ch, nchannels_y);
        const block_q8_1 * ye1 = vy + (size_t) match_tok * stride_col_y + (size_t) cy1 * stride_channel_y;

        float sum_up0 = 0.0f, sum_up1 = 0.0f;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            const int y_off = kbx * (QK_K / QK8_1);
            q6k_dot_x2(vx_up, ye0 + y_off, ye1 + y_off, kbx_base + kbx, kqs, sum_up0, sum_up1);
        }
        sum_up0 = warp_reduce_sum<64, true>(sum_up0);
        sum_up1 = warp_reduce_sum<64, true>(sum_up1);

        float sum_gt0 = 0.0f, sum_gt1 = 0.0f;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            const int y_off = kbx * (QK_K / QK8_1);
            q6k_dot_x2(vx_gate, ye0 + y_off, ye1 + y_off, kbx_base + kbx, kqs, sum_gt0, sum_gt1);
        }
        sum_gt0 = warp_reduce_sum<64, true>(sum_gt0);
        sum_gt1 = warp_reduce_sum<64, true>(sum_gt1);

        if (lane == 0) {
            const float g0 = sum_gt0 / (1.0f + exp2f(-sum_gt0 * 1.4426950408889634f));
            const float g1 = sum_gt1 / (1.0f + exp2f(-sum_gt1 * 1.4426950408889634f));
            dst[(size_t) token     * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g0 * sum_up0;
            dst[(size_t) match_tok * stride_col_dst + (size_t) match_ch    * stride_channel_dst + row] = g1 * sum_up1;
        }
    }
}

bool ggml_hip_launch_q6_K_moe_gate_up_dedup(
        const void * vx_up,
        const void * vx_gate,
        const void * vy,
        const int32_t * ids,
        float * dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint3 nchannels_y,
        const uint32_t nchannels_dst,
        const uint32_t ncols_dst,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_dst,
        const uint32_t stride_col_dst,
        const uint32_t ids_stride,
        cudaStream_t stream) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_MOE_Q6K_V2");
        return !(env != nullptr && atoi(env) == 0);
    }();
    if (!enabled || ncols_dst < 2 || ncols_dst > 4) {
        return false;
    }

    constexpr int nwarps_y = 4;
    const dim3 bdims(64, nwarps_y, 1);
    const dim3 gdims((nrows_x + nwarps_y - 1) / nwarps_y, nchannels_dst, ncols_dst);

    if (ncols_dst == 2) {
        mul_mat_vec_q6_K_moe_gate_up_n2_split_wave64<nwarps_y, 5><<<gdims, bdims, 0, stream>>>(
            vx_up, vx_gate, (const block_q8_1 *) vy, ids, dst,
            ncols_x, nrows_x, nchannels_y, nchannels_dst,
            stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
            stride_channel_dst, stride_col_dst, ids_stride);
    } else {
        mul_mat_vec_q6_K_moe_gate_up_n34_split_wave64<nwarps_y><<<gdims, bdims, 0, stream>>>(
            vx_up, vx_gate, (const block_q8_1 *) vy, ids, dst,
            ncols_x, nrows_x, nchannels_y, nchannels_dst, ncols_dst,
            stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
            stride_channel_dst, stride_col_dst, ids_stride);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // GGML_USE_HIP
