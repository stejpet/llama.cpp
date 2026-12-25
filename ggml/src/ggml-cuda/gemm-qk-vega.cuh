#pragma once

// Fused Vega 10 (gfx900) Rapid Packed Math (v_pk_fma_f16 + v_mad_mix_f32)
// Q4_K / Q5_K / Q6_K x F32 -> F32 GEMM.
// Eliminates dequantize_block_q*_K + convert_unary + rocBLAS + temp FP16 VRAM allocations.
// Kill switch: GGML_HIP_GEMM_QK_VEGA=0 (default 1).
// Max N knob : GGML_HIP_GEMM_QK_VEGA_MAX_N (default 32).

#if defined(GGML_USE_HIP)

#include "common.cuh"
#include "common-math.cuh"
#include "ggml-common.h"

#include <cstdlib>
#include <cstring>

#if defined(__gfx900__)
static __device__ __forceinline__ half2 qkg_u32_to_h2(const uint32_t u) {
    union { uint32_t u32; half2 h2; } v;
    v.u32 = u;
    return v.h2;
}

static __device__ __forceinline__ half2 qkg_pkrtz(const float a, const float b) {
    union { decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f)) v; half2 h; } r;
    r.v = __builtin_amdgcn_cvt_pkrtz(a, b);
    return r.h;
}

#if defined(__gfx900__)
static __device__ __forceinline__ uint4 qkg_load_u4_a2(const void * ptr) {
    uint4 v;
    asm("global_load_dwordx4 %0, %1, off" : "=v"(v) : "v"(ptr));
    return v;
}
static __device__ __forceinline__ uint2 qkg_load_u2_a2(const void * ptr) {
    uint2 v;
    asm("global_load_dwordx2 %0, %1, off" : "=v"(v) : "v"(ptr));
    return v;
}
#endif

static __device__ __forceinline__ uint2 qkg_load_u2_b2(const void * ptr) {
    const uint16_t * p = reinterpret_cast<const uint16_t *>(ptr);
    return make_uint2((uint32_t) p[0] | ((uint32_t) p[1] << 16), (uint32_t) p[2] | ((uint32_t) p[3] << 16));
}

static __device__ __forceinline__ uint4 qkg_load_u4_b2(const void * ptr) {
    const uint16_t * p = reinterpret_cast<const uint16_t *>(ptr);
    const uint32_t w0 = (uint32_t) p[0] | ((uint32_t) p[1] << 16);
    const uint32_t w1 = (uint32_t) p[2] | ((uint32_t) p[3] << 16);
    const uint32_t w2 = (uint32_t) p[4] | ((uint32_t) p[5] << 16);
    const uint32_t w3 = (uint32_t) p[6] | ((uint32_t) p[7] << 16);
    return make_uint4(w0, w1, w2, w3);
}

static __device__ __forceinline__ void qkg_decode_dm_sb(const uint4 hdr, const int sb, half2 & dh, half2 & mh) {
    half2 dm_h;
    memcpy(&dm_h, &hdr.x, 4);
    const float2 dm = __half22float2(dm_h);
    const uint32_t w0 = hdr.y, w1 = hdr.z, w2 = hdr.w;
    uint32_t sc, m;
    if (sb < 4) {
        const int sh = sb * 8;
        sc = (w0 >> sh) & 63u;
        m  = (w1 >> sh) & 63u;
    } else {
        const int sh = (sb - 4) * 8;
        sc = ((w2 >> sh) & 0xFu) | (((w0 >> (sh + 6)) & 3u) << 4);
        m  = ((w2 >> (sh + 4)) & 0xFu) | (((w1 >> (sh + 6)) & 3u) << 4);
    }
    dh = __float2half2_rn(dm.x * (float) sc);
    mh = __float2half2_rn(-dm.y * (float) m);
}

static __device__ __forceinline__ void qkg_dequant_q5k_8_dm(
        const uint2 qs, const uint2 qh, const half2 dh, const half2 mh, const int sb, half2 out[4]) {
    const int sh_lo = (sb & 1) << 2;
    const uint32_t q0 = ((qs.x >> sh_lo) & 0x0F0F0F0Fu) | (((qh.x >> sb) & 0x01010101u) << 4);
    const uint32_t q1 = ((qs.y >> sh_lo) & 0x0F0F0F0Fu) | (((qh.y >> sb) & 0x01010101u) << 4);
    const half2 h1024 = __float2half2_rn(-1024.0f);
    out[0] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05010500u)), h1024), dh, mh);
    out[1] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05030502u)), h1024), dh, mh);
    out[2] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05010500u)), h1024), dh, mh);
    out[3] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05030502u)), h1024), dh, mh);
}

static __device__ __forceinline__ void qkg_dequant_q4k_8_dm(
        const uint2 qs, const half2 dh, const half2 mh, const int sb, half2 out[4]) {
    const int sh_lo = (sb & 1) << 2;
    const uint32_t q0 = (qs.x >> sh_lo) & 0x0F0F0F0Fu;
    const uint32_t q1 = (qs.y >> sh_lo) & 0x0F0F0F0Fu;
    const half2 h1024 = __float2half2_rn(-1024.0f);
    out[0] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05010500u)), h1024), dh, mh);
    out[1] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05030502u)), h1024), dh, mh);
    out[2] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05010500u)), h1024), dh, mh);
    out[3] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05030502u)), h1024), dh, mh);
}

static __device__ __forceinline__ void qkg_dequant_q5k_8(
        const uint2 qs, const uint2 qh, const uint4 hdr, const int sb, half2 out[4]) {
    half2 dh, mh;
    qkg_decode_dm_sb(hdr, sb, dh, mh);
    const int sh_lo = (sb & 1) << 2;
    const uint32_t q0 = ((qs.x >> sh_lo) & 0x0F0F0F0Fu) | (((qh.x >> sb) & 0x01010101u) << 4);
    const uint32_t q1 = ((qs.y >> sh_lo) & 0x0F0F0F0Fu) | (((qh.y >> sb) & 0x01010101u) << 4);
    const half2 h1024 = __float2half2_rn(-1024.0f);
    out[0] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05010500u)), h1024), dh, mh);
    out[1] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05030502u)), h1024), dh, mh);
    out[2] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05010500u)), h1024), dh, mh);
    out[3] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05030502u)), h1024), dh, mh);
}

static __device__ __forceinline__ void qkg_dequant_q4k_8(
        const uint2 qs, const uint4 hdr, const int sb, half2 out[4]) {
    half2 dh, mh;
    qkg_decode_dm_sb(hdr, sb, dh, mh);
    const int sh_lo = (sb & 1) << 2;
    const uint32_t q0 = (qs.x >> sh_lo) & 0x0F0F0F0Fu;
    const uint32_t q1 = (qs.y >> sh_lo) & 0x0F0F0F0Fu;
    const half2 h1024 = __float2half2_rn(-1024.0f);
    out[0] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05010500u)), h1024), dh, mh);
    out[1] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05030502u)), h1024), dh, mh);
    out[2] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05010500u)), h1024), dh, mh);
    out[3] = __hfma2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05030502u)), h1024), dh, mh);
}

static __device__ __forceinline__ void qkg_cvt_f32_8(const float4 v0, const float4 v1, half2 out[4]) {
    out[0] = qkg_pkrtz(v0.x, v0.y);
    out[1] = qkg_pkrtz(v0.z, v0.w);
    out[2] = qkg_pkrtz(v1.x, v1.y);
    out[3] = qkg_pkrtz(v1.z, v1.w);
}

static __device__ __forceinline__ void qkg_swizzle_tile(int & bx, int & by, const int grid_m, const int grid_n) {
    constexpr int GROUP_M = 8;
    const int linear = blockIdx.y * grid_m + blockIdx.x;
    const int blocks_per_group = GROUP_M * grid_n;
    const int group_id = linear / blocks_per_group;
    const int first_m = group_id * GROUP_M;
    const int gm = min(grid_m - first_m, GROUP_M);
    const int rem = linear - group_id * blocks_per_group;
    bx = first_m + (rem % gm);
    by = rem / gm;
}
#endif // __gfx900__

// -------------------------------------------------------------------------
// 64x16x32 with Split-K (128 threads, 0 spills for Q4_K / Q5_K / Q6_K)
// QTYPE: 0 = Q4_K, 1 = Q5_K, 2 = Q6_K
// -------------------------------------------------------------------------
template <int QTYPE, int SPLIT_K>
__launch_bounds__(128, QTYPE == 2 ? 2 : 3)
static __global__ void gemm_qk_f32_tn_64x16x32_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int bz = blockIdx.z;
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int n_sblk = K >> 8;
    const int sblk_per = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sblk_start = bz * sblk_per;
    const int sblk_end   = min(sblk_start + sblk_per, n_sblk);
    const int kb_start   = sblk_start << 3;
    const int kb_end     = sblk_end << 3;
    if (kb_start >= kb_end) {
        return;
    }

    __shared__ half2 As[2][16][68];
    __shared__ half2 Bs[2][16][20];

    float acc[4][2] = {};
    half2 p[4][2];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i][0] = z2;
        p[i][1] = z2;
    }

    const int lr_a   = tid >> 1; // 0..63
    const int lane_a = tid & 1;  // 0..1
    const int gm     = bx * 64 + lr_a;
    const bool valid_m = (gm < M);

    const int lr_b   = tid >> 3; // 0..15
    const int lane_b = tid & 7;  // 0..7
    const int gn     = by * 16 + lr_b;
    const bool valid_n = (gn < N);

    constexpr size_t BLK_SZ = (QTYPE == 0) ? sizeof(block_q4_K) : (QTYPE == 1 ? sizeof(block_q5_K) : sizeof(block_q6_K));
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint4 qh4 = make_uint4(0, 0, 0, 0);
    uint4 qs4 = make_uint4(0, 0, 0, 0);
    float d6_scale = 0.0f;

    auto load_a = [&](int kb_idx) {
        if (!valid_m) return;
        const int sb = kb_idx & 7;
        const char * blk_ptr = a_row + (size_t) (kb_idx >> 3) * BLK_SZ;
        if constexpr (QTYPE == 0 || QTYPE == 1) {
            if (sb == 0) {
                hdr = *reinterpret_cast<const uint4 *>(blk_ptr);
                if constexpr (QTYPE == 1) {
                    qh4 = *reinterpret_cast<const uint4 *>(blk_ptr + 16 + lane_a * 16);
                    qs4 = *reinterpret_cast<const uint4 *>(blk_ptr + 48 + lane_a * 16);
                } else {
                    qs4 = *reinterpret_cast<const uint4 *>(blk_ptr + 16 + lane_a * 16);
                }
            } else if ((sb & 1) == 0) {
                constexpr int QS_OFF = (QTYPE == 1) ? 48 : 16;
                qs4 = *reinterpret_cast<const uint4 *>(blk_ptr + QS_OFF + 32 * (sb >> 1) + lane_a * 16);
            }
        } else {
            const int ip = sb >> 2;
            const int quad = sb & 3;
            qs4 = qkg_load_u4_b2(blk_ptr + 64 * ip + ((quad & 1) ? 32 : 0) + lane_a * 16);
            if (quad == 0) {
                qh4 = qkg_load_u4_b2(blk_ptr + 128 + 32 * ip + lane_a * 16);
            }
            const half d_h = *reinterpret_cast<const half *>(blk_ptr + 208);
            const int8_t sc = *reinterpret_cast<const int8_t *>(blk_ptr + 192 + 2 * sb + lane_a);
            d6_scale = __half2float(d_h) * (float) sc;
        }
    };

    auto store_a = [&](int buf, int sb) {
        const int base_c = lane_a * 8;
        if constexpr (QTYPE == 0) {
            half2 dh, mh, ah[8];
            qkg_decode_dm_sb(hdr, sb, dh, mh);
            qkg_dequant_q4k_8_dm(make_uint2(qs4.x, qs4.y), dh, mh, sb, ah);
            qkg_dequant_q4k_8_dm(make_uint2(qs4.z, qs4.w), dh, mh, sb, ah + 4);
#pragma unroll
            for (int c = 0; c < 8; ++c) As[buf][base_c + c][lr_a] = ah[c];
        } else if constexpr (QTYPE == 1) {
            half2 dh, mh, ah[8];
            qkg_decode_dm_sb(hdr, sb, dh, mh);
            qkg_dequant_q5k_8_dm(make_uint2(qs4.x, qs4.y), make_uint2(qh4.x, qh4.y), dh, mh, sb, ah);
            qkg_dequant_q5k_8_dm(make_uint2(qs4.z, qs4.w), make_uint2(qh4.z, qh4.w), dh, mh, sb, ah + 4);
#pragma unroll
            for (int c = 0; c < 8; ++c) As[buf][base_c + c][lr_a] = ah[c];
        } else {
            const int quad = sb & 3;
            const int ql_sh = (quad >= 2) ? 4 : 0;
            const int qh_sh = quad * 2;
            const half2 dh = __float2half2_rn(d6_scale);
            const half2 h1056 = __float2half2_rn(-1056.0f);
            const uint32_t qlv[4] = { qs4.x, qs4.y, qs4.z, qs4.w };
            const uint32_t qhv[4] = { qh4.x, qh4.y, qh4.z, qh4.w };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t q = ((qlv[i] >> ql_sh) & 0x0F0F0F0Fu) | (((qhv[i] >> qh_sh) & 0x03030303u) << 4);
                As[buf][base_c + 2 * i + 0][lr_a] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q, 0x05010500u)), h1056), dh);
                As[buf][base_c + 2 * i + 1][lr_a] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q, 0x05030502u)), h1056), dh);
            }
        }
    };

    {
        float4 bv = make_float4(0, 0, 0, 0);
        load_a(kb_start);
        if (valid_n) {
            bv = *reinterpret_cast<const float4 *>(b_row + (size_t) (kb_start << 5) + lane_b * 4);
        }
        store_a(0, 0);
        Bs[0][lane_b * 2 + 0][lr_b] = qkg_pkrtz(bv.x, bv.y);
        Bs[0][lane_b * 2 + 1][lr_b] = qkg_pkrtz(bv.z, bv.w);
    }
    __syncthreads();

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = (kb - kb_start) & 1;
        const int nxt = cur ^ 1;
        const int nkb = kb + 1;
        float4 bv = make_float4(0, 0, 0, 0);
        if (nkb < kb_end) {
            load_a(nkb);
            if (valid_n) {
                bv = *reinterpret_cast<const float4 *>(b_row + (size_t) (nkb << 5) + lane_b * 4);
            }
        }

        uint4 va[2];
        uint2 vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[cur][0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[cur][kk + 1][ty * 2]);
            }
            const half2 * av = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * b2 = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i][0] = __hfma2(av[i], b2[0], p[i][0]);
                p[i][1] = __hfma2(av[i], b2[1], p[i][1]);
            }
        }

        if ((kb & 3) == 3 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ggml_gfx900_acc_half2_f32<1>(acc[i][0], p[i][0]);
                ggml_gfx900_acc_half2_f32<1>(acc[i][1], p[i][1]);
                p[i][0] = z2;
                p[i][1] = z2;
            }
        }

        if (nkb < kb_end) {
            store_a(nxt, nkb & 7);
            Bs[nxt][lane_b * 2 + 0][lr_b] = qkg_pkrtz(bv.x, bv.y);
            Bs[nxt][lane_b * 2 + 1][lr_b] = qkg_pkrtz(bv.z, bv.w);
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = by * 16 + ty * 2 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) {
                        C[(size_t) col * (size_t) sd1 + r] = acc[i][j];
                    } else {
                        atomicAdd(&C[(size_t) col * (size_t) sd1 + r], acc[i][j]);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K, sb1, sd1);
#endif
}

// -------------------------------------------------------------------------
// 128x128x32 (512 threads, occ=1, 0 spills) for Q4_K / Q5_K large N
// -------------------------------------------------------------------------
template <bool IS_Q5K>
__launch_bounds__(512, 1)
static __global__ void gemm_qk_f32_tn_128x128x32_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    int bx, by;
    qkg_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int tid    = threadIdx.x;
    const int tx     = tid & 15;
    const int ty     = tid >> 4;
    const int n_kb   = K >> 5;
    const int n_sblk = K >> 8;

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc[8][4] = {};
    half2 p[8][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2;
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm   = bx * 128 + lr;
    const int gn   = by * 128 + lr;
    const bool valid_m = (gm < M);
    const bool valid_n = (gn < N);

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint2 qh  = make_uint2(0, 0);
    uint2 qs  = make_uint2(0, 0);

    if (n_kb > 0) {
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (valid_m) {
            hdr = *reinterpret_cast<const uint4 *>(a_row);
            if constexpr (IS_Q5K) {
                qh = *reinterpret_cast<const uint2 *>(a_row + 16 + lane * 8);
                qs = *reinterpret_cast<const uint2 *>(a_row + 48 + lane * 8);
            } else {
                qs = *reinterpret_cast<const uint2 *>(a_row + 16 + lane * 8);
            }
        }
        if (valid_n) {
            b0 = *reinterpret_cast<const float4 *>(b_row + lane * 8);
            b1 = *reinterpret_cast<const float4 *>(b_row + lane * 8 + 4);
        }
        half2 ah[4], bh[4];
        if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, 0, ah);
        else                  qkg_dequant_q4k_8(qs, hdr, 0, ah);
        qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int kb = 0; kb < n_kb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const int nkb = kb + 1;
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (nkb < n_kb) {
            const int n_sb = nkb & 7;
            if (valid_m) {
                const char * blk_ptr = a_row + (size_t) (nkb >> 3) * BLK_SZ;
                if (n_sb == 0) {
                    hdr = *reinterpret_cast<const uint4 *>(blk_ptr);
                    if constexpr (IS_Q5K) {
                        qh = *reinterpret_cast<const uint2 *>(blk_ptr + 16 + lane * 8);
                        qs = *reinterpret_cast<const uint2 *>(blk_ptr + 48 + lane * 8);
                    } else {
                        qs = *reinterpret_cast<const uint2 *>(blk_ptr + 16 + lane * 8);
                    }
                } else if ((n_sb & 1) == 0) {
                    constexpr int QS_OFF = IS_Q5K ? 48 : 16;
                    qs = *reinterpret_cast<const uint2 *>(blk_ptr + QS_OFF + 32 * (n_sb >> 1) + lane * 8);
                }
            }
            if (valid_n) {
                const float * bp = b_row + (size_t) (nkb << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 va0[2], va1[2], vb[2];
        va0[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
        va1[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4 + 64]);
        vb[0]  = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va0[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
                va1[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4 + 64]);
                vb[(kk + 1) & 1]  = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty * 4]);
            }
            const half2 * av0 = reinterpret_cast<const half2 *>(&va0[kk & 1]);
            const half2 * av1 = reinterpret_cast<const half2 *>(&va1[kk & 1]);
            const half2 * bv  = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av0[i], bv[j], p[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i + 4][j] = __hfma2(av1[i], bv[j], p[i + 4][j]);
        }

        if ((kb & 7) == 7 || nkb == n_kb) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (nkb < n_kb) {
            half2 ah[4], bh[4];
            if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, nkb & 7, ah);
            else                  qkg_dequant_q4k_8(qs, hdr, nkb & 7, ah);
            qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr] = ah[c];
                Bs[nxt][lc + c][lr] = bh[c];
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = bx * 128 + tx * 4 + i;
                const int r1 = r0 + 64;
                if (r0 < M) C[(size_t) col * (size_t) sd1 + r0] = acc[i][j];
                if (r1 < M) C[(size_t) col * (size_t) sd1 + r1] = acc[i + 4][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K, sb1, sd1);
#endif
}


// -------------------------------------------------------------------------
// Coalesced 16-lanes-per-row Q6_K x F32 -> F32 for N <= 32
// 256 threads = 16 rows/WG, 60 VGPR, 0 B spill, 4 waves/SIMD!
// 1.71x faster on output.weight (17.08 -> 9.95 ms), 2.9x faster on attn_k/v (0.137 -> 0.047 ms)
// -------------------------------------------------------------------------
template <int SPLIT_K>
__launch_bounds__(256, 4)
static __global__ void gemm_q6k_f32_tn_n16_coal_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int tid       = threadIdx.x;
    const int row_in_wg = tid >> 4; // 0..15
    const int lane      = tid & 15; // 0..15
    const int ip        = lane >> 3;
    const int ir        = lane & 7;
    const int is        = 8 * ip + (ir >> 2);

    const int row    = blockIdx.x * 16 + row_in_wg;
    const int by     = blockIdx.y;
    const int bz     = blockIdx.z;
    const int n_sblk = K >> 8;
    const int sblk_per = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sblk_per;
    const int sb_end   = min(sb_start + sblk_per, n_sblk);
    if (sb_start >= sb_end) {
        return;
    }

    __shared__ half2 sB[16][132];
    float acc[16] = {};
    const bool valid_m = (row < M);
    const char * a_row = reinterpret_cast<const char *>(A_void) + (size_t) min(row, M - 1) * (size_t) n_sblk * sizeof(block_q6_K);

    const int b_row_in_tile = tid >> 6;
    const int b_k4          = (tid & 63) * 4;
    const int b_h2          = (tid & 63) * 2;
    const half2 h1056 = __float2half2_rn(-1056.0f);
    const int k_base = 64 * ip + 2 * ir;

    auto load_u32_b2 = [](const void * p) -> uint32_t {
        const uint16_t * q = reinterpret_cast<const uint16_t *>(p);
        return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
    };

    for (int sblk = sb_start; sblk < sb_end; ++sblk) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int cn = g * 4 + b_row_in_tile;
            const int gn = by * 16 + cn;
            if (gn < N) {
                const float4 v = *reinterpret_cast<const float4 *>(B + (size_t) gn * (size_t) sb1 + (size_t) sblk * 256 + b_k4);
                sB[cn][b_h2 + 0] = qkg_pkrtz(v.x, v.y);
                sB[cn][b_h2 + 1] = qkg_pkrtz(v.z, v.w);
            } else {
                const half2 z = __float2half2_rn(0.0f);
                sB[cn][b_h2 + 0] = z;
                sB[cn][b_h2 + 1] = z;
            }
        }
        __syncthreads();

        if (valid_m) {
            const char * blk = a_row + (size_t) sblk * sizeof(block_q6_K);
            const uint32_t ql0 = load_u32_b2(blk + 64 * ip + 4 * ir);
            const uint32_t ql1 = load_u32_b2(blk + 64 * ip + 32 + 4 * ir);
            const uint32_t qh  = load_u32_b2(blk + 128 + 32 * ip + 4 * ir);
            const float d = __half2float(*reinterpret_cast<const half *>(blk + 208));
            const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192 + is);
            const half2 d0 = __float2half2_rn(d * (float) sc[0]);
            const half2 d1 = __float2half2_rn(d * (float) sc[2]);
            const half2 d2 = __float2half2_rn(d * (float) sc[4]);
            const half2 d3 = __float2half2_rn(d * (float) sc[6]);

            const uint32_t q0 = (ql0 & 0x0F0F0F0Fu) | (((qh >> 0) & 0x03030303u) << 4);
            const uint32_t q1 = (ql1 & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4);
            const uint32_t q2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4);
            const uint32_t q3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4);

            half2 w[8];
            w[0] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05010500u)), h1056), d0);
            w[1] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05030502u)), h1056), d0);
            w[2] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05010500u)), h1056), d1);
            w[3] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05030502u)), h1056), d1);
            w[4] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q2, 0x05010500u)), h1056), d2);
            w[5] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q2, 0x05030502u)), h1056), d2);
            w[6] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q3, 0x05010500u)), h1056), d3);
            w[7] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q3, 0x05030502u)), h1056), d3);

#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const uint2 b0 = *reinterpret_cast<const uint2 *>(&sB[n][k_base +  0]);
                const uint2 b1 = *reinterpret_cast<const uint2 *>(&sB[n][k_base + 16]);
                const uint2 b2 = *reinterpret_cast<const uint2 *>(&sB[n][k_base + 32]);
                const uint2 b3 = *reinterpret_cast<const uint2 *>(&sB[n][k_base + 48]);
                const half2 * h0 = reinterpret_cast<const half2 *>(&b0);
                const half2 * h1 = reinterpret_cast<const half2 *>(&b1);
                const half2 * h2 = reinterpret_cast<const half2 *>(&b2);
                const half2 * h3 = reinterpret_cast<const half2 *>(&b3);
                half2 s0 = __hmul2(w[0], h0[0]);
                half2 s1 = __hmul2(w[2], h1[0]);
                s0 = __hfma2(w[1], h0[1], s0);
                s1 = __hfma2(w[3], h1[1], s1);
                s0 = __hfma2(w[4], h2[0], s0);
                s1 = __hfma2(w[6], h3[0], s1);
                s0 = __hfma2(w[5], h2[1], s0);
                s1 = __hfma2(w[7], h3[1], s1);
                ggml_gfx900_acc_half2_f32<1>(acc[n], __hadd2(s0, s1));
            }
        }
        __syncthreads();
    }

    if (valid_m) {
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            float v = acc[n];
            v += __shfl_xor(v, 8, 16);
            v += __shfl_xor(v, 4, 16);
            v += __shfl_xor(v, 2, 16);
            v += __shfl_xor(v, 1, 16);
            if (lane == 0) {
                const int col = by * 16 + n;
                if (col < N) {
                    if constexpr (SPLIT_K == 1) {
                        C[(size_t) col * (size_t) sd1 + row] = v;
                    } else {
                        atomicAdd(&C[(size_t) col * (size_t) sd1 + row], v);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K, sb1, sd1);
#endif
}


// -------------------------------------------------------------------------
// Zero-spill 64x64x32 (256 threads, occ=3, <=81 VGPR, 0 spills!) for N in [33..256] & large-M N=512
// Single-buffered vb drops VGPRs from 85 -> 81 for full 3 waves/SIMD with 0 B scratch spill!
// -------------------------------------------------------------------------
template <bool IS_Q5K>
__launch_bounds__(256, 3)
static __global__ void gemm_qk_f32_tn_64x64x32_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    int bx, by;
    qkg_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int tid    = threadIdx.x;
    const int tx     = tid & 15;
    const int ty     = tid >> 4;
    const int n_kb   = K >> 5;
    const int n_sblk = K >> 8;

    __shared__ half2 As[2][16][68];
    __shared__ half2 Bs[2][16][68];

    float acc[4][4] = {};
    half2 p[4][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2; // 0..63
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm   = bx * 64 + lr;
    const int gn   = by * 64 + lr;
    const bool valid_m = (gm < M);
    const bool valid_n = (gn < N);

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint2 qh  = make_uint2(0, 0);
    uint2 qs  = make_uint2(0, 0);

    if (n_kb > 0) {
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (valid_m) {
            hdr = *reinterpret_cast<const uint4 *>(a_row);
            if constexpr (IS_Q5K) {
                qh = *reinterpret_cast<const uint2 *>(a_row + 16 + lane * 8);
                qs = *reinterpret_cast<const uint2 *>(a_row + 48 + lane * 8);
            } else {
                qs = *reinterpret_cast<const uint2 *>(a_row + 16 + lane * 8);
            }
        }
        if (valid_n) {
            b0 = *reinterpret_cast<const float4 *>(b_row + lane * 8);
            b1 = *reinterpret_cast<const float4 *>(b_row + lane * 8 + 4);
        }
        half2 ah[4], bh[4];
        if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, 0, ah);
        else                  qkg_dequant_q4k_8(qs, hdr, 0, ah);
        qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int kb = 0; kb < n_kb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const int nkb = kb + 1;
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (nkb < n_kb) {
            const int n_sb = nkb & 7;
            if (valid_m) {
                const char * blk_ptr = a_row + (size_t) (nkb >> 3) * BLK_SZ;
                if (n_sb == 0) {
                    hdr = *reinterpret_cast<const uint4 *>(blk_ptr);
                    if constexpr (IS_Q5K) {
                        qh = *reinterpret_cast<const uint2 *>(blk_ptr + 16 + lane * 8);
                        qs = *reinterpret_cast<const uint2 *>(blk_ptr + 48 + lane * 8);
                    } else {
                        qs = *reinterpret_cast<const uint2 *>(blk_ptr + 16 + lane * 8);
                    }
                } else if ((n_sb & 1) == 0) {
                    constexpr int QS_OFF = IS_Q5K ? 48 : 16;
                    qs = *reinterpret_cast<const uint2 *>(blk_ptr + QS_OFF + 32 * (n_sb >> 1) + lane * 8);
                }
            }
            if (valid_n) {
                const float * bp = b_row + (size_t) (nkb << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 va[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 vb = *reinterpret_cast<const uint4 *>(&Bs[cur][kk][ty * 4]);
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
            }
            const half2 * av = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }

        if ((kb & 7) == 7 || nkb == n_kb) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (nkb < n_kb) {
            half2 ah[4], bh[4];
            if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, nkb & 7, ah);
            else                  qkg_dequant_q4k_8(qs, hdr, nkb & 7, ah);
            qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr] = ah[c];
                Bs[nxt][lc + c][lr] = bh[c];
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 64 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) C[(size_t) col * (size_t) sd1 + r] = acc[i][j];
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K, sb1, sd1);
#endif
}

// -------------------------------------------------------------------------
// 64x16x32 256-thread 4-lane/row Split-K kernel for Q4_K / Q5_K small-M N <= 32
// 48-50 VGPR, 0 B spill, occ=4 (16 waves/CU = 4 waves/SIMD).
// Beats 128t sk=4 by +24.5% on ffn_down, +16-28% on attn_o, +10% on attn_qg!
// -------------------------------------------------------------------------
template <bool IS_Q5K, int SPLIT_K>
__launch_bounds__(256, 4)
static __global__ void gemm_qk_f32_tn_64x16x32_256t_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = threadIdx.x;
    const int tx = tid & 31; // 0..31 (x2 = 64 M)
    const int ty = tid >> 5; // 0..7  (x2 = 16 N)
    const int n_sblk = K >> 8;
    const int sbp = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end << 3;
    if (kb_start >= kb_end) {
        return;
    }

    __shared__ half2 As[2][16][68];
    __shared__ half2 Bs[2][16][20];

    float acc[2][2] = {};
    half2 p[2][2];
    const half2 z2 = __float2half2_rn(0.0f);
    p[0][0] = z2; p[0][1] = z2; p[1][0] = z2; p[1][1] = z2;

    const int lr_a   = tid >> 2;
    const int lane_a = tid & 3;
    const int lc_a   = lane_a * 4;
    const int gm     = bx * 64 + lr_a;
    const bool vm    = (gm < M);

    const int lr_b   = tid >> 4;
    const int lane_b = tid & 15;
    const int gn     = by * 16 + lr_b;
    const bool vn    = (gn < N);

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint2 qh  = make_uint2(0, 0);
    uint2 qs  = make_uint2(0, 0);

    {
        if (vm) {
            const char * bp = a_row + (size_t) sb_start * BLK_SZ;
            hdr = *reinterpret_cast<const uint4 *>(bp);
            if constexpr (IS_Q5K) {
                qh = *reinterpret_cast<const uint2 *>(bp + 16 + lane_a * 8);
                qs = *reinterpret_cast<const uint2 *>(bp + 48 + lane_a * 8);
            } else {
                qs = *reinterpret_cast<const uint2 *>(bp + 16 + lane_a * 8);
            }
        }
        half2 ah[4];
        if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, 0, ah);
        else                  qkg_dequant_q4k_8(qs, hdr, 0, ah);
#pragma unroll
        for (int c = 0; c < 4; ++c) As[0][lc_a + c][lr_a] = ah[c];
        const float2 bv = vn ? *reinterpret_cast<const float2 *>(b_row + (size_t) (kb_start << 5) + lane_b * 2) : make_float2(0.0f, 0.0f);
        Bs[0][lane_b][lr_b] = qkg_pkrtz(bv.x, bv.y);
    }
    __syncthreads();

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const int nkb = kb + 1;
        float2 bv = make_float2(0.0f, 0.0f);
        if (nkb < kb_end) {
            if (vm) {
                const int n_sb = nkb & 7;
                const char * bp = a_row + (size_t) (nkb >> 3) * BLK_SZ;
                if (n_sb == 0) {
                    hdr = *reinterpret_cast<const uint4 *>(bp);
                    if constexpr (IS_Q5K) {
                        qh = *reinterpret_cast<const uint2 *>(bp + 16 + lane_a * 8);
                        qs = *reinterpret_cast<const uint2 *>(bp + 48 + lane_a * 8);
                    } else {
                        qs = *reinterpret_cast<const uint2 *>(bp + 16 + lane_a * 8);
                    }
                } else if ((n_sb & 1) == 0) {
                    constexpr int QS_OFF = IS_Q5K ? 48 : 16;
                    qs = *reinterpret_cast<const uint2 *>(bp + QS_OFF + 32 * (n_sb >> 1) + lane_a * 8);
                }
            }
            if (vn) {
                bv = *reinterpret_cast<const float2 *>(b_row + (size_t) (nkb << 5) + lane_b * 2);
            }
        }

        uint2 va[2], vb[2];
        va[0] = *reinterpret_cast<const uint2 *>(&As[cur][0][tx * 2]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[cur][0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&As[cur][kk + 1][tx * 2]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[cur][kk + 1][ty * 2]);
            }
            const half2 * av  = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bv2 = reinterpret_cast<const half2 *>(&vb[kk & 1]);
            p[0][0] = __hfma2(av[0], bv2[0], p[0][0]);
            p[0][1] = __hfma2(av[0], bv2[1], p[0][1]);
            p[1][0] = __hfma2(av[1], bv2[0], p[1][0]);
            p[1][1] = __hfma2(av[1], bv2[1], p[1][1]);
        }

        if ((kb & 7) == 7 || nkb == kb_end) {
            ggml_gfx900_acc_half2_f32<1>(acc[0][0], p[0][0]);
            ggml_gfx900_acc_half2_f32<1>(acc[0][1], p[0][1]);
            ggml_gfx900_acc_half2_f32<1>(acc[1][0], p[1][0]);
            ggml_gfx900_acc_half2_f32<1>(acc[1][1], p[1][1]);
            p[0][0] = z2; p[0][1] = z2; p[1][0] = z2; p[1][1] = z2;
        }

        if (nkb < kb_end) {
            half2 ah[4];
            if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, nkb & 7, ah);
            else                  qkg_dequant_q4k_8(qs, hdr, nkb & 7, ah);
#pragma unroll
            for (int c = 0; c < 4; ++c) As[nxt][lc_a + c][lr_a] = ah[c];
            Bs[nxt][lane_b][lr_b] = qkg_pkrtz(bv.x, bv.y);
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = by * 16 + ty * 2 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = bx * 64 + tx * 2 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) {
                        C[(size_t) col * (size_t) sd1 + r] = acc[i][j];
                    } else {
                        atomicAdd(&C[(size_t) col * (size_t) sd1 + r], acc[i][j]);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K, sb1, sd1);
#endif
}

// -------------------------------------------------------------------------
// 128x128x32 Split-K=3 (512 threads, occ=1, 0 B spill) for Q4_K / Q5_K
// Eliminates CU tail-wave waste on ffn_down (6656x256x19968, +13%) & DFlash fc (+17.7%)
// -------------------------------------------------------------------------
template <bool IS_Q5K>
__launch_bounds__(512, 1)
static __global__ void gemm_qk_f32_tn_128x128x32_sk3_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    int bx, by;
    qkg_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int tid    = threadIdx.x;
    const int tx     = tid & 15;
    const int ty     = tid >> 4;
    const int n_sblk = K >> 8;
    const int sbp    = (n_sblk + 2) / 3;
    const int sb_start = blockIdx.z * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end << 3;
    if (kb_start >= kb_end) {
        return;
    }

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc[8][4] = {};
    half2 p[8][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2;
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm   = bx * 128 + lr;
    const int gn   = by * 128 + lr;
    const bool valid_m = (gm < M);
    const bool valid_n = (gn < N);

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint2 qh  = make_uint2(0, 0);
    uint2 qs  = make_uint2(0, 0);

    {
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (valid_m) {
            const char * bp = a_row + (size_t) sb_start * BLK_SZ;
            hdr = *reinterpret_cast<const uint4 *>(bp);
            if constexpr (IS_Q5K) {
                qh = *reinterpret_cast<const uint2 *>(bp + 16 + lane * 8);
                qs = *reinterpret_cast<const uint2 *>(bp + 48 + lane * 8);
            } else {
                qs = *reinterpret_cast<const uint2 *>(bp + 16 + lane * 8);
            }
        }
        if (valid_n) {
            const float * bp = b_row + (size_t) (kb_start << 5) + lane * 8;
            b0 = *reinterpret_cast<const float4 *>(bp);
            b1 = *reinterpret_cast<const float4 *>(bp + 4);
        }
        half2 ah[4], bh[4];
        if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, 0, ah);
        else                  qkg_dequant_q4k_8(qs, hdr, 0, ah);
        qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const int nkb = kb + 1;
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (nkb < kb_end) {
            const int n_sb = nkb & 7;
            if (valid_m) {
                const char * blk_ptr = a_row + (size_t) (nkb >> 3) * BLK_SZ;
                if (n_sb == 0) {
                    hdr = *reinterpret_cast<const uint4 *>(blk_ptr);
                    if constexpr (IS_Q5K) {
                        qh = *reinterpret_cast<const uint2 *>(blk_ptr + 16 + lane * 8);
                        qs = *reinterpret_cast<const uint2 *>(blk_ptr + 48 + lane * 8);
                    } else {
                        qs = *reinterpret_cast<const uint2 *>(blk_ptr + 16 + lane * 8);
                    }
                } else if ((n_sb & 1) == 0) {
                    constexpr int QS_OFF = IS_Q5K ? 48 : 16;
                    qs = *reinterpret_cast<const uint2 *>(blk_ptr + QS_OFF + 32 * (n_sb >> 1) + lane * 8);
                }
            }
            if (valid_n) {
                const float * bp = b_row + (size_t) (nkb << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 va0[2], va1[2];
        va0[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
        va1[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4 + 64]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 vb = *reinterpret_cast<const uint4 *>(&Bs[cur][kk][ty * 4]);
            if (kk + 1 < 16) {
                va0[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
                va1[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4 + 64]);
            }
            const half2 * av0 = reinterpret_cast<const half2 *>(&va0[kk & 1]);
            const half2 * av1 = reinterpret_cast<const half2 *>(&va1[kk & 1]);
            const half2 * bv  = reinterpret_cast<const half2 *>(&vb);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av0[i], bv[j], p[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i + 4][j] = __hfma2(av1[i], bv[j], p[i + 4][j]);
        }

        if ((kb & 7) == 7 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }

        if (nkb < kb_end) {
            half2 ah[4], bh[4];
            if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, nkb & 7, ah);
            else                  qkg_dequant_q4k_8(qs, hdr, nkb & 7, ah);
            qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr] = ah[c];
                Bs[nxt][lc + c][lr] = bh[c];
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = bx * 128 + tx * 4 + i;
                const int r1 = r0 + 64;
                if (r0 < M) atomicAdd(&C[(size_t) col * (size_t) sd1 + r0], acc[i][j]);
                if (r1 < M) atomicAdd(&C[(size_t) col * (size_t) sd1 + r1], acc[i + 4][j]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K, sb1, sd1);
#endif
}

// -------------------------------------------------------------------------
// Single-wave64 ZERO-BARRIER 32x16x32 Q4_K / Q5_K x F32 -> F32 for N <= 32
// 65 VGPR (Q5_K occ=3) / 61 VGPR (Q4_K occ=4), 0 B spill, 3.5 KB LDS, ZERO s_barrier!
// Beats 64x16_256t on ffn_down (0.739 ms sk=2), attn_o (0.168 ms sk=2, -16%), attn_qg (0.143 ms sk=4, -6.5%)!
// -------------------------------------------------------------------------
template <bool IS_Q5K, int SPLIT_K>
__launch_bounds__(64, IS_Q5K ? 3 : 4)
static __global__ void gemm_qk_f32_tn_w64_32x16x32_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = threadIdx.x; // 0..63 (1 wave64!)
    const int n_sblk = K >> 8;
    const int sbp = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end << 3;
    if (kb_start >= kb_end) {
        return;
    }

    __shared__ half2 As[16][36];
    __shared__ half2 Bs[16][20];

    float acc[2][4] = {};
    half2 p[2][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr_a   = tid >> 1;
    const int lane_a = tid & 1;
    const int gm     = bx * 32 + lr_a;
    const bool vm    = (gm < M);

    const int lr_b   = tid >> 2;
    const int lane_b = tid & 3;
    const int gn     = by * 16 + lr_b;
    const bool vn    = (gn < N);

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0), qh4 = make_uint4(0, 0, 0, 0), qs4 = make_uint4(0, 0, 0, 0);

    auto load_a = [&](int kb_idx) {
        if (!vm) return;
        const int sb = kb_idx & 7;
        const char * bp = a_row + (size_t) (kb_idx >> 3) * BLK_SZ;
        if (sb == 0) {
            hdr = *reinterpret_cast<const uint4 *>(bp);
            if constexpr (IS_Q5K) {
                qh4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane_a * 16);
                qs4 = *reinterpret_cast<const uint4 *>(bp + 48 + lane_a * 16);
            } else {
                qs4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane_a * 16);
            }
        } else if ((sb & 1) == 0) {
            constexpr int QS_OFF = IS_Q5K ? 48 : 16;
            qs4 = *reinterpret_cast<const uint4 *>(bp + QS_OFF + 32 * (sb >> 1) + lane_a * 16);
        }
    };

    float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
    load_a(kb_start);
    if (vn) {
        const float * bp = b_row + (size_t) (kb_start << 5) + lane_b * 8;
        b0 = *reinterpret_cast<const float4 *>(bp);
        b1 = *reinterpret_cast<const float4 *>(bp + 4);
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int sb = kb & 7;
        {
            const int lc = lane_a * 8;
            half2 dh, mh, ah[8];
            qkg_decode_dm_sb(hdr, sb, dh, mh);
            if constexpr (IS_Q5K) {
                qkg_dequant_q5k_8_dm(make_uint2(qs4.x, qs4.y), make_uint2(qh4.x, qh4.y), dh, mh, sb, ah);
                qkg_dequant_q5k_8_dm(make_uint2(qs4.z, qs4.w), make_uint2(qh4.z, qh4.w), dh, mh, sb, ah + 4);
            } else {
                qkg_dequant_q4k_8_dm(make_uint2(qs4.x, qs4.y), dh, mh, sb, ah);
                qkg_dequant_q4k_8_dm(make_uint2(qs4.z, qs4.w), dh, mh, sb, ah + 4);
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) As[lc + c][lr_a] = ah[c];
        }
        Bs[lane_b * 4 + 0][lr_b] = qkg_pkrtz(b0.x, b0.y);
        Bs[lane_b * 4 + 1][lr_b] = qkg_pkrtz(b0.z, b0.w);
        Bs[lane_b * 4 + 2][lr_b] = qkg_pkrtz(b1.x, b1.y);
        Bs[lane_b * 4 + 3][lr_b] = qkg_pkrtz(b1.z, b1.w);
        asm volatile("" ::: "memory");

        const int nkb = kb + 1;
        if (nkb < kb_end) {
            load_a(nkb);
            if (vn) {
                const float * bp = b_row + (size_t) (nkb << 5) + lane_b * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint2 va = *reinterpret_cast<const uint2 *>(&As[kk][(tid & 15) * 2]);
            const uint4 vb = *reinterpret_cast<const uint4 *>(&Bs[kk][(tid >> 4) * 4]);
            const half2 * av = reinterpret_cast<const half2 *>(&va);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }

        if ((kb & 7) == 7 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }
        asm volatile("" ::: "memory");
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 16 + (tid >> 4) * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = bx * 32 + (tid & 15) * 2 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) {
                        C[(size_t) col * (size_t) sd1 + r] = acc[i][j];
                    } else {
                        atomicAdd(&C[(size_t) col * (size_t) sd1 + r], acc[i][j]);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(A_void, B, C, M, N, K, sb1, sd1);
#endif
}

// -------------------------------------------------------------------------
// Fused Q4_K / Q5_K (ffn_gate + ffn_up + SwiGLU) 64x128x32 (512 thr, occ=1, 126 VGPR, 0 B spill)
// Shares B loads/converts/LDS across gate & up, eliminates 40.9 MB/layer intermediate HBM2 traffic
// and all 52 unary_gated<&op_silu> launches per prefill ubatch!
// Kill switch: GGML_HIP_FUSED_SWIGLU_GEMM=0 (default 1).
// -------------------------------------------------------------------------
template <bool IS_Q5K>
__launch_bounds__(512, 1)
static __global__ void gemm_qk_swiglu_f32_tn_64x128x32_vega(
        const void * __restrict__ Ag_void,
        const void * __restrict__ Au_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    int bx, by;
    qkg_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int tid    = threadIdx.x;
    const int tx     = tid & 15; // 0..15 (x4 = 64 M)
    const int ty     = tid >> 4; // 0..31 (x4 = 128 N)
    const int n_kb   = K >> 5;
    const int n_sblk = K >> 8;

    // As[2][16][132]: [0..63] = gate, [64..127] = up (exact same 33,792 B LDS as 128x128x32!)
    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc_g[4][4] = {};
    float acc_u[4][4] = {};
    half2 pg[4][4], pu[4][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pg[i][j] = z2;
            pu[i][j] = z2;
        }

    const int lr    = tid >> 2;  // 0..127
    const int lane  = tid & 3;   // 0..3
    const int lc    = lane * 4;
    const int is_up = lr >> 6;   // 0 = gate (rows 0..63), 1 = up (rows 0..63)
    const int row_a = bx * 64 + (lr & 63);
    const bool vm   = (row_a < M);
    const int gn    = by * 128 + lr;
    const bool vn   = (gn < N);

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const char * a_row  = reinterpret_cast<const char *>(is_up ? Au_void : Ag_void)
                        + (size_t) min(row_a, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint2 qh  = make_uint2(0, 0);
    uint2 qs  = make_uint2(0, 0);

    if (n_kb > 0) {
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (vm) {
            hdr = *reinterpret_cast<const uint4 *>(a_row);
            if constexpr (IS_Q5K) {
                qh = *reinterpret_cast<const uint2 *>(a_row + 16 + lane * 8);
                qs = *reinterpret_cast<const uint2 *>(a_row + 48 + lane * 8);
            } else {
                qs = *reinterpret_cast<const uint2 *>(a_row + 16 + lane * 8);
            }
        }
        if (vn) {
            b0 = *reinterpret_cast<const float4 *>(b_row + lane * 8);
            b1 = *reinterpret_cast<const float4 *>(b_row + lane * 8 + 4);
        }
        half2 ah[4], bh[4];
        if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, 0, ah);
        else                  qkg_dequant_q4k_8(qs, hdr, 0, ah);
        qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int kb = 0; kb < n_kb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const int nkb = kb + 1;
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (nkb < n_kb) {
            const int n_sb = nkb & 7;
            if (vm) {
                const char * bp = a_row + (size_t) (nkb >> 3) * BLK_SZ;
                if (n_sb == 0) {
                    hdr = *reinterpret_cast<const uint4 *>(bp);
                    if constexpr (IS_Q5K) {
                        qh = *reinterpret_cast<const uint2 *>(bp + 16 + lane * 8);
                        qs = *reinterpret_cast<const uint2 *>(bp + 48 + lane * 8);
                    } else {
                        qs = *reinterpret_cast<const uint2 *>(bp + 16 + lane * 8);
                    }
                } else if ((n_sb & 1) == 0) {
                    constexpr int QS_OFF = IS_Q5K ? 48 : 16;
                    qs = *reinterpret_cast<const uint2 *>(bp + QS_OFF + 32 * (n_sb >> 1) + lane * 8);
                }
            }
            if (vn) {
                const float * bp = b_row + (size_t) (nkb << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }

        uint4 vag[2], vau[2], vb[2];
        vag[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
        vau[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4 + 64]);
        vb[0]  = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                vag[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
                vau[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4 + 64]);
                vb[(kk + 1) & 1]  = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty * 4]);
            }
            const half2 * ag = reinterpret_cast<const half2 *>(&vag[kk & 1]);
            const half2 * au = reinterpret_cast<const half2 *>(&vau[kk & 1]);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) pg[i][j] = __hfma2(ag[i], bv[j], pg[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) pu[i][j] = __hfma2(au[i], bv[j], pu[i][j]);
        }

        if ((kb & 7) == 7 || nkb == n_kb) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc_g[i][j], pg[i][j]);
                    pg[i][j] = z2;
                    ggml_gfx900_acc_half2_f32<1>(acc_u[i][j], pu[i][j]);
                    pu[i][j] = z2;
                }
        }

        if (nkb < n_kb) {
            half2 ah[4], bh[4];
            if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, nkb & 7, ah);
            else                  qkg_dequant_q4k_8(qs, hdr, nkb & 7, ah);
            qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr] = ah[c];
                Bs[nxt][lc + c][lr] = bh[c];
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) {
                    const float g = acc_g[i][j];
                    const float silu_g = g * __builtin_amdgcn_rcpf(1.0f + __expf(-g));
                    C[(size_t) col * (size_t) sd1 + r] = silu_g * acc_u[i][j];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Ag_void, Au_void, B, C, M, N, K, sb1, sd1);
#endif
}


// ============================================================================
// Q6_K 64x64x32 Split-K GEMM for gfx900 with {0,2,1,3} quad order + global_load_dwordx2
// (256 thr, occ=3, 83 VGPR, 0 B spill). Halves ql loads vs sequential order!
// ============================================================================
template <int SPLIT_K>
__launch_bounds__(256, 3)
static __global__ void gemm_q6k_f32_tn_64x64x32_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int n_sblk   = K >> 8;
    const int sbp      = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end   << 3;
    if (kb_start >= kb_end) return;

    __shared__ half2 As[2][16][68];
    __shared__ half2 Bs[2][16][68];

    float acc[4][4] = {};
    half2 p[4][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2;
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm   = bx * 64 + lr;
    const int gn   = by * 64 + lr;
    const bool vm  = (gm < M);
    const bool vn  = (gn < N);

    constexpr size_t BLK_SZ = sizeof(block_q6_K);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;
    const half2 h1056   = __float2half2_rn(-1056.0f);

    uint2 ql2 = make_uint2(0, 0), qh2 = make_uint2(0, 0);
    float d_val = 0.0f, d6 = 0.0f;

    auto load_a = [&](int t_idx) {
        if (!vm) return;
        const int t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1, hi = t & 1;
        const int sb_real = ip * 4 + pair + 2 * hi;
        const char * bp = a_row + (size_t) (t_idx >> 3) * BLK_SZ;
        if (t == 0) d_val = __half2float(*reinterpret_cast<const half *>(bp + 208));
        if ((t & 3) == 0) qh2 = qkg_load_u2_a2(bp + 128 + 32 * ip + lane * 8);
        if ((t & 1) == 0) ql2 = qkg_load_u2_a2(bp + 64 * ip + 32 * pair + lane * 8);
        d6 = d_val * (float) (*reinterpret_cast<const int8_t *>(bp + 192 + 2 * sb_real + (lane >> 1)));
    };
    auto b_off = [](int t_idx) -> size_t {
        const int sblk = t_idx >> 3, t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1, hi = t & 1;
        return ((size_t) sblk << 8) + (size_t) ((ip * 4 + pair + 2 * hi) << 5);
    };
    auto store_a = [&](int buf, int t) {
        const int pair = (t >> 1) & 1, hi = t & 1, quad = pair + 2 * hi;
        const half2 dh = __float2half2_rn(d6);
        const int ql_sh = hi ? 4 : 0, qh_sh = quad * 2;
        const uint32_t q0 = ((ql2.x >> ql_sh) & 0x0F0F0F0Fu) | (((qh2.x >> qh_sh) & 0x03030303u) << 4);
        const uint32_t q1 = ((ql2.y >> ql_sh) & 0x0F0F0F0Fu) | (((qh2.y >> qh_sh) & 0x03030303u) << 4);
        As[buf][lc + 0][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05010500u)), h1056), dh);
        As[buf][lc + 1][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05030502u)), h1056), dh);
        As[buf][lc + 2][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05010500u)), h1056), dh);
        As[buf][lc + 3][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05030502u)), h1056), dh);
    };

    {
        load_a(kb_start);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (vn) {
            const float * bp = b_row + b_off(kb_start) + lane * 8;
            b0 = *reinterpret_cast<const float4 *>(bp);
            b1 = *reinterpret_cast<const float4 *>(bp + 4);
        }
        store_a(0, 0);
        half2 bh[4];
        qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) Bs[0][lc + c][lr] = bh[c];
    }
    __syncthreads();

    for (int t_idx = kb_start; t_idx < kb_end; ++t_idx) {
        const int cur = t_idx & 1, nxt = cur ^ 1, nkb = t_idx + 1;
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (nkb < kb_end) {
            load_a(nkb);
            if (vn) {
                const float * bp = b_row + b_off(nkb) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }
        uint4 va[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 vb = *reinterpret_cast<const uint4 *>(&Bs[cur][kk][ty * 4]);
            if (kk + 1 < 16) va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
            const half2 * av = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }
        if ((t_idx & 7) == 7 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }
        if (nkb < kb_end) {
            store_a(nxt, nkb & 7);
            half2 bh[4];
            qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) Bs[nxt][lc + c][lr] = bh[c];
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 64 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) C[(size_t) col * (size_t) sd1 + r] = acc[i][j];
                    else atomicAdd(&C[(size_t) col * (size_t) sd1 + r], acc[i][j]);
                }
            }
        }
    }
#endif
}

// ============================================================================
// Dual-Output Q6_K 64x64x32 Split-K GEMM for gfx900 ({attn_k, attn_v} prefill)
// {0,2,1,3} quad order + global_load_dwordx2: 256 thr, occ=3, 83 VGPR, 0 B spill!
// ============================================================================
template <int SPLIT_K>
__launch_bounds__(256, 3)
static __global__ void gemm_q6k_dual_f32_tn_64x64x32_vega(
        const void * __restrict__ A0_void,
        const void * __restrict__ A1_void,
        const float * __restrict__ B,
        float * __restrict__ C0,
        float * __restrict__ C1,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd0, const int64_t sd1) {
#if defined(__gfx900__)
    const int gx0 = (M + 63) >> 6;
    const bool is1 = ((int) blockIdx.x >= gx0);
    const int bx = is1 ? ((int) blockIdx.x - gx0) : (int) blockIdx.x;
    const int by = blockIdx.y, bz = blockIdx.z;
    const void * A_void = is1 ? A1_void : A0_void;
    float * C           = is1 ? C1      : C0;
    const int64_t sd    = is1 ? sd1     : sd0;

    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int n_sblk   = K >> 8;
    const int sbp      = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end   << 3;
    if (kb_start >= kb_end) return;

    __shared__ half2 As[2][16][68];
    __shared__ half2 Bs[2][16][68];

    float acc[4][4] = {};
    half2 p[4][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[i][j] = z2;

    const int lr   = tid >> 2;
    const int lane = tid & 3;
    const int lc   = lane * 4;
    const int gm   = bx * 64 + lr;
    const int gn   = by * 64 + lr;
    const bool vm  = (gm < M);
    const bool vn  = (gn < N);

    constexpr size_t BLK_SZ = sizeof(block_q6_K);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;
    const half2 h1056   = __float2half2_rn(-1056.0f);

    uint2 ql2 = make_uint2(0, 0), qh2 = make_uint2(0, 0);
    float d_val = 0.0f, d6 = 0.0f;

    auto load_a = [&](int t_idx) {
        if (!vm) return;
        const int t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1, hi = t & 1;
        const int sb_real = ip * 4 + pair + 2 * hi;
        const char * bp = a_row + (size_t) (t_idx >> 3) * BLK_SZ;
        if (t == 0) d_val = __half2float(*reinterpret_cast<const half *>(bp + 208));
        if ((t & 3) == 0) qh2 = qkg_load_u2_a2(bp + 128 + 32 * ip + lane * 8);
        if ((t & 1) == 0) ql2 = qkg_load_u2_a2(bp + 64 * ip + 32 * pair + lane * 8);
        d6 = d_val * (float) (*reinterpret_cast<const int8_t *>(bp + 192 + 2 * sb_real + (lane >> 1)));
    };
    auto b_off = [](int t_idx) -> size_t {
        const int sblk = t_idx >> 3, t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1, hi = t & 1;
        return ((size_t) sblk << 8) + (size_t) ((ip * 4 + pair + 2 * hi) << 5);
    };
    auto store_a = [&](int buf, int t) {
        const int pair = (t >> 1) & 1, hi = t & 1, quad = pair + 2 * hi;
        const half2 dh = __float2half2_rn(d6);
        const int ql_sh = hi ? 4 : 0, qh_sh = quad * 2;
        const uint32_t q0 = ((ql2.x >> ql_sh) & 0x0F0F0F0Fu) | (((qh2.x >> qh_sh) & 0x03030303u) << 4);
        const uint32_t q1 = ((ql2.y >> ql_sh) & 0x0F0F0F0Fu) | (((qh2.y >> qh_sh) & 0x03030303u) << 4);
        As[buf][lc + 0][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05010500u)), h1056), dh);
        As[buf][lc + 1][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q0, 0x05030502u)), h1056), dh);
        As[buf][lc + 2][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05010500u)), h1056), dh);
        As[buf][lc + 3][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q1, 0x05030502u)), h1056), dh);
    };

    {
        load_a(kb_start);
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (vn) {
            const float * bp = b_row + b_off(kb_start) + lane * 8;
            b0 = *reinterpret_cast<const float4 *>(bp);
            b1 = *reinterpret_cast<const float4 *>(bp + 4);
        }
        store_a(0, 0);
        half2 bh[4];
        qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) Bs[0][lc + c][lr] = bh[c];
    }
    __syncthreads();

    for (int t_idx = kb_start; t_idx < kb_end; ++t_idx) {
        const int cur = t_idx & 1, nxt = cur ^ 1, nkb = t_idx + 1;
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (nkb < kb_end) {
            load_a(nkb);
            if (vn) {
                const float * bp = b_row + b_off(nkb) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }
        uint4 va[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 vb = *reinterpret_cast<const uint4 *>(&Bs[cur][kk][ty * 4]);
            if (kk + 1 < 16) va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
            const half2 * av = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p[i][j] = __hfma2(av[i], bv[j], p[i][j]);
        }
        if ((t_idx & 7) == 7 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc[i][j], p[i][j]);
                    p[i][j] = z2;
                }
        }
        if (nkb < kb_end) {
            store_a(nxt, nkb & 7);
            half2 bh[4];
            qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) Bs[nxt][lc + c][lr] = bh[c];
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 64 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) C[(size_t) col * (size_t) sd + r] = acc[i][j];
                    else atomicAdd(&C[(size_t) col * (size_t) sd + r], acc[i][j]);
                }
            }
        }
    }
#endif
}

// ============================================================================
// Exp #16: Q6_K {0,2,1,3} quad-reordered 64x16x32 1buf_occ4 (single & dual)
// 128 thr (5.6 KB LDS, 64 VGPR, 0 B spill) for output.weight (9.76 vs 10.68 ms)
// 256 thr (9.98 KB LDS, 62 VGPR, 0 B spill) for dual {attn_k, attn_v} (0.064 vs 0.132 ms!)
// ============================================================================
template <int SPLIT_K>
__launch_bounds__(128, 4)
static __global__ void gemm_q6k_f32_tn_64x16x32_1buf_0213_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int n_sblk   = K >> 8;
    const int sbp      = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end   << 3;
    if (kb_start >= kb_end) return;

    __shared__ half2 As[16][68];
    __shared__ half2 Bs[16][20];

    float acc[4][2] = {};
    half2 p[4][2];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) { p[i][0] = z2; p[i][1] = z2; }

    const int lr     = tid >> 1;
    const int lane   = tid & 1;
    const int lc     = lane * 8;
    const int gm     = bx * 64 + lr;
    const bool vm    = (gm < M);
    const int b_col  = tid >> 3;
    const int b_lane = tid & 7;
    const int gn     = by * 16 + b_col;
    const bool vn    = (gn < N);

    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * sizeof(block_q6_K);
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;
    const half2 h1056   = __float2half2_rn(-1056.0f);

    uint4 ql4 = make_uint4(0, 0, 0, 0), qh4 = make_uint4(0, 0, 0, 0), sc4 = make_uint4(0, 0, 0, 0);
    float d_val = 0.0f;
    float4 bv = make_float4(0, 0, 0, 0);

    auto load_a = [&](int t_idx) {
        if (!vm) return;
        const int t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1;
        const char * bp = a_row + (size_t) (t_idx >> 3) * sizeof(block_q6_K);
        if (t == 0) {
            sc4 = qkg_load_u4_a2(bp + 192);
            d_val = __half2float(*reinterpret_cast<const half *>(bp + 208));
        }
        if ((t & 3) == 0) qh4 = qkg_load_u4_a2(bp + 128 + 32 * ip + lane * 16);
        if ((t & 1) == 0) ql4 = qkg_load_u4_a2(bp + 64 * ip + 32 * pair + lane * 16);
    };
    auto b_off = [](int t_idx) -> size_t {
        const int sblk = t_idx >> 3, t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1, hi = t & 1;
        return ((size_t) sblk << 8) + (size_t) ((ip * 4 + pair + 2 * hi) << 5);
    };

    load_a(kb_start);
    if (vn) bv = *reinterpret_cast<const float4 *>(b_row + b_off(kb_start) + b_lane * 4);

    for (int t_idx = kb_start; t_idx < kb_end; ++t_idx) {
        const int t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1, hi = t & 1;
        const int quad = pair + 2 * hi, sb_real = ip * 4 + quad, nkb = t_idx + 1;
        {
            const int sc_idx = 2 * sb_real + lane;
            const uint32_t sc_word = (sc_idx < 4) ? sc4.x : ((sc_idx < 8) ? sc4.y : ((sc_idx < 12) ? sc4.z : sc4.w));
            const int8_t sc_b = (int8_t) ((sc_word >> ((sc_idx & 3) * 8)) & 0xFFu);
            const half2 dh = __float2half2_rn(d_val * (float) sc_b);
            const int ql_sh = hi ? 4 : 0, qh_sh = quad * 2;
            auto emit = [&](int c, uint32_t qlw, uint32_t qhw) {
                const uint32_t q = ((qlw >> ql_sh) & 0x0F0F0F0Fu) | (((qhw >> qh_sh) & 0x03030303u) << 4);
                As[lc + c + 0][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q, 0x05010500u)), h1056), dh);
                As[lc + c + 1][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q, 0x05030502u)), h1056), dh);
            };
            emit(0, ql4.x, qh4.x);
            emit(2, ql4.y, qh4.y);
            emit(4, ql4.z, qh4.z);
            emit(6, ql4.w, qh4.w);
        }
        Bs[b_lane * 2 + 0][b_col] = qkg_pkrtz(bv.x, bv.y);
        Bs[b_lane * 2 + 1][b_col] = qkg_pkrtz(bv.z, bv.w);
        __syncthreads();

        if (nkb < kb_end) {
            load_a(nkb);
            if (vn) bv = *reinterpret_cast<const float4 *>(b_row + b_off(nkb) + b_lane * 4);
        }

        uint4 va[2];
        uint2 vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[kk + 1][tx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[kk + 1][ty * 2]);
            }
            const half2 * av  = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bvp = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i][0] = __hfma2(av[i], bvp[0], p[i][0]);
                p[i][1] = __hfma2(av[i], bvp[1], p[i][1]);
            }
        }
        if (t == 7 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ggml_gfx900_acc_half2_f32<1>(acc[i][0], p[i][0]); p[i][0] = z2;
                ggml_gfx900_acc_half2_f32<1>(acc[i][1], p[i][1]); p[i][1] = z2;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = by * 16 + ty * 2 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) C[(size_t) col * (size_t) sd1 + r] = acc[i][j];
                    else atomicAdd(&C[(size_t) col * (size_t) sd1 + r], acc[i][j]);
                }
            }
        }
    }
#endif
}

template <int SPLIT_K>
__launch_bounds__(256, 4)
static __global__ void gemm_q6k_dual_f32_tn_64x16x32_1buf_0213_vega(
        const void * __restrict__ A0_void,
        const void * __restrict__ A1_void,
        const float * __restrict__ B,
        float * __restrict__ C0,
        float * __restrict__ C1,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd0, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid  = threadIdx.x;
    const int is1  = tid >> 7;
    const int ltid = tid & 127;
    const int tx   = ltid & 15;
    const int ty   = ltid >> 4;
    const int n_sblk   = K >> 8;
    const int sbp      = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end   << 3;
    if (kb_start >= kb_end) return;

    __shared__ half2 As[2][16][68];
    __shared__ half2 Bs[16][20];

    float acc[4][2] = {};
    half2 p[4][2];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) { p[i][0] = z2; p[i][1] = z2; }

    const int lr     = ltid >> 1;
    const int lane   = ltid & 1;
    const int lc     = lane * 8;
    const int gm     = bx * 64 + lr;
    const bool vm    = (gm < M);
    const int b_col  = tid >> 4;
    const int b_lane = tid & 15;
    const int gn     = by * 16 + b_col;
    const bool vn    = (gn < N);

    const char * a_row  = reinterpret_cast<const char *>(is1 ? A1_void : A0_void)
                        + (size_t) min(gm, M - 1) * (size_t) n_sblk * sizeof(block_q6_K);
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;
    const half2 h1056   = __float2half2_rn(-1056.0f);

    uint4 ql4 = make_uint4(0, 0, 0, 0), qh4 = make_uint4(0, 0, 0, 0), sc4 = make_uint4(0, 0, 0, 0);
    float d_val = 0.0f;
    float2 bv = make_float2(0, 0);

    auto load_a = [&](int t_idx) {
        if (!vm) return;
        const int t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1;
        const char * bp = a_row + (size_t) (t_idx >> 3) * sizeof(block_q6_K);
        if (t == 0) {
            sc4 = qkg_load_u4_a2(bp + 192);
            d_val = __half2float(*reinterpret_cast<const half *>(bp + 208));
        }
        if ((t & 3) == 0) qh4 = qkg_load_u4_a2(bp + 128 + 32 * ip + lane * 16);
        if ((t & 1) == 0) ql4 = qkg_load_u4_a2(bp + 64 * ip + 32 * pair + lane * 16);
    };
    auto b_off = [](int t_idx) -> size_t {
        const int sblk = t_idx >> 3, t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1, hi = t & 1;
        return ((size_t) sblk << 8) + (size_t) ((ip * 4 + pair + 2 * hi) << 5);
    };

    load_a(kb_start);
    if (vn) bv = *reinterpret_cast<const float2 *>(b_row + b_off(kb_start) + b_lane * 2);

    for (int t_idx = kb_start; t_idx < kb_end; ++t_idx) {
        const int t = t_idx & 7, ip = t >> 2, pair = (t >> 1) & 1, hi = t & 1;
        const int quad = pair + 2 * hi, sb_real = ip * 4 + quad, nkb = t_idx + 1;
        {
            const int sc_idx = 2 * sb_real + lane;
            const uint32_t sc_word = (sc_idx < 4) ? sc4.x : ((sc_idx < 8) ? sc4.y : ((sc_idx < 12) ? sc4.z : sc4.w));
            const int8_t sc_b = (int8_t) ((sc_word >> ((sc_idx & 3) * 8)) & 0xFFu);
            const half2 dh = __float2half2_rn(d_val * (float) sc_b);
            const int ql_sh = hi ? 4 : 0, qh_sh = quad * 2;
            auto emit = [&](int c, uint32_t qlw, uint32_t qhw) {
                const uint32_t q = ((qlw >> ql_sh) & 0x0F0F0F0Fu) | (((qhw >> qh_sh) & 0x03030303u) << 4);
                As[is1][lc + c + 0][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q, 0x05010500u)), h1056), dh);
                As[is1][lc + c + 1][lr] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q, 0x05030502u)), h1056), dh);
            };
            emit(0, ql4.x, qh4.x);
            emit(2, ql4.y, qh4.y);
            emit(4, ql4.z, qh4.z);
            emit(6, ql4.w, qh4.w);
        }
        Bs[b_lane][b_col] = qkg_pkrtz(bv.x, bv.y);
        __syncthreads();

        if (nkb < kb_end) {
            load_a(nkb);
            if (vn) bv = *reinterpret_cast<const float2 *>(b_row + b_off(nkb) + b_lane * 2);
        }

        uint4 va[2];
        uint2 vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[is1][0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[is1][kk + 1][tx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[kk + 1][ty * 2]);
            }
            const half2 * av  = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bvp = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i][0] = __hfma2(av[i], bvp[0], p[i][0]);
                p[i][1] = __hfma2(av[i], bvp[1], p[i][1]);
            }
        }
        if (t == 7 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ggml_gfx900_acc_half2_f32<1>(acc[i][0], p[i][0]); p[i][0] = z2;
                ggml_gfx900_acc_half2_f32<1>(acc[i][1], p[i][1]); p[i][1] = z2;
            }
        }
        __syncthreads();
    }
    float * C = is1 ? C1 : C0;
    const int64_t sd = is1 ? sd1 : sd0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = by * 16 + ty * 2 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) C[(size_t) col * (size_t) sd + r] = acc[i][j];
                    else atomicAdd(&C[(size_t) col * (size_t) sd + r], acc[i][j]);
                }
            }
        }
    }
#endif
}

// ============================================================================
// Fused Dual-Output Q4_K/Q5_K 64x128x32 GEMM for gfx900 ({attn_q, attn_gate})
// 512 thr, occ=1, 124-126 VGPR, 0 B spill. Halves B loads/converts/LDS!
// ============================================================================
template <bool IS_Q5K>
__launch_bounds__(512, 1)
static __global__ void gemm_qk_dual_f32_tn_64x128x32_vega(
        const void * __restrict__ A0_void,
        const void * __restrict__ A1_void,
        const float * __restrict__ B,
        float * __restrict__ C0,
        float * __restrict__ C1,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd0, const int64_t sd1) {
#if defined(__gfx900__)
    int bx, by;
    qkg_swizzle_tile(bx, by, gridDim.x, gridDim.y);
    const int tid    = threadIdx.x;
    const int tx     = tid & 15;
    const int ty     = tid >> 4;
    const int n_kb   = K >> 5;
    const int n_sblk = K >> 8;

    __shared__ half2 As[2][16][132];
    __shared__ half2 Bs[2][16][132];

    float acc0[4][4] = {};
    float acc1[4][4] = {};
    half2 p0[4][4], p1[4][4];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p0[i][j] = z2;
            p1[i][j] = z2;
        }

    const int lr    = tid >> 2;
    const int lane  = tid & 3;
    const int lc    = lane * 4;
    const int is1   = lr >> 6;
    const int row_a = bx * 64 + (lr & 63);
    const bool vm   = (row_a < M);
    const int gn    = by * 128 + lr;
    const bool vn   = (gn < N);

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const char * a_row  = reinterpret_cast<const char *>(is1 ? A1_void : A0_void)
                        + (size_t) min(row_a, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0);
    uint2 qh  = make_uint2(0, 0);
    uint2 qs  = make_uint2(0, 0);

    if (n_kb > 0) {
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (vm) {
            hdr = *reinterpret_cast<const uint4 *>(a_row);
            if constexpr (IS_Q5K) {
                qh = *reinterpret_cast<const uint2 *>(a_row + 16 + lane * 8);
                qs = *reinterpret_cast<const uint2 *>(a_row + 48 + lane * 8);
            } else {
                qs = *reinterpret_cast<const uint2 *>(a_row + 16 + lane * 8);
            }
        }
        if (vn) {
            b0 = *reinterpret_cast<const float4 *>(b_row + lane * 8);
            b1 = *reinterpret_cast<const float4 *>(b_row + lane * 8 + 4);
        }
        half2 ah[4], bh[4];
        if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, 0, ah);
        else                  qkg_dequant_q4k_8(qs, hdr, 0, ah);
        qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            As[0][lc + c][lr] = ah[c];
            Bs[0][lc + c][lr] = bh[c];
        }
    }
    __syncthreads();

    for (int kb = 0; kb < n_kb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        const int nkb = kb + 1;
        float4 b0 = make_float4(0, 0, 0, 0), b1 = make_float4(0, 0, 0, 0);
        if (nkb < n_kb) {
            const int n_sb = nkb & 7;
            if (vm) {
                const char * bp = a_row + (size_t) (nkb >> 3) * BLK_SZ;
                if (n_sb == 0) {
                    hdr = *reinterpret_cast<const uint4 *>(bp);
                    if constexpr (IS_Q5K) {
                        qh = *reinterpret_cast<const uint2 *>(bp + 16 + lane * 8);
                        qs = *reinterpret_cast<const uint2 *>(bp + 48 + lane * 8);
                    } else {
                        qs = *reinterpret_cast<const uint2 *>(bp + 16 + lane * 8);
                    }
                } else if ((n_sb & 1) == 0) {
                    constexpr int QS_OFF = IS_Q5K ? 48 : 16;
                    qs = *reinterpret_cast<const uint2 *>(bp + QS_OFF + 32 * (n_sb >> 1) + lane * 8);
                }
            }
            if (vn) {
                const float * bp = b_row + (size_t) (nkb << 5) + lane * 8;
                b0 = *reinterpret_cast<const float4 *>(bp);
                b1 = *reinterpret_cast<const float4 *>(bp + 4);
            }
        }
        uint4 va0[2], va1[2], vb[2];
        va0[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4]);
        va1[0] = *reinterpret_cast<const uint4 *>(&As[cur][0][tx * 4 + 64]);
        vb[0]  = *reinterpret_cast<const uint4 *>(&Bs[cur][0][ty * 4]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va0[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4]);
                va1[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[cur][kk + 1][tx * 4 + 64]);
                vb[(kk + 1) & 1]  = *reinterpret_cast<const uint4 *>(&Bs[cur][kk + 1][ty * 4]);
            }
            const half2 * a0 = reinterpret_cast<const half2 *>(&va0[kk & 1]);
            const half2 * a1 = reinterpret_cast<const half2 *>(&va1[kk & 1]);
            const half2 * bv = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p0[i][j] = __hfma2(a0[i], bv[j], p0[i][j]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) p1[i][j] = __hfma2(a1[i], bv[j], p1[i][j]);
        }
        if ((kb & 7) == 7 || nkb == n_kb) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    ggml_gfx900_acc_half2_f32<1>(acc0[i][j], p0[i][j]);
                    p0[i][j] = z2;
                    ggml_gfx900_acc_half2_f32<1>(acc1[i][j], p1[i][j]);
                    p1[i][j] = z2;
                }
        }
        if (nkb < n_kb) {
            half2 ah[4], bh[4];
            if constexpr (IS_Q5K) qkg_dequant_q5k_8(qs, qh, hdr, nkb & 7, ah);
            else                  qkg_dequant_q4k_8(qs, hdr, nkb & 7, ah);
            qkg_cvt_f32_8(b0, b1, bh);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                As[nxt][lc + c][lr] = ah[c];
                Bs[nxt][lc + c][lr] = bh[c];
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = by * 128 + ty * 4 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) {
                    C0[(size_t) col * (size_t) sd0 + r] = acc0[i][j];
                    C1[(size_t) col * (size_t) sd1 + r] = acc1[i][j];
                }
            }
        }
    }
#endif
}


// ============================================================================
// Exp #15: High-Occupancy (occ=4, 16 waves/CU) Single-Buffered 64x16x32 Q4_K/Q5_K
// N <= 32 kernels with register HBM2 prefetch + va[2]/vb[2] LDS pipelining.
// 5.6 KB (single) / 9.98 KB (fused SwiGLU / dual) LDS, 55-63 VGPR, 0 B spill!
// ============================================================================
template <bool IS_Q5K, int SPLIT_K>
__launch_bounds__(128, 4)
static __global__ void gemm_qk_f32_tn_64x16x32_1buf_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int n_sblk   = K >> 8;
    const int sbp      = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end   << 3;
    if (kb_start >= kb_end) return;

    __shared__ half2 As[16][68];
    __shared__ half2 Bs[16][20];

    float acc[4][2] = {};
    half2 p[4][2];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) { p[i][0] = z2; p[i][1] = z2; }

    const int lr     = tid >> 1;
    const int lane   = tid & 1;
    const int lc     = lane * 8;
    const int gm     = bx * 64 + lr;
    const bool vm    = (gm < M);
    const int b_col  = tid >> 3;
    const int b_lane = tid & 7;
    const int gn     = by * 16 + b_col;
    const bool vn    = (gn < N);

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0), qh4 = make_uint4(0, 0, 0, 0), qs4 = make_uint4(0, 0, 0, 0);
    float4 bv = make_float4(0, 0, 0, 0);
    if (vm) {
        const char * bp = a_row + (size_t) (kb_start >> 3) * BLK_SZ;
        hdr = *reinterpret_cast<const uint4 *>(bp);
        if constexpr (IS_Q5K) {
            qh4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
            qs4 = *reinterpret_cast<const uint4 *>(bp + 48 + lane * 16);
        } else {
            qs4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
        }
    }
    if (vn) {
        bv = *reinterpret_cast<const float4 *>(b_row + (size_t) (kb_start << 5) + b_lane * 4);
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int sb = kb & 7, nkb = kb + 1;
        {
            half2 dh, mh, ah[4];
            qkg_decode_dm_sb(hdr, sb, dh, mh);
            if constexpr (IS_Q5K) {
                qkg_dequant_q5k_8_dm(make_uint2(qs4.x, qs4.y), make_uint2(qh4.x, qh4.y), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[lc + c][lr] = ah[c];
                qkg_dequant_q5k_8_dm(make_uint2(qs4.z, qs4.w), make_uint2(qh4.z, qh4.w), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[lc + 4 + c][lr] = ah[c];
            } else {
                qkg_dequant_q4k_8_dm(make_uint2(qs4.x, qs4.y), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[lc + c][lr] = ah[c];
                qkg_dequant_q4k_8_dm(make_uint2(qs4.z, qs4.w), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[lc + 4 + c][lr] = ah[c];
            }
        }
        Bs[b_lane * 2 + 0][b_col] = qkg_pkrtz(bv.x, bv.y);
        Bs[b_lane * 2 + 1][b_col] = qkg_pkrtz(bv.z, bv.w);
        __syncthreads();

        if (nkb < kb_end) {
            const int nsb = nkb & 7;
            if (vm) {
                const char * bp = a_row + (size_t) (nkb >> 3) * BLK_SZ;
                if (nsb == 0) {
                    hdr = *reinterpret_cast<const uint4 *>(bp);
                    if constexpr (IS_Q5K) {
                        qh4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
                        qs4 = *reinterpret_cast<const uint4 *>(bp + 48 + lane * 16);
                    } else {
                        qs4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
                    }
                } else if ((nsb & 1) == 0) {
                    constexpr int QO = IS_Q5K ? 48 : 16;
                    qs4 = *reinterpret_cast<const uint4 *>(bp + QO + 32 * (nsb >> 1) + lane * 16);
                }
            }
            if (vn) {
                bv = *reinterpret_cast<const float4 *>(b_row + (size_t) (nkb << 5) + b_lane * 4);
            }
        }

        uint4 va[2];
        uint2 vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[kk + 1][tx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[kk + 1][ty * 2]);
            }
            const half2 * av  = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bvp = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i][0] = __hfma2(av[i], bvp[0], p[i][0]);
                p[i][1] = __hfma2(av[i], bvp[1], p[i][1]);
            }
        }

        if (sb == 7 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ggml_gfx900_acc_half2_f32<1>(acc[i][0], p[i][0]); p[i][0] = z2;
                ggml_gfx900_acc_half2_f32<1>(acc[i][1], p[i][1]); p[i][1] = z2;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = by * 16 + ty * 2 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 64 + tx * 4 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) C[(size_t) col * (size_t) sd1 + r] = acc[i][j];
                    else atomicAdd(&C[(size_t) col * (size_t) sd1 + r], acc[i][j]);
                }
            }
        }
    }
#endif
}

template <bool IS_Q5K, bool IS_SWIGLU, int SPLIT_K>
__launch_bounds__(256, 4)
static __global__ void gemm_qk_dual_f32_tn_64x16x32_1buf_vega(
        const void * __restrict__ A0_void,
        const void * __restrict__ A1_void,
        const float * __restrict__ B,
        float * __restrict__ C0,
        float * __restrict__ C1,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd0, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid  = threadIdx.x;
    const int is1  = tid >> 7;
    const int ltid = tid & 127;
    const int tx   = ltid & 15;
    const int ty   = ltid >> 4;
    const int n_sblk   = K >> 8;
    const int sbp      = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end   << 3;
    if (kb_start >= kb_end) return;

    __shared__ half2 As[2][16][68];
    __shared__ half2 Bs[16][20];

    float acc[4][2] = {};
    half2 p[4][2];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) { p[i][0] = z2; p[i][1] = z2; }

    const int lr     = ltid >> 1;
    const int lane   = ltid & 1;
    const int lc     = lane * 8;
    const int gm     = bx * 64 + lr;
    const bool vm    = (gm < M);
    const int b_col  = tid >> 4;
    const int b_lane = tid & 15;
    const int gn     = by * 16 + b_col;
    const bool vn    = (gn < N);

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const char * a_row  = reinterpret_cast<const char *>(is1 ? A1_void : A0_void)
                        + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0), qh4 = make_uint4(0, 0, 0, 0), qs4 = make_uint4(0, 0, 0, 0);
    float2 bv = make_float2(0, 0);
    if (vm) {
        const char * bp = a_row + (size_t) (kb_start >> 3) * BLK_SZ;
        hdr = *reinterpret_cast<const uint4 *>(bp);
        if constexpr (IS_Q5K) {
            qh4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
            qs4 = *reinterpret_cast<const uint4 *>(bp + 48 + lane * 16);
        } else {
            qs4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
        }
    }
    if (vn) {
        bv = *reinterpret_cast<const float2 *>(b_row + (size_t) (kb_start << 5) + b_lane * 2);
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int sb = kb & 7, nkb = kb + 1;
        {
            half2 dh, mh, ah[4];
            qkg_decode_dm_sb(hdr, sb, dh, mh);
            if constexpr (IS_Q5K) {
                qkg_dequant_q5k_8_dm(make_uint2(qs4.x, qs4.y), make_uint2(qh4.x, qh4.y), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[is1][lc + c][lr] = ah[c];
                qkg_dequant_q5k_8_dm(make_uint2(qs4.z, qs4.w), make_uint2(qh4.z, qh4.w), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[is1][lc + 4 + c][lr] = ah[c];
            } else {
                qkg_dequant_q4k_8_dm(make_uint2(qs4.x, qs4.y), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[is1][lc + c][lr] = ah[c];
                qkg_dequant_q4k_8_dm(make_uint2(qs4.z, qs4.w), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[is1][lc + 4 + c][lr] = ah[c];
            }
        }
        Bs[b_lane][b_col] = qkg_pkrtz(bv.x, bv.y);
        __syncthreads();

        if (nkb < kb_end) {
            const int nsb = nkb & 7;
            if (vm) {
                const char * bp = a_row + (size_t) (nkb >> 3) * BLK_SZ;
                if (nsb == 0) {
                    hdr = *reinterpret_cast<const uint4 *>(bp);
                    if constexpr (IS_Q5K) {
                        qh4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
                        qs4 = *reinterpret_cast<const uint4 *>(bp + 48 + lane * 16);
                    } else {
                        qs4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
                    }
                } else if ((nsb & 1) == 0) {
                    constexpr int QO = IS_Q5K ? 48 : 16;
                    qs4 = *reinterpret_cast<const uint4 *>(bp + QO + 32 * (nsb >> 1) + lane * 16);
                }
            }
            if (vn) {
                bv = *reinterpret_cast<const float2 *>(b_row + (size_t) (nkb << 5) + b_lane * 2);
            }
        }

        uint4 va[2];
        uint2 vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[is1][0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[is1][kk + 1][tx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[kk + 1][ty * 2]);
            }
            const half2 * av  = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bvp = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i][0] = __hfma2(av[i], bvp[0], p[i][0]);
                p[i][1] = __hfma2(av[i], bvp[1], p[i][1]);
            }
        }

        if (sb == 7 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ggml_gfx900_acc_half2_f32<1>(acc[i][0], p[i][0]); p[i][0] = z2;
                ggml_gfx900_acc_half2_f32<1>(acc[i][1], p[i][1]); p[i][1] = z2;
            }
        }
        __syncthreads();
    }

    if constexpr (IS_SWIGLU) {
        float * smem = reinterpret_cast<float *>(As);
        if (is1) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) smem[(ty * 2 + j) * 64 + tx * 4 + i] = acc[i][j];
        }
        __syncthreads();
        if (!is1) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = by * 16 + ty * 2 + j;
                if (col < N) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int r = bx * 64 + tx * 4 + i;
                        if (r < M) {
                            const float g = acc[i][j];
                            const float u = smem[(ty * 2 + j) * 64 + tx * 4 + i];
                            C0[(size_t) col * (size_t) sd0 + r] = (g * __builtin_amdgcn_rcpf(1.0f + expf(-g))) * u;
                        }
                    }
                }
            }
        }
    } else {
        float * C = is1 ? C1 : C0;
        const int64_t sd = is1 ? sd1 : sd0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = by * 16 + ty * 2 + j;
            if (col < N) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = bx * 64 + tx * 4 + i;
                    if (r < M) {
                        if constexpr (SPLIT_K == 1) C[(size_t) col * (size_t) sd + r] = acc[i][j];
                        else atomicAdd(&C[(size_t) col * (size_t) sd + r], acc[i][j]);
                    }
                }
            }
        }
    }
#endif
}


// =========================================================================
// Exp #18: In-WG split-K=2 + bank-conflict-free (XOR-swizzled As + Bs[18])
//          64x16x32 kernels for Q6_K (output.weight) and Q5_K/Q4_K (attn_o,
//          ffn_down, fc.weight, attn_q), plus 128-thread 32x16x32 dual BCF
//          for Q4_K {Q, gate} and DFlash {K, V}.
// =========================================================================

// Q6_K 64x16x32 in-WG split-K=2 ({0,2,1,3} quad order + BCF):
//   sg=0 handles pair=0 (quads 0,2 -> ql[0..31],  ql[64..95])
//   sg=1 handles pair=1 (quads 1,3 -> ql[32..63], ql[96..127])
//   Both subgroups consume the same 64-byte ql cache line and share qh/sc/d
//   simultaneously while halving active rows in the 4 MB L2 (2.06x less HBM2 fetch).
template <int SPLIT_K>
__launch_bounds__(256, 3)
static __global__ void gemm_q6k_f32_tn_64x16x32_sg2_bcf_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 7;
    const int ltid = tid & 127;
    const int ty   = ltid & 7;
    const int tx   = ltid >> 3;
    const int n_sblk     = K >> 8;
    const int sbp        = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start   = bz * sbp;
    const int sb_end     = min(sb_start + sbp, n_sblk);
    const int step_start = sb_start << 2;
    const int step_end   = sb_end   << 2;
    if (step_start >= step_end) return;

    __shared__ half2 As[2][16][64];
    __shared__ half2 Bs[2][16][18];

    float acc[4][2] = {};
    half2 p[4][2];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) { p[i][0] = z2; p[i][1] = z2; }

    const int lr     = ltid >> 1;
    const int lane   = ltid & 1;
    const int lc     = lane * 8;
    const int gm     = bx * 64 + lr;
    const bool vm    = (gm < M);
    const int b_col  = ltid >> 3;
    const int b_lane = ltid & 7;
    const int gn     = by * 16 + b_col;
    const bool vn    = (gn < N);

    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * sizeof(block_q6_K);
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;
    const half2 h1056   = __float2half2_rn(-1056.0f);

    uint4 ql4 = make_uint4(0, 0, 0, 0), qh4 = make_uint4(0, 0, 0, 0), sc4 = make_uint4(0, 0, 0, 0);
    float d_val = 0.0f;
    float4 bv = make_float4(0, 0, 0, 0);

    auto load_a = [&](int st_idx) {
        if (!vm) return;
        const int st = st_idx & 3, ip = st >> 1, hi = st & 1;
        const char * bp = a_row + (size_t) (st_idx >> 2) * sizeof(block_q6_K);
        if (st == 0) {
            sc4   = qkg_load_u4_a2(bp + 192);
            d_val = __half2float(*reinterpret_cast<const half *>(bp + 208));
        }
        if (hi == 0) {
            qh4 = qkg_load_u4_a2(bp + 128 + 32 * ip + lane * 16);
            ql4 = qkg_load_u4_a2(bp + 64 * ip + 32 * sg + lane * 16);
        }
    };
    auto b_off = [&](int st_idx) -> size_t {
        const int sblk = st_idx >> 2, st = st_idx & 3, ip = st >> 1, hi = st & 1;
        return ((size_t) sblk << 8) + (size_t) ((ip * 4 + sg + 2 * hi) << 5);
    };

    load_a(step_start);
    if (vn) bv = *reinterpret_cast<const float4 *>(b_row + b_off(step_start) + b_lane * 4);

    for (int st_idx = step_start; st_idx < step_end; ++st_idx) {
        const int st = st_idx & 3, ip = st >> 1, hi = st & 1;
        const int quad = sg + 2 * hi, sb_real = ip * 4 + quad, nst = st_idx + 1;
        {
            const int sc_idx = 2 * sb_real + lane;
            const uint32_t sc_word = (sc_idx < 4) ? sc4.x : ((sc_idx < 8) ? sc4.y : ((sc_idx < 12) ? sc4.z : sc4.w));
            const int8_t sc_b = (int8_t) ((sc_word >> ((sc_idx & 3) * 8)) & 0xFFu);
            const half2 dh = __float2half2_rn(d_val * (float) sc_b);
            const int ql_sh = hi ? 4 : 0, qh_sh = quad * 2, lr_s = lr ^ (lane << 4);
            auto emit = [&](int c, uint32_t qlw, uint32_t qhw) {
                const uint32_t q = ((qlw >> ql_sh) & 0x0F0F0F0Fu) | (((qhw >> qh_sh) & 0x03030303u) << 4);
                As[sg][lc + c + 0][lr_s] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q, 0x05010500u)), h1056), dh);
                As[sg][lc + c + 1][lr_s] = __hmul2(__hadd2(qkg_u32_to_h2(__builtin_amdgcn_perm(0x64006400u, q, 0x05030502u)), h1056), dh);
            };
            emit(0, ql4.x, qh4.x);
            emit(2, ql4.y, qh4.y);
            emit(4, ql4.z, qh4.z);
            emit(6, ql4.w, qh4.w);
        }
        Bs[sg][b_lane * 2 + 0][b_col] = qkg_pkrtz(bv.x, bv.y);
        Bs[sg][b_lane * 2 + 1][b_col] = qkg_pkrtz(bv.z, bv.w);
        __syncthreads();

        if (nst < step_end) {
            load_a(nst);
            if (vn) bv = *reinterpret_cast<const float4 *>(b_row + b_off(nst) + b_lane * 4);
        }

        uint4 va[2];
        uint2 vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[sg][0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[sg][0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                const int ntx = tx ^ (((kk + 1) >> 3) << 2);
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[sg][kk + 1][ntx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[sg][kk + 1][ty * 2]);
            }
            const half2 * av  = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bvp = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i][0] = __hfma2(av[i], bvp[0], p[i][0]);
                p[i][1] = __hfma2(av[i], bvp[1], p[i][1]);
            }
        }

        if (st == 3 || nst == step_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ggml_gfx900_acc_half2_f32<1>(acc[i][0], p[i][0]); p[i][0] = z2;
                ggml_gfx900_acc_half2_f32<1>(acc[i][1], p[i][1]); p[i][1] = z2;
            }
        }
        __syncthreads();
    }

    float * smem = reinterpret_cast<float *>(As);
    if (sg == 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) smem[(ty * 2 + j) * 64 + tx * 4 + i] = acc[i][j];
    }
    __syncthreads();
    if (sg == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = by * 16 + ty * 2 + j;
            if (col < N) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = bx * 64 + tx * 4 + i;
                    if (r < M) {
                        const float val = acc[i][j] + smem[(ty * 2 + j) * 64 + tx * 4 + i];
                        if constexpr (SPLIT_K == 1) C[(size_t) col * (size_t) sd1 + r] = val;
                        else atomicAdd(&C[(size_t) col * (size_t) sd1 + r], val);
                    }
                }
            }
        }
    }
#endif
}

// Q5_K/Q4_K 64x16x32 in-WG split-K=2 + BCF:
//   sg=0 handles sb 0,1,4,5 (qs chunks 0,2); sg=1 handles sb 2,3,6,7 (qs chunks 1,3).
//   Eliminates external split-K memset/atomics for attn_o (sk=1) and cuts Q4_K ffn_down/fc/attn_q.
template <bool IS_Q5K, int SPLIT_K>
__launch_bounds__(256, IS_Q5K ? 3 : 4)
static __global__ void gemm_qk_f32_tn_64x16x32_sg2_bcf_vega(
        const void * __restrict__ A_void,
        const float * __restrict__ B,
        float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 7;
    const int ltid = tid & 127;
    const int ty   = ltid & 7;
    const int tx   = ltid >> 3;
    const int n_sblk     = K >> 8;
    const int sbp        = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start   = bz * sbp;
    const int sb_end     = min(sb_start + sbp, n_sblk);
    const int step_start = sb_start << 2;
    const int step_end   = sb_end   << 2;
    if (step_start >= step_end) return;

    __shared__ half2 As[2][16][64];
    __shared__ half2 Bs[2][16][18];

    float acc[4][2] = {};
    half2 p[4][2];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) { p[i][0] = z2; p[i][1] = z2; }

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    constexpr int QO = IS_Q5K ? 48 : 16;
    const int lr     = ltid >> 1;
    const int lane   = ltid & 1;
    const int lc     = lane * 8;
    const int gm     = bx * 64 + lr;
    const bool vm    = (gm < M);
    const int b_col  = ltid >> 3;
    const int b_lane = ltid & 7;
    const int gn     = by * 16 + b_col;
    const bool vn    = (gn < N);

    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0), qh4 = make_uint4(0, 0, 0, 0), qs4 = make_uint4(0, 0, 0, 0);
    float4 bv = make_float4(0, 0, 0, 0);

    auto step_sb = [&](int st) -> int { return ((st & 2) << 1) + (sg << 1) + (st & 1); };
    auto load_a = [&](int st_idx) {
        if (!vm) return;
        const int st = st_idx & 3;
        const char * bp = a_row + (size_t) (st_idx >> 2) * BLK_SZ;
        if (st == 0) {
            hdr = *reinterpret_cast<const uint4 *>(bp);
            if constexpr (IS_Q5K) {
                qh4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
            }
        }
        if ((st & 1) == 0) {
            const int chunk = (st & 2) + sg;
            qs4 = *reinterpret_cast<const uint4 *>(bp + QO + 32 * chunk + lane * 16);
        }
    };

    load_a(step_start);
    if (vn) {
        const int sb = step_sb(step_start & 3);
        bv = *reinterpret_cast<const float4 *>(b_row + ((size_t) (step_start >> 2) << 8) + ((size_t) sb << 5) + b_lane * 4);
    }

    for (int st_idx = step_start; st_idx < step_end; ++st_idx) {
        const int st = st_idx & 3, sb = step_sb(st), nst = st_idx + 1;
        {
            half2 dh, mh;
            qkg_decode_dm_sb(hdr, sb, dh, mh);
            half2 ah[4];
            const int lr_s = lr ^ (lane << 4);
            if constexpr (IS_Q5K) {
                qkg_dequant_q5k_8_dm(make_uint2(qs4.x, qs4.y), make_uint2(qh4.x, qh4.y), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[sg][lc + c][lr_s] = ah[c];
                qkg_dequant_q5k_8_dm(make_uint2(qs4.z, qs4.w), make_uint2(qh4.z, qh4.w), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[sg][lc + 4 + c][lr_s] = ah[c];
            } else {
                qkg_dequant_q4k_8_dm(make_uint2(qs4.x, qs4.y), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[sg][lc + c][lr_s] = ah[c];
                qkg_dequant_q4k_8_dm(make_uint2(qs4.z, qs4.w), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[sg][lc + 4 + c][lr_s] = ah[c];
            }
        }
        Bs[sg][b_lane * 2 + 0][b_col] = qkg_pkrtz(bv.x, bv.y);
        Bs[sg][b_lane * 2 + 1][b_col] = qkg_pkrtz(bv.z, bv.w);
        __syncthreads();

        if (nst < step_end) {
            load_a(nst);
            if (vn) {
                const int nsb = step_sb(nst & 3);
                bv = *reinterpret_cast<const float4 *>(b_row + ((size_t) (nst >> 2) << 8) + ((size_t) nsb << 5) + b_lane * 4);
            }
        }

        uint4 va[2];
        uint2 vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[sg][0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[sg][0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                const int ntx = tx ^ (((kk + 1) >> 3) << 2);
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[sg][kk + 1][ntx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[sg][kk + 1][ty * 2]);
            }
            const half2 * av  = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bvp = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i][0] = __hfma2(av[i], bvp[0], p[i][0]);
                p[i][1] = __hfma2(av[i], bvp[1], p[i][1]);
            }
        }

        if (st == 3 || nst == step_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ggml_gfx900_acc_half2_f32<1>(acc[i][0], p[i][0]); p[i][0] = z2;
                ggml_gfx900_acc_half2_f32<1>(acc[i][1], p[i][1]); p[i][1] = z2;
            }
        }
        __syncthreads();
    }

    float * smem = reinterpret_cast<float *>(As);
    if (sg == 1) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) smem[(ty * 2 + j) * 64 + tx * 4 + i] = acc[i][j];
    }
    __syncthreads();
    if (sg == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = by * 16 + ty * 2 + j;
            if (col < N) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = bx * 64 + tx * 4 + i;
                    if (r < M) {
                        const float val = acc[i][j] + smem[(ty * 2 + j) * 64 + tx * 4 + i];
                        if constexpr (SPLIT_K == 1) C[(size_t) col * (size_t) sd1 + r] = val;
                        else atomicAdd(&C[(size_t) col * (size_t) sd1 + r], val);
                    }
                }
            }
        }
    }
#endif
}

// 128-thread (2-wave) 32x16x32 Dual BCF kernel for Q4_K {Q, gate} (M=4096) & DFlash {K, V} (M=1024):
//   Wave 0 computes 32 rows of A0, Wave 1 computes 32 rows of A1, sharing Bs[16][18] (5.2 KB LDS, 60 VGPR, 0 B spill).
template <bool IS_Q5K, bool IS_SWIGLU, int SPLIT_K>
__launch_bounds__(128, 4)
static __global__ void gemm_qk_dual_f32_tn_32x16x32_1buf_bcf_vega(
        const void * __restrict__ A0_void,
        const void * __restrict__ A1_void,
        const float * __restrict__ B,
        float * __restrict__ C0,
        float * __restrict__ C1,
        const int M, const int N, const int K,
        const int64_t sb1, const int64_t sd0, const int64_t sd1) {
#if defined(__gfx900__)
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
    const int tid  = threadIdx.x;
    const int is1  = tid >> 6;
    const int ltid = tid & 63;
    const int ty   = ltid & 7;
    const int tx   = ltid >> 3;
    const int n_sblk   = K >> 8;
    const int sbp      = (n_sblk + SPLIT_K - 1) / SPLIT_K;
    const int sb_start = bz * sbp;
    const int sb_end   = min(sb_start + sbp, n_sblk);
    const int kb_start = sb_start << 3;
    const int kb_end   = sb_end   << 3;
    if (kb_start >= kb_end) return;

    __shared__ half2 As[2][16][32];
    __shared__ half2 Bs[16][18];

    float acc[4][2] = {};
    half2 p[4][2];
    const half2 z2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) { p[i][0] = z2; p[i][1] = z2; }

    constexpr size_t BLK_SZ = IS_Q5K ? sizeof(block_q5_K) : sizeof(block_q4_K);
    const int lr     = ltid >> 1;
    const int lane   = ltid & 1;
    const int lc     = lane * 8;
    const int gm     = bx * 32 + lr;
    const bool vm    = (gm < M);
    const int b_col  = tid >> 3;
    const int b_lane = tid & 7;
    const int gn     = by * 16 + b_col;
    const bool vn    = (gn < N);

    const void * A_void = is1 ? A1_void : A0_void;
    const char * a_row  = reinterpret_cast<const char *>(A_void) + (size_t) min(gm, M - 1) * (size_t) n_sblk * BLK_SZ;
    const float * b_row = B + (size_t) min(gn, N - 1) * (size_t) sb1;

    uint4 hdr = make_uint4(0, 0, 0, 0), qh4 = make_uint4(0, 0, 0, 0), qs4 = make_uint4(0, 0, 0, 0);
    float4 bv = make_float4(0, 0, 0, 0);

    if (vm) {
        const char * bp = a_row + (size_t) (kb_start >> 3) * BLK_SZ;
        hdr = *reinterpret_cast<const uint4 *>(bp);
        if constexpr (IS_Q5K) {
            qh4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
            qs4 = *reinterpret_cast<const uint4 *>(bp + 48 + lane * 16);
        } else {
            qs4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
        }
    }
    if (vn) bv = *reinterpret_cast<const float4 *>(b_row + (size_t) (kb_start << 5) + b_lane * 4);

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int sb  = kb & 7;
        const int nkb = kb + 1;
        {
            half2 dh, mh;
            qkg_decode_dm_sb(hdr, sb, dh, mh);
            half2 ah[4];
            const int lr_s = lr ^ (lane << 4);
            if constexpr (IS_Q5K) {
                qkg_dequant_q5k_8_dm(make_uint2(qs4.x, qs4.y), make_uint2(qh4.x, qh4.y), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[is1][lc + c][lr_s] = ah[c];
                qkg_dequant_q5k_8_dm(make_uint2(qs4.z, qs4.w), make_uint2(qh4.z, qh4.w), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[is1][lc + 4 + c][lr_s] = ah[c];
            } else {
                qkg_dequant_q4k_8_dm(make_uint2(qs4.x, qs4.y), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[is1][lc + c][lr_s] = ah[c];
                qkg_dequant_q4k_8_dm(make_uint2(qs4.z, qs4.w), dh, mh, sb, ah);
#pragma unroll
                for (int c = 0; c < 4; ++c) As[is1][lc + 4 + c][lr_s] = ah[c];
            }
        }
        Bs[b_lane * 2 + 0][b_col] = qkg_pkrtz(bv.x, bv.y);
        Bs[b_lane * 2 + 1][b_col] = qkg_pkrtz(bv.z, bv.w);
        __syncthreads();

        if (nkb < kb_end) {
            const int nsb = nkb & 7;
            if (vm) {
                const char * bp = a_row + (size_t) (nkb >> 3) * BLK_SZ;
                if (nsb == 0) {
                    hdr = *reinterpret_cast<const uint4 *>(bp);
                    if constexpr (IS_Q5K) {
                        qh4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
                        qs4 = *reinterpret_cast<const uint4 *>(bp + 48 + lane * 16);
                    } else {
                        qs4 = *reinterpret_cast<const uint4 *>(bp + 16 + lane * 16);
                    }
                } else if ((nsb & 1) == 0) {
                    constexpr int QO = IS_Q5K ? 48 : 16;
                    qs4 = *reinterpret_cast<const uint4 *>(bp + QO + 32 * (nsb >> 1) + lane * 16);
                }
            }
            if (vn) bv = *reinterpret_cast<const float4 *>(b_row + (size_t) (nkb << 5) + b_lane * 4);
        }

        uint4 va[2];
        uint2 vb[2];
        va[0] = *reinterpret_cast<const uint4 *>(&As[is1][0][tx * 4]);
        vb[0] = *reinterpret_cast<const uint2 *>(&Bs[0][ty * 2]);
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            if (kk + 1 < 16) {
                const int ntx = tx ^ (((kk + 1) >> 3) << 2);
                va[(kk + 1) & 1] = *reinterpret_cast<const uint4 *>(&As[is1][kk + 1][ntx * 4]);
                vb[(kk + 1) & 1] = *reinterpret_cast<const uint2 *>(&Bs[kk + 1][ty * 2]);
            }
            const half2 * av  = reinterpret_cast<const half2 *>(&va[kk & 1]);
            const half2 * bvp = reinterpret_cast<const half2 *>(&vb[kk & 1]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i][0] = __hfma2(av[i], bvp[0], p[i][0]);
                p[i][1] = __hfma2(av[i], bvp[1], p[i][1]);
            }
        }

        if (sb == 7 || nkb == kb_end) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ggml_gfx900_acc_half2_f32<1>(acc[i][0], p[i][0]); p[i][0] = z2;
                ggml_gfx900_acc_half2_f32<1>(acc[i][1], p[i][1]); p[i][1] = z2;
            }
        }
        __syncthreads();
    }

    float * C = is1 ? C1 : C0;
    const int64_t sd = is1 ? sd1 : sd0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = by * 16 + ty * 2 + j;
        if (col < N) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = bx * 32 + tx * 4 + i;
                if (r < M) {
                    if constexpr (SPLIT_K == 1) C[(size_t) col * (size_t) sd + r] = acc[i][j];
                    else atomicAdd(&C[(size_t) col * (size_t) sd + r], acc[i][j]);
                }
            }
        }
    }
#endif
}

static bool ggml_hip_gemm_qk_vega_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_HIP_GEMM_QK_VEGA");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

static int ggml_hip_gemm_qk_vega_max_n() {
    static const int max_n = []() {
        const char * env = std::getenv("GGML_HIP_GEMM_QK_VEGA_MAX_N");
        return env ? std::atoi(env) : 512;
    }();
    return max_n;
}

static bool ggml_hip_try_gemm_qk_vega(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ggml_hip_gemm_qk_vega_enabled()) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int M = (int) src0->ne[1];
    const int N = (int) src1->ne[1];
    const int K = (int) src0->ne[0];
    if (K <= 0 || (K & 255) != 0 || M <= 0 || N <= 0) {
        return false;
    }
    if (N > ggml_hip_gemm_qk_vega_max_n()) {
        return false;
    }
    if (src0->type == GGML_TYPE_Q6_K && N > 32 && M > 1024) {
        return false;
    }
    const int64_t sb1 = src1->nb[1] / sizeof(float);
    const int64_t sd1 = dst->nb[1]  / sizeof(float);
    if ((sb1 & 3) != 0 || ((uintptr_t) src1->data & 15) != 0) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q6_K && ((uintptr_t) src0->data & 3) != 0) {
        return false;
    }
    if (src0->type == GGML_TYPE_Q6_K && ((uintptr_t) src0->data & 1) != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const float * B = (const float *) src1->data;
    float * C = (float *) dst->data;

    if (N <= 32) {
        const int gy = (N + 15) / 16;
        const int n_sblk = K >> 8;
        if (src0->type == GGML_TYPE_Q6_K) {
            if (M >= 4096) {
                gemm_q6k_f32_tn_64x16x32_sg2_bcf_vega<1><<<dim3((M + 63) / 64, gy, 1), 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            } else {
                const int gx = (M + 15) / 16;
                const bool use_sk4 = (gx * gy <= 64 && n_sblk >= 8);
                if (use_sk4) {
                    CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
                }
                dim3 grid(gx, gy, use_sk4 ? 4 : 1);
                if (use_sk4) gemm_q6k_f32_tn_n16_coal_vega<4><<<grid, 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
                else         gemm_q6k_f32_tn_n16_coal_vega<1><<<grid, 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        const int gx = (M + 63) / 64;
        if (gx * gy <= 128 && n_sblk >= 8) {
            const int gx32 = (M + 31) / 32;
            if (src0->type == GGML_TYPE_Q4_K) {
                if (gx * gy <= 64 && n_sblk >= 16) {
                    CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
                    gemm_qk_f32_tn_64x16x32_sg2_bcf_vega<false, 2><<<dim3(gx, gy, 2), 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
                } else if (n_sblk >= 48) {
                    CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
                    gemm_qk_f32_tn_64x16x32_sg2_bcf_vega<false, 4><<<dim3(gx, gy, 4), 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
                } else if (gx * gy >= 64) {
                    gemm_qk_f32_tn_64x16x32_sg2_bcf_vega<false, 1><<<dim3(gx, gy, 1), 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
                } else {
                    CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
                    gemm_qk_f32_tn_w64_32x16x32_vega<false, 2><<<dim3(gx32, gy, 2), 64, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
                }
            } else if (n_sblk >= 36) {
                CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
                gemm_qk_f32_tn_64x16x32_1buf_vega<true, 4><<<dim3(gx, gy, 4), 128, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            } else if (gx * gy >= 64) {
                gemm_qk_f32_tn_64x16x32_sg2_bcf_vega<true, 1><<<dim3(gx, gy, 1), 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            } else {
                CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
                gemm_qk_f32_tn_w64_32x16x32_vega<true, 2><<<dim3(gx32, gy, 2), 64, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            }
        } else {
            dim3 grid(gx, gy, 1);
            if (src0->type == GGML_TYPE_Q4_K) {
                gemm_qk_f32_tn_64x16x32_1buf_vega<false, 1><<<grid, 128, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            } else {
                gemm_qk_f32_tn_64x16x32_1buf_vega<true, 1><<<grid, 128, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (src0->type == GGML_TYPE_Q6_K) {
        const int gx = (M + 63) / 64;
        const int gy = (N + 63) / 64;
        const int n_sblk = K >> 8;
        const int sk = (gx * gy <= 8 && n_sblk >= 16) ? 8 : ((n_sblk >= 8) ? 4 : 1);
        if (sk > 1) {
            CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
        }
        if (sk == 8) {
            gemm_q6k_f32_tn_64x64x32_vega<8><<<dim3(gx, gy, 8), 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
        } else if (sk == 4) {
            gemm_q6k_f32_tn_64x64x32_vega<4><<<dim3(gx, gy, 4), 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
        } else {
            gemm_q6k_f32_tn_64x64x32_vega<1><<<dim3(gx, gy, 1), 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (N <= 64) {
        dim3 grid((M + 63) / 64, (N + 63) / 64);
        if (src0->type == GGML_TYPE_Q5_K) {
            gemm_qk_f32_tn_64x64x32_vega<true><<<grid, 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
        } else {
            gemm_qk_f32_tn_64x64x32_vega<false><<<grid, 256, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
        }
    } else {
        const int gx = (M + 127) / 128;
        const int gy = (N + 127) / 128;
        const int n_sblk = K >> 8;
        if (gx * gy <= 128 && n_sblk >= 36) {
            CUDA_CHECK(cudaMemsetAsync(C, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
            dim3 grid(gx, gy, 3);
            if (src0->type == GGML_TYPE_Q5_K) {
                gemm_qk_f32_tn_128x128x32_sk3_vega<true><<<grid, 512, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            } else {
                gemm_qk_f32_tn_128x128x32_sk3_vega<false><<<grid, 512, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            }
        } else {
            dim3 grid(gx, gy);
            if (src0->type == GGML_TYPE_Q5_K) {
                gemm_qk_f32_tn_128x128x32_vega<true><<<grid, 512, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            } else {
                gemm_qk_f32_tn_128x128x32_vega<false><<<grid, 512, 0, stream>>>(src0->data, B, C, M, N, K, sb1, sd1);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}


static bool ggml_hip_fused_swiglu_gemm_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_HIP_FUSED_SWIGLU_GEMM");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

static bool ggml_hip_try_gemm_qk_swiglu_vega_impl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate,
        const ggml_tensor * w_up,
        const ggml_tensor * x,
        ggml_tensor * dst) {
    if (!ggml_hip_gemm_qk_vega_enabled() || !ggml_hip_fused_swiglu_gemm_enabled()) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) {
        return false;
    }
    if ((w_gate->type != GGML_TYPE_Q5_K && w_gate->type != GGML_TYPE_Q4_K) || w_up->type != w_gate->type) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != w_up->ne[1]) {
        return false;
    }
    if (w_gate->ne[2] != 1 || w_gate->ne[3] != 1 || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(w_gate) || !ggml_is_contiguous(w_up) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int M = (int) w_gate->ne[1];
    const int N = (int) x->ne[1];
    const int K = (int) w_gate->ne[0];
    if (K <= 0 || (K & 255) != 0 || M <= 0 || N < 5 || N > ggml_hip_gemm_qk_vega_max_n()) {
        return false;
    }
    if (N > 32 && N <= 64) {
        return false;
    }
    const int64_t sb1 = x->nb[1]   / sizeof(float);
    const int64_t sd1 = dst->nb[1] / sizeof(float);
    if ((sb1 & 3) != 0 || ((uintptr_t) x->data & 15) != 0 ||
        ((uintptr_t) w_gate->data & 3) != 0 || ((uintptr_t) w_up->data & 3) != 0) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    if (N <= 32) {
        if (M < 1024) {
            return false;
        }
        dim3 grid((M + 63) / 64, (N + 15) / 16, 1);
        if (w_gate->type == GGML_TYPE_Q5_K) {
            gemm_qk_dual_f32_tn_64x16x32_1buf_vega<true, true, 1><<<grid, 256, 0, stream>>>(
                w_gate->data, w_up->data, (const float *) x->data, (float *) dst->data, nullptr, M, N, K, sb1, sd1, sd1);
        } else {
            gemm_qk_dual_f32_tn_64x16x32_1buf_vega<false, true, 1><<<grid, 256, 0, stream>>>(
                w_gate->data, w_up->data, (const float *) x->data, (float *) dst->data, nullptr, M, N, K, sb1, sd1, sd1);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    dim3 grid((M + 63) / 64, (N + 127) / 128);
    if (w_gate->type == GGML_TYPE_Q5_K) {
        gemm_qk_swiglu_f32_tn_64x128x32_vega<true><<<grid, 512, 0, stream>>>(
            w_gate->data, w_up->data, (const float *) x->data, (float *) dst->data, M, N, K, sb1, sd1);
    } else {
        gemm_qk_swiglu_f32_tn_64x128x32_vega<false><<<grid, 512, 0, stream>>>(
            w_gate->data, w_up->data, (const float *) x->data, (float *) dst->data, M, N, K, sb1, sd1);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}


static bool ggml_hip_fused_dual_gemm_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_HIP_FUSED_DUAL_GEMM");
        return !(env && env[0] == '0');
    }();
    return enabled;
}

static bool ggml_hip_try_gemm_qk_dual_vega_impl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w0,
        const ggml_tensor * w1,
        const ggml_tensor * x,
        ggml_tensor * dst0,
        ggml_tensor * dst1) {
    if (!ggml_hip_gemm_qk_vega_enabled() || !ggml_hip_fused_dual_gemm_enabled()) {
        return false;
    }
    if (ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_VEGA) {
        return false;
    }
    if (w0->type != w1->type) {
        return false;
    }
    if (w0->type != GGML_TYPE_Q4_K && w0->type != GGML_TYPE_Q5_K && w0->type != GGML_TYPE_Q6_K) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || dst0->type != GGML_TYPE_F32 || dst1->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst0->data == dst1->data) {
        return false;
    }
    if (w0->ne[0] != w1->ne[0] || w0->ne[1] != w1->ne[1]) {
        return false;
    }
    if (w0->ne[2] != 1 || w0->ne[3] != 1 || w1->ne[2] != 1 || w1->ne[3] != 1 ||
        x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(w0) || !ggml_is_contiguous(w1) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(dst0) || !ggml_is_contiguous(dst1)) {
        return false;
    }
    const int M = (int) w0->ne[1];
    const int N = (int) x->ne[1];
    const int K = (int) w0->ne[0];
    if (K <= 0 || (K & 255) != 0 || M <= 0 || N < 5 || N > ggml_hip_gemm_qk_vega_max_n()) {
        return false;
    }
    const int64_t sb1 = x->nb[1]    / sizeof(float);
    const int64_t sd0 = dst0->nb[1] / sizeof(float);
    const int64_t sd1 = dst1->nb[1] / sizeof(float);
    if ((sb1 & 3) != 0 || ((uintptr_t) x->data & 15) != 0) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const float * B = (const float *) x->data;
    float * C0 = (float *) dst0->data;
    float * C1 = (float *) dst1->data;

    if (w0->type == GGML_TYPE_Q6_K) {
        if (M > 1024 || ((uintptr_t) w0->data & 1) != 0 || ((uintptr_t) w1->data & 1) != 0) {
            return false;
        }
        const int gx0 = (M + 63) / 64;
        const int n_sblk = K >> 8;
        if (N <= 32) {
            const int gy = (N + 15) / 16;
            if (gx0 * gy <= 8 && n_sblk >= 13) {
                CUDA_CHECK(cudaMemsetAsync(C0, 0, (size_t) N * (size_t) sd0 * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(C1, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
                gemm_q6k_dual_f32_tn_64x16x32_1buf_0213_vega<13><<<dim3(gx0, gy, 13), 256, 0, stream>>>(
                    w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
            } else if (gx0 * gy <= 32 && n_sblk >= 8) {
                CUDA_CHECK(cudaMemsetAsync(C0, 0, (size_t) N * (size_t) sd0 * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(C1, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
                gemm_q6k_dual_f32_tn_64x16x32_1buf_0213_vega<4><<<dim3(gx0, gy, 4), 256, 0, stream>>>(
                    w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
            } else {
                gemm_q6k_dual_f32_tn_64x16x32_1buf_0213_vega<1><<<dim3(gx0, gy, 1), 256, 0, stream>>>(
                    w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        const int gy = (N + 63) / 64;
        const int sk = (n_sblk >= 8) ? 4 : 1;
        if (sk > 1) {
            CUDA_CHECK(cudaMemsetAsync(C0, 0, (size_t) N * (size_t) sd0 * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(C1, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
            gemm_q6k_dual_f32_tn_64x64x32_vega<4><<<dim3(gx0 * 2, gy, 4), 256, 0, stream>>>(
                w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
        } else {
            gemm_q6k_dual_f32_tn_64x64x32_vega<1><<<dim3(gx0 * 2, gy, 1), 256, 0, stream>>>(
                w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (M < 1024 || ((uintptr_t) w0->data & 3) != 0 || ((uintptr_t) w1->data & 3) != 0) {
        return false;
    }
    if (N <= 32) {
        const int gx = (M + 63) / 64;
        const int gy = (N + 15) / 16;
        const int n_sblk = K >> 8;
        if (gx * gy <= 128 && n_sblk >= 16) {
            CUDA_CHECK(cudaMemsetAsync(C0, 0, (size_t) N * (size_t) sd0 * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(C1, 0, (size_t) N * (size_t) sd1 * sizeof(float), stream));
            if (w0->type == GGML_TYPE_Q5_K) {
                gemm_qk_dual_f32_tn_64x16x32_1buf_vega<true, false, 4><<<dim3(gx, gy, 4), 256, 0, stream>>>(
                    w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
            } else {
                const int gx32 = (M + 31) / 32;
                if (gx32 * gy <= 64) {
                    gemm_qk_dual_f32_tn_32x16x32_1buf_bcf_vega<false, false, 4><<<dim3(gx32, gy, 4), 128, 0, stream>>>(
                        w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
                } else {
                    gemm_qk_dual_f32_tn_32x16x32_1buf_bcf_vega<false, false, 2><<<dim3(gx32, gy, 2), 128, 0, stream>>>(
                        w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
                }
            }
        } else {
            dim3 grid(gx, gy, 1);
            if (w0->type == GGML_TYPE_Q5_K) {
                gemm_qk_dual_f32_tn_64x16x32_1buf_vega<true, false, 1><<<grid, 256, 0, stream>>>(
                    w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
            } else {
                gemm_qk_dual_f32_tn_64x16x32_1buf_vega<false, false, 1><<<grid, 256, 0, stream>>>(
                    w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (N <= 64) {
        return false;
    }
    dim3 grid((M + 63) / 64, (N + 127) / 128);
    if (w0->type == GGML_TYPE_Q5_K) {
        gemm_qk_dual_f32_tn_64x128x32_vega<true><<<grid, 512, 0, stream>>>(
            w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
    } else {
        gemm_qk_dual_f32_tn_64x128x32_vega<false><<<grid, 512, 0, stream>>>(
            w0->data, w1->data, B, C0, C1, M, N, K, sb1, sd0, sd1);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // GGML_USE_HIP
