// Standalone Vega 10 (gfx900) Interleaved Dual-X Shared-Y Fused Q6_K SoA MoE Gate+Up -> SwiGLU -> Q8_1_MMQ (Exp #83 V3d).
// Holds uint4 tile_xug[16*65] (16,640 B, interleaved {xu01,xu23,xg01,xg23}) + tile_y (2,048 B) = 18,688 B LDS (3 WGs/CU, 0 B spills):
// - ds_write_b128 & ds_read_b128 for interleaved X_up+X_gate (0 bank conflicts, -50% X LDS instructions)!
// - HALVES __syncthreads() barriers (16 -> 8 per kb0)!
// - HALVES ds_read_b128(tile_y) LDS reads (each yv feeds BOTH acc_u and acc_g)!
// - HALVES Y HBM2 loads & unpack_y VALU!
// - Eliminates 100% of intermediate F32 gate/up HBM2 traffic (-34 GB/15K) & quantize_swiglu_mmq_q8_1 (-2,028 launches)!
// - 100% bit-exact logits vs unfused path. Kill switch: GGML_HIP_MOE_Q6K_GU_SWIGLU=0.

#include "common.cuh"
#include "common-math.cuh"
#include "mmq-config.cuh"
#include "quantize-types.cuh"

#include <cstdlib>

#if defined(GGML_USE_HIP)

#if defined(__gfx900__)
static __device__ __forceinline__ half2 gu_u32_to_half2(const uint32_t u) {
    union { uint32_t u32; half2 h2; } v;
    v.u32 = u;
    return v.h2;
}

static __device__ __forceinline__ uint32_t gu_half2_to_u32(const half2 h) {
    union { uint32_t u32; half2 h2; } v;
    v.h2 = h;
    return v.u32;
}

static __device__ __forceinline__ uint64_t gu_saddr_base(const void * p) {
    const uint64_t u  = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) (u & 0xFFFFFFFFull));
    const uint32_t hi = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) (u >> 32));
    return ((uint64_t) hi << 32) | (uint64_t) lo;
}

static __device__ __forceinline__ uint32_t gu_saddr_u32(uint64_t s_base, uint32_t v_off) {
    uint32_t res;
    asm volatile("global_load_dword %0, %1, %2" : "=v"(res) : "v"(v_off), "s"(s_base) : "memory");
    return res;
}

template <int OFF>
static __device__ __forceinline__ uint32_t gu_saddr_u32_off(uint64_t s_base, uint32_t v_off) {
    uint32_t res;
    asm volatile("global_load_dword %0, %1, %2 offset:%3" : "=v"(res) : "v"(v_off), "s"(s_base), "i"(OFF) : "memory");
    return res;
}

static __device__ __forceinline__ uint32_t gu_saddr_u16(uint64_t s_base, uint32_t v_off) {
    uint32_t res;
    asm volatile("global_load_ushort %0, %1, %2" : "=v"(res) : "v"(v_off), "s"(s_base) : "memory");
    return res;
}

static __device__ __forceinline__ void gu_vmcnt0() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

static __device__ __forceinline__ uint32_t gu_pin_v(uint32_t x) {
    asm volatile("" : "+v"(x));
    return x;
}
static __device__ __forceinline__ uint32_t gu_bfi(uint32_t mask, uint32_t a, uint32_t b) {
    uint32_t res;
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(res) : "v"(mask), "v"(a), "v"(b));
    return res;
}

template <int SUB_C, int DPP_SC, int DPP_QH>
static __device__ __forceinline__ void gu_unpack_x_dual_j32(
        uint4 * __restrict__ tile_xug, const uint32_t tid_base,
        const half2 du01, const half2 du23, const half2 dg01, const half2 dg23,
        const uint32_t * __restrict__ scu, const uint32_t * __restrict__ scg,
        const int * __restrict__ qlu, const int * __restrict__ qlg,
        const int * __restrict__ qhu, const int * __restrict__ qhg) {
    constexpr int X_STRIDE = 65;
    const uint32_t tid_v = gu_pin_v(tid_base);
    const uint32_t t     = tid_v & 15u;
    const uint32_t row0  = tid_v >> 4;
    const uint32_t sh    = (t & 8u) >> 2;
    const uint32_t sh0   = 4u - sh;
    const uint32_t sc_b  = t >> 2;
    const uint32_t sc_perm_sel = sc_b | ((sc_b + 4u) << 8);
    const half2 bias_q6 = __float2half2_rn(-1056.0f);
    const half2 bias_q8 = __float2half2_rn(-1152.0f);
    const uint32_t dst_base = t * X_STRIDE + row0;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int b = p * 2;
        const half2 du = (p == 0) ? du01 : du23;
        const half2 dg = (p == 0) ? dg01 : dg23;
        const uint32_t sa0 = __builtin_amdgcn_mov_dpp(scu[b + 0], DPP_SC, 0xf, 0xf, true);
        const uint32_t sa1 = __builtin_amdgcn_mov_dpp(scu[b + 1], DPP_SC, 0xf, 0xf, true);
        const uint32_t pu  = __builtin_amdgcn_perm(sa1, sa0, sc_perm_sel) ^ 0x00008080u;
        const half2 scu_p  = __hmul2(du, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, pu, 0x05010500u)), bias_q8));
        const uint32_t sb0 = __builtin_amdgcn_mov_dpp(scg[b + 0], DPP_SC, 0xf, 0xf, true);
        const uint32_t sb1 = __builtin_amdgcn_mov_dpp(scg[b + 1], DPP_SC, 0xf, 0xf, true);
        const uint32_t pg  = __builtin_amdgcn_perm(sb1, sb0, sc_perm_sel) ^ 0x00008080u;
        const half2 scg_p  = __hmul2(dg, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, pg, 0x05010500u)), bias_q8));
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int idx = b + k;
            const int qhu_d = (DPP_QH != 0) ? __builtin_amdgcn_update_dpp(qhu[idx], qhu[idx], DPP_QH, 0xf, 0xf, false) : qhu[idx];
            const uint32_t qu = (SUB_C == 0)
                ? gu_bfi(0x30303030u, (uint32_t) qhu_d << sh0, (uint32_t) qlu[idx] & 0x0F0F0F0Fu)
                : gu_bfi(0x0F0F0F0Fu, (uint32_t) qlu[idx] >> 4, ((uint32_t) qhu_d >> sh) & 0x30303030u);
            const half2 su   = (k == 0) ? __low2half2(scu_p) : __high2half2(scu_p);
            const half2 bsu  = __hmul2(bias_q6, su);
            const half2 hu01 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, qu, 0x05010500u)), su, bsu);
            const half2 hu23 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, qu, 0x05030502u)), su, bsu);

            const int qhg_d = (DPP_QH != 0) ? __builtin_amdgcn_update_dpp(qhg[idx], qhg[idx], DPP_QH, 0xf, 0xf, false) : qhg[idx];
            const uint32_t qg = (SUB_C == 0)
                ? gu_bfi(0x30303030u, (uint32_t) qhg_d << sh0, (uint32_t) qlg[idx] & 0x0F0F0F0Fu)
                : gu_bfi(0x0F0F0F0Fu, (uint32_t) qlg[idx] >> 4, ((uint32_t) qhg_d >> sh) & 0x30303030u);
            const half2 sg   = (k == 0) ? __low2half2(scg_p) : __high2half2(scg_p);
            const half2 bsg  = __hmul2(bias_q6, sg);
            const half2 hg01 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, qg, 0x05010500u)), sg, bsg);
            const half2 hg23 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, qg, 0x05030502u)), sg, bsg);

            tile_xug[dst_base + (uint32_t) (idx * 16)] = make_uint4(
                gu_half2_to_u32(hu01), gu_half2_to_u32(hu23),
                gu_half2_to_u32(hg01), gu_half2_to_u32(hg23));
        }
    }
}

template <int NC>
static __device__ __forceinline__ void gu_fma_run_j32(
        const uint4 * __restrict__ tile_xug, const uint4 * __restrict__ tile_y_u4,
        const uint32_t tid_base, half2 * __restrict__ acc_u, half2 * __restrict__ acc_g) {
    constexpr int nwarps   = 4;
    constexpr int X_STRIDE = 65;
    constexpr int K4_Y     = 8;
    const uint32_t tid_v  = gu_pin_v(tid_base);
    const uint32_t i_lane = tid_v & 63u;
    const uint32_t warp_y = tid_v >> 6;
#pragma unroll 1
    for (int k4 = 0; k4 < K4_Y; ++k4) {
        const uint4 x01 = tile_xug[(2 * k4 + 0) * X_STRIDE + i_lane];
        uint4 yv0       = tile_y_u4[(0 * nwarps + warp_y) * K4_Y + k4];
        const uint4 x23 = tile_xug[(2 * k4 + 1) * X_STRIDE + i_lane];
        uint4 yv1;
        if constexpr (NC >= 2) {
            yv1 = tile_y_u4[(1 * nwarps + warp_y) * K4_Y + k4];
        }
        const half2 u0 = gu_u32_to_half2(x01.x), u1 = gu_u32_to_half2(x01.y);
        const half2 g0 = gu_u32_to_half2(x01.z), g1 = gu_u32_to_half2(x01.w);
        const half2 u2 = gu_u32_to_half2(x23.x), u3 = gu_u32_to_half2(x23.y);
        const half2 g2 = gu_u32_to_half2(x23.z), g3 = gu_u32_to_half2(x23.w);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint4 yv = ((c & 1) == 0) ? yv0 : yv1;
            if (c + 2 < NC) {
                if ((c & 1) == 0) yv0 = tile_y_u4[((c + 2) * nwarps + warp_y) * K4_Y + k4];
                else              yv1 = tile_y_u4[((c + 2) * nwarps + warp_y) * K4_Y + k4];
            }
            acc_u[c] = __hfma2(u0, gu_u32_to_half2(yv.x), acc_u[c]);
            acc_g[c] = __hfma2(g0, gu_u32_to_half2(yv.x), acc_g[c]);
            acc_u[c] = __hfma2(u1, gu_u32_to_half2(yv.y), acc_u[c]);
            acc_g[c] = __hfma2(g1, gu_u32_to_half2(yv.y), acc_g[c]);
            acc_u[c] = __hfma2(u2, gu_u32_to_half2(yv.z), acc_u[c]);
            acc_g[c] = __hfma2(g2, gu_u32_to_half2(yv.z), acc_g[c]);
            acc_u[c] = __hfma2(u3, gu_u32_to_half2(yv.w), acc_u[c]);
            acc_g[c] = __hfma2(g3, gu_u32_to_half2(yv.w), acc_g[c]);
        }
    }
}

static __device__ __forceinline__ void gu_fma_dispatch_j32(
        const uint4 * __restrict__ tile_xug, const uint4 * __restrict__ tile_y_u4,
        const uint32_t tid_base, const int nc_act,
        half2 * __restrict__ acc_u, half2 * __restrict__ acc_g) {
    __syncthreads();
    if      (nc_act >= 8) gu_fma_run_j32<8>(tile_xug, tile_y_u4, tid_base, acc_u, acc_g);
    else if (nc_act == 7) gu_fma_run_j32<7>(tile_xug, tile_y_u4, tid_base, acc_u, acc_g);
    else if (nc_act == 6) gu_fma_run_j32<6>(tile_xug, tile_y_u4, tid_base, acc_u, acc_g);
    else if (nc_act == 5) gu_fma_run_j32<5>(tile_xug, tile_y_u4, tid_base, acc_u, acc_g);
    else if (nc_act == 4) gu_fma_run_j32<4>(tile_xug, tile_y_u4, tid_base, acc_u, acc_g);
    else if (nc_act == 3) gu_fma_run_j32<3>(tile_xug, tile_y_u4, tid_base, acc_u, acc_g);
    else if (nc_act == 2) gu_fma_run_j32<2>(tile_xug, tile_y_u4, tid_base, acc_u, acc_g);
    else                  gu_fma_run_j32<1>(tile_xug, tile_y_u4, tid_base, acc_u, acc_g);
    __syncthreads();
}

static __device__ __forceinline__ void gu_unpack_y_j32(
        half2 * __restrict__ tile_y, const uint32_t tid_base,
        const int j_sup_u, const bool j_gt16,
        const uint32_t yd0, const uint32_t yq0, const uint32_t yd1, const uint32_t yq1) {
    constexpr int K2_Y = 32;
    const uint32_t tid_v = gu_pin_v(tid_base);
    const uint32_t t     = tid_v & 15u;
    const uint32_t row0  = tid_v >> 4;
    const half2 bias_q8  = __float2half2_rn(-1152.0f);
    if (row0 < (uint32_t) j_sup_u) {
        const half2 d8   = __float2half2_rn(__int_as_float((int) yd0));
        const half2 by   = __hmul2(bias_q8, d8);
        const uint32_t u = yq0 ^ 0x80808080u;
        const half2 hy01 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u, 0x05010500u)), d8, by);
        const half2 hy23 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u, 0x05030502u)), d8, by);
        reinterpret_cast<uint2 *>(tile_y + row0 * K2_Y)[t] = make_uint2(gu_half2_to_u32(hy01), gu_half2_to_u32(hy23));
    }
    if (j_gt16 && (row0 + 16u) < (uint32_t) j_sup_u) {
        const half2 d8   = __float2half2_rn(__int_as_float((int) yd1));
        const half2 by   = __hmul2(bias_q8, d8);
        const uint32_t u = yq1 ^ 0x80808080u;
        const half2 hy01 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u, 0x05010500u)), d8, by);
        const half2 hy23 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u, 0x05030502u)), d8, by);
        reinterpret_cast<uint2 *>(tile_y + (row0 + 16u) * K2_Y)[t] = make_uint2(gu_half2_to_u32(hy01), gu_half2_to_u32(hy23));
    }
}
#endif // defined(__gfx900__)

__launch_bounds__(256, 3)
static __global__ void mul_mat_q6_K_gate_up_swiglu_q8_1_vega(
        const char * __restrict__ x_up,
        const char * __restrict__ x_gate,
        const int * __restrict__ y_in,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        block_q8_1_mmq * __restrict__ y_out,
        const int stride_row_x,
        const int ncols_y,
        const int n_kb,
        const int soa_n_blks_exp) {
#if defined(__gfx900__)
    constexpr int nwarps   = 4;
    constexpr int sz       = sizeof(block_q8_1_mmq) / sizeof(int); // 36 ints
    constexpr int X_STRIDE = 65;
    constexpr int K2_Y     = 32;
    constexpr int K4_Y     = 8;

    const int it = blockIdx.x;
    const int jt = blockIdx.y;

    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    const int exp_x    = __builtin_amdgcn_readfirstlane(tsj.expert);
    const int col_low  = __builtin_amdgcn_readfirstlane(tsj.col_low);
    const int col_high = __builtin_amdgcn_readfirstlane(tsj.col_high);
    if (col_low == col_high) {
        return;
    }

    const int j_sup_u      = col_high - col_low;
    const uint32_t j_max_u = (uint32_t) (j_sup_u - 1);
    const bool j16_gt8     = (j_sup_u > 8);

    // 18,688 B LDS -> 3 WGs/CU (56,064 B <= 65,536 B)
    // Interleaved uint4: {xu_h01, xu_h23, xg_h01, xg_h23} -> 0-conflict ds_write_b128 & ds_read_b128!
    __shared__ uint4 tile_xug[16 * X_STRIDE];
    __shared__ half2 tile_y[16 * K2_Y];

    // Keep ONLY a single tid VGPR live across the loop to avoid hoisting & spilling offsets!
    const uint32_t tid_base = (uint32_t) (threadIdx.y * 64 + threadIdx.x);

    const uint32_t stride_row_x_u = (uint32_t) __builtin_amdgcn_readfirstlane(stride_row_x);
    const int      ncols_y_u      = __builtin_amdgcn_readfirstlane(ncols_y);
    const int      n_kb_u         = __builtin_amdgcn_readfirstlane(n_kb);
    const uint32_t soa_u          = (uint32_t) __builtin_amdgcn_readfirstlane(soa_n_blks_exp);
    const uint32_t offset_x_u     = (uint32_t) (it * 64) * stride_row_x_u;

    const size_t exp_byte_off = (size_t) exp_x * (size_t) soa_u * sizeof(block_q6_K);
    const uint64_t xu_s = gu_saddr_base(x_up + exp_byte_off);
    const uint64_t xg_s = gu_saddr_base(x_gate + exp_byte_off);
    const uint64_t y_s  = gu_saddr_base(y_in + (size_t) col_low * (size_t) sz);

    const uint64_t st_ql    = (uint64_t) stride_row_x_u << 11;
    const uint64_t st_qh    = (uint64_t) stride_row_x_u << 10;
    const uint64_t st_sc    = (uint64_t) stride_row_x_u << 8;
    const uint64_t y_h_step = (uint64_t) ncols_y_u * (uint64_t) (sz * 4);

    const uint4 * tile_y_u4 = reinterpret_cast<const uint4 *>(tile_y);

    float sum_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sum_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto unpack_x_dual = [&](const int sub_c, const uint32_t dug_q,
                             const uint32_t scu0, const uint32_t scu1, const uint32_t scu2, const uint32_t scu3,
                             const uint32_t scg0, const uint32_t scg1, const uint32_t scg2, const uint32_t scg3,
                             const int qlu0, const int qlu1, const int qlu2, const int qlu3,
                             const int qlg0, const int qlg1, const int qlg2, const int qlg3,
                             const int qhu0, const int qhu1, const int qhu2, const int qhu3,
                             const int qhg0, const int qhg1, const int qhg2, const int qhg3) __attribute__((always_inline)) {
        const uint32_t tid_v = gu_pin_v(tid_base);
        const uint32_t t     = tid_v & 15u;
        const uint32_t row0  = tid_v >> 4;
        const uint32_t sh    = (t & 8u) >> 2;
        const uint32_t sc_b  = t >> 2;
        const uint32_t sc_perm_sel = sc_b | ((sc_b + 4u) << 8);
        const half2 bias_q6 = __float2half2_rn(-1056.0f);
        const half2 bias_q8 = __float2half2_rn(-1152.0f);

        const uint32_t du_q16 = dug_q & 0xFFFFu;
        const uint32_t dg_q16 = dug_q >> 16;
        const half2 du01 = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(du_q16, 0x00, 0xf, 0xf, true) | (__builtin_amdgcn_mov_dpp(du_q16, 0x55, 0xf, 0xf, true) << 16));
        const half2 du23 = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(du_q16, 0xAA, 0xf, 0xf, true) | (__builtin_amdgcn_mov_dpp(du_q16, 0xFF, 0xf, 0xf, true) << 16));
        const half2 dg01 = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(dg_q16, 0x00, 0xf, 0xf, true) | (__builtin_amdgcn_mov_dpp(dg_q16, 0x55, 0xf, 0xf, true) << 16));
        const half2 dg23 = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(dg_q16, 0xAA, 0xf, 0xf, true) | (__builtin_amdgcn_mov_dpp(dg_q16, 0xFF, 0xf, 0xf, true) << 16));

        const uint32_t pu01 = __builtin_amdgcn_perm(scu1, scu0, sc_perm_sel) ^ 0x00008080u;
        const uint32_t pu23 = __builtin_amdgcn_perm(scu3, scu2, sc_perm_sel) ^ 0x00008080u;
        const half2 scu_p0 = __hmul2(du01, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, pu01, 0x05010500u)), bias_q8));
        const half2 scu_p1 = __hmul2(du23, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, pu23, 0x05010500u)), bias_q8));

        const uint32_t pg01 = __builtin_amdgcn_perm(scg1, scg0, sc_perm_sel) ^ 0x00008080u;
        const uint32_t pg23 = __builtin_amdgcn_perm(scg3, scg2, sc_perm_sel) ^ 0x00008080u;
        const half2 scg_p0 = __hmul2(dg01, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, pg01, 0x05010500u)), bias_q8));
        const half2 scg_p1 = __hmul2(dg23, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, pg23, 0x05010500u)), bias_q8));

        const int qlus[4] = { qlu0, qlu1, qlu2, qlu3 };
        const int qhus[4] = { qhu0, qhu1, qhu2, qhu3 };
        const int qlgs[4] = { qlg0, qlg1, qlg2, qlg3 };
        const int qhgs[4] = { qhg0, qhg1, qhg2, qhg3 };
        const uint32_t dst_base = t * X_STRIDE + row0;
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int qlu = qlus[iter];
            const int qhu = qhus[iter];
            const uint32_t qu = (sub_c == 0)
                ? (((uint32_t)(qlu & 0x0F0F0F0F)) | (((uint32_t)((qhu >> sh) << 4)) & 0x30303030u))
                : (((uint32_t)((qlu >> 4) & 0x0F0F0F0F)) | (((uint32_t)(qhu >> sh)) & 0x30303030u));
            const half2 scu_p = (iter < 2) ? scu_p0 : scu_p1;
            const half2 su    = ((iter & 1) == 0) ? __low2half2(scu_p) : __high2half2(scu_p);
            const half2 bsu   = __hmul2(bias_q6, su);
            const half2 hu01  = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, qu, 0x05010500u)), su, bsu);
            const half2 hu23  = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, qu, 0x05030502u)), su, bsu);

            const int qlg = qlgs[iter];
            const int qhg = qhgs[iter];
            const uint32_t qg = (sub_c == 0)
                ? (((uint32_t)(qlg & 0x0F0F0F0F)) | (((uint32_t)((qhg >> sh) << 4)) & 0x30303030u))
                : (((uint32_t)((qlg >> 4) & 0x0F0F0F0F)) | (((uint32_t)(qhg >> sh)) & 0x30303030u));
            const half2 scg_p = (iter < 2) ? scg_p0 : scg_p1;
            const half2 sg    = ((iter & 1) == 0) ? __low2half2(scg_p) : __high2half2(scg_p);
            const half2 bsg   = __hmul2(bias_q6, sg);
            const half2 hg01  = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, qg, 0x05010500u)), sg, bsg);
            const half2 hg23  = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, qg, 0x05030502u)), sg, bsg);

            tile_xug[dst_base + (uint32_t) (iter * 16)] = make_uint4(
                gu_half2_to_u32(hu01), gu_half2_to_u32(hu23),
                gu_half2_to_u32(hg01), gu_half2_to_u32(hg23));
        }
    };

    auto unpack_y = [&](const uint32_t yd, const uint32_t yq) __attribute__((always_inline)) {
        const uint32_t tid_v = gu_pin_v(tid_base);
        if (j16_gt8 || tid_v < 128u) {
            const uint32_t t    = tid_v & 15u;
            const uint32_t row0 = tid_v >> 4;
            const half2 bias_q8 = __float2half2_rn(-1152.0f);
            const half2 d8 = __float2half2_rn(__int_as_float((int) yd));
            const half2 by = __hmul2(bias_q8, d8);
            const uint32_t u = yq ^ 0x80808080u;
            const half2 hy01 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u, 0x05010500u)), d8, by);
            const half2 hy23 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u, 0x05030502u)), d8, by);
            reinterpret_cast<uint2 *>(tile_y + row0 * K2_Y)[t] = make_uint2(gu_half2_to_u32(hy01), gu_half2_to_u32(hy23));
        }
    };

    // Dual-X shared-Y FMA with ds_read_b128 on interleaved tile_xug (2 X reads + 4 Y reads -> 32 half2 FMAs!)
    auto fma_dual = [&](half2 * acc_u, half2 * acc_g) __attribute__((always_inline)) {
        __syncthreads();
        const uint32_t tid_v  = gu_pin_v(tid_base);
        const uint32_t i_lane = tid_v & 63u;
        const uint32_t warp_y = tid_v >> 6;
        if (j16_gt8) {
#pragma unroll 2
            for (int k4 = 0; k4 < K4_Y; ++k4) {
                const uint4 xug01 = tile_xug[(2 * k4 + 0) * X_STRIDE + i_lane];
                const uint4 xug23 = tile_xug[(2 * k4 + 1) * X_STRIDE + i_lane];
                uint4 yv0 = tile_y_u4[(0 * nwarps + warp_y) * K4_Y + k4];
                uint4 yv1 = tile_y_u4[(1 * nwarps + warp_y) * K4_Y + k4];
                const half2 u0 = gu_u32_to_half2(xug01.x), u1 = gu_u32_to_half2(xug01.y);
                const half2 g0 = gu_u32_to_half2(xug01.z), g1 = gu_u32_to_half2(xug01.w);
                const half2 u2 = gu_u32_to_half2(xug23.x), u3 = gu_u32_to_half2(xug23.y);
                const half2 g2 = gu_u32_to_half2(xug23.z), g3 = gu_u32_to_half2(xug23.w);

                acc_u[0] = __hfma2(u0, gu_u32_to_half2(yv0.x), acc_u[0]);
                acc_g[0] = __hfma2(g0, gu_u32_to_half2(yv0.x), acc_g[0]);
                acc_u[0] = __hfma2(u1, gu_u32_to_half2(yv0.y), acc_u[0]);
                acc_g[0] = __hfma2(g1, gu_u32_to_half2(yv0.y), acc_g[0]);
                acc_u[0] = __hfma2(u2, gu_u32_to_half2(yv0.z), acc_u[0]);
                acc_g[0] = __hfma2(g2, gu_u32_to_half2(yv0.z), acc_g[0]);
                acc_u[0] = __hfma2(u3, gu_u32_to_half2(yv0.w), acc_u[0]);
                acc_g[0] = __hfma2(g3, gu_u32_to_half2(yv0.w), acc_g[0]);

                yv0 = tile_y_u4[(2 * nwarps + warp_y) * K4_Y + k4];
                acc_u[1] = __hfma2(u0, gu_u32_to_half2(yv1.x), acc_u[1]);
                acc_g[1] = __hfma2(g0, gu_u32_to_half2(yv1.x), acc_g[1]);
                acc_u[1] = __hfma2(u1, gu_u32_to_half2(yv1.y), acc_u[1]);
                acc_g[1] = __hfma2(g1, gu_u32_to_half2(yv1.y), acc_g[1]);
                acc_u[1] = __hfma2(u2, gu_u32_to_half2(yv1.z), acc_u[1]);
                acc_g[1] = __hfma2(g2, gu_u32_to_half2(yv1.z), acc_g[1]);
                acc_u[1] = __hfma2(u3, gu_u32_to_half2(yv1.w), acc_u[1]);
                acc_g[1] = __hfma2(g3, gu_u32_to_half2(yv1.w), acc_g[1]);

                yv1 = tile_y_u4[(3 * nwarps + warp_y) * K4_Y + k4];
                acc_u[2] = __hfma2(u0, gu_u32_to_half2(yv0.x), acc_u[2]);
                acc_g[2] = __hfma2(g0, gu_u32_to_half2(yv0.x), acc_g[2]);
                acc_u[2] = __hfma2(u1, gu_u32_to_half2(yv0.y), acc_u[2]);
                acc_g[2] = __hfma2(g1, gu_u32_to_half2(yv0.y), acc_g[2]);
                acc_u[2] = __hfma2(u2, gu_u32_to_half2(yv0.z), acc_u[2]);
                acc_g[2] = __hfma2(g2, gu_u32_to_half2(yv0.z), acc_g[2]);
                acc_u[2] = __hfma2(u3, gu_u32_to_half2(yv0.w), acc_u[2]);
                acc_g[2] = __hfma2(g3, gu_u32_to_half2(yv0.w), acc_g[2]);

                acc_u[3] = __hfma2(u0, gu_u32_to_half2(yv1.x), acc_u[3]);
                acc_g[3] = __hfma2(g0, gu_u32_to_half2(yv1.x), acc_g[3]);
                acc_u[3] = __hfma2(u1, gu_u32_to_half2(yv1.y), acc_u[3]);
                acc_g[3] = __hfma2(g1, gu_u32_to_half2(yv1.y), acc_g[3]);
                acc_u[3] = __hfma2(u2, gu_u32_to_half2(yv1.z), acc_u[3]);
                acc_g[3] = __hfma2(g2, gu_u32_to_half2(yv1.z), acc_g[3]);
                acc_u[3] = __hfma2(u3, gu_u32_to_half2(yv1.w), acc_u[3]);
                acc_g[3] = __hfma2(g3, gu_u32_to_half2(yv1.w), acc_g[3]);
            }
        } else {
#pragma unroll 2
            for (int k4 = 0; k4 < K4_Y; ++k4) {
                const uint4 xug01 = tile_xug[(2 * k4 + 0) * X_STRIDE + i_lane];
                const uint4 xug23 = tile_xug[(2 * k4 + 1) * X_STRIDE + i_lane];
                const uint4 yv0 = tile_y_u4[(0 * nwarps + warp_y) * K4_Y + k4];
                const uint4 yv1 = tile_y_u4[(1 * nwarps + warp_y) * K4_Y + k4];
                const half2 u0 = gu_u32_to_half2(xug01.x), u1 = gu_u32_to_half2(xug01.y);
                const half2 g0 = gu_u32_to_half2(xug01.z), g1 = gu_u32_to_half2(xug01.w);
                const half2 u2 = gu_u32_to_half2(xug23.x), u3 = gu_u32_to_half2(xug23.y);
                const half2 g2 = gu_u32_to_half2(xug23.z), g3 = gu_u32_to_half2(xug23.w);

                acc_u[0] = __hfma2(u0, gu_u32_to_half2(yv0.x), acc_u[0]);
                acc_g[0] = __hfma2(g0, gu_u32_to_half2(yv0.x), acc_g[0]);
                acc_u[1] = __hfma2(u0, gu_u32_to_half2(yv1.x), acc_u[1]);
                acc_g[1] = __hfma2(g0, gu_u32_to_half2(yv1.x), acc_g[1]);
                acc_u[0] = __hfma2(u1, gu_u32_to_half2(yv0.y), acc_u[0]);
                acc_g[0] = __hfma2(g1, gu_u32_to_half2(yv0.y), acc_g[0]);
                acc_u[1] = __hfma2(u1, gu_u32_to_half2(yv1.y), acc_u[1]);
                acc_g[1] = __hfma2(g1, gu_u32_to_half2(yv1.y), acc_g[1]);
                acc_u[0] = __hfma2(u2, gu_u32_to_half2(yv0.z), acc_u[0]);
                acc_g[0] = __hfma2(g2, gu_u32_to_half2(yv0.z), acc_g[0]);
                acc_u[1] = __hfma2(u2, gu_u32_to_half2(yv1.z), acc_u[1]);
                acc_g[1] = __hfma2(g2, gu_u32_to_half2(yv1.z), acc_g[1]);
                acc_u[0] = __hfma2(u3, gu_u32_to_half2(yv0.w), acc_u[0]);
                acc_g[0] = __hfma2(g3, gu_u32_to_half2(yv0.w), acc_g[0]);
                acc_u[1] = __hfma2(u3, gu_u32_to_half2(yv1.w), acc_u[1]);
                acc_g[1] = __hfma2(g3, gu_u32_to_half2(yv1.w), acc_g[1]);
            }
        }
        __syncthreads();
    };

#pragma unroll 1
    for (int kb0 = 0; kb0 < n_kb_u; ++kb0) {
        const uint32_t ku   = (uint32_t) kb0;
        const uint64_t s_y0 = y_s + (uint64_t) (kb0 * 2) * y_h_step;
        const uint64_t s_y1 = s_y0 + y_h_step;

        const uint64_t su_ql = xu_s + (((uint64_t) offset_x_u + ku) << 7);
        const uint64_t su_qh = xu_s + ((uint64_t) soa_u << 7) + (((uint64_t) offset_x_u + ku) << 6);
        const uint64_t su_sc = xu_s + (uint64_t) soa_u * 192ull + (((uint64_t) offset_x_u + ku) << 4);
        const uint64_t su_d  = xu_s + (uint64_t) soa_u * 208ull + (((uint64_t) offset_x_u + ku) << 1);

        const uint64_t sg_ql = xg_s + (((uint64_t) offset_x_u + ku) << 7);
        const uint64_t sg_qh = xg_s + ((uint64_t) soa_u << 7) + (((uint64_t) offset_x_u + ku) << 6);
        const uint64_t sg_sc = xg_s + (uint64_t) soa_u * 192ull + (((uint64_t) offset_x_u + ku) << 4);
        const uint64_t sg_d  = xg_s + (uint64_t) soa_u * 208ull + (((uint64_t) offset_x_u + ku) << 1);

        uint32_t dug_q, yd, yq;
        uint32_t scu[4], scg[4];
        int qhu[4], qhg[4], qlu[4], qlg[4];
        {
            const uint32_t tid_v      = gu_pin_v(tid_base);
            const uint32_t t          = tid_v & 15u;
            const uint32_t row0       = tid_v >> 4;
            const uint32_t row_y      = (row0 < j_max_u) ? row0 : j_max_u;
            const uint32_t row_blk_v  = row0 * stride_row_x_u;
            const uint32_t v_d_q_off  = ((row0 + ((t & 3u) << 4)) * stride_row_x_u) << 1;
            const uint32_t v_ql_off   = (row_blk_v << 7) + (t << 2);
            const uint32_t v_qh_off   = (row_blk_v << 6) + (t << 2);
            const uint32_t v_sc_q_off = (row_blk_v << 4) + ((t & 3u) << 2);
            const uint32_t v_y_d8     = (row_y * (uint32_t) sz + (t >> 3)) * 4u;
            const uint32_t v_y_q      = (row_y * (uint32_t) sz + 4u + t) * 4u;

            const uint32_t du_q = gu_saddr_u16(su_d, v_d_q_off);
            const uint32_t dg_q = gu_saddr_u16(sg_d, v_d_q_off);
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                scu[iter] = gu_saddr_u32(su_sc + (uint64_t) iter * st_sc, v_sc_q_off);
                qhu[iter] = (int) gu_saddr_u32(su_qh + (uint64_t) iter * st_qh, v_qh_off);
                qlu[iter] = (int) gu_saddr_u32(su_ql + (uint64_t) iter * st_ql, v_ql_off);
                scg[iter] = gu_saddr_u32(sg_sc + (uint64_t) iter * st_sc, v_sc_q_off);
                qhg[iter] = (int) gu_saddr_u32(sg_qh + (uint64_t) iter * st_qh, v_qh_off);
                qlg[iter] = (int) gu_saddr_u32(sg_ql + (uint64_t) iter * st_ql, v_ql_off);
            }
            yd = gu_saddr_u32(s_y0, v_y_d8);
            yq = gu_saddr_u32(s_y0, v_y_q);
            gu_vmcnt0();
            dug_q = (du_q & 0xFFFFu) | (dg_q << 16);
        }

        half2 acc_u[4], acc_g[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc_u[c] = __float2half2_rn(0.0f);
            acc_g[c] = __float2half2_rn(0.0f);
        }

        // h = 0, sub = 0
        unpack_x_dual(0, dug_q,
            __builtin_amdgcn_mov_dpp(scu[0], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[1], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[2], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[3], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[0], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[1], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[2], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[3], 0x00, 0xf, 0xf, true),
            qlu[0], qlu[1], qlu[2], qlu[3],
            qlg[0], qlg[1], qlg[2], qlg[3],
            __builtin_amdgcn_update_dpp(qhu[0], qhu[0], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[1], qhu[1], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[2], qhu[2], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[3], qhu[3], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[0], qhg[0], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[1], qhg[1], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[2], qhg[2], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[3], qhg[3], 0x118, 0xf, 0xf, false));
        unpack_y(yd, yq);
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint32_t tid_v = gu_pin_v(tid_base);
            const uint32_t t     = tid_v & 15u;
            const uint32_t row0  = tid_v >> 4;
            const uint32_t row_y = (row0 < j_max_u) ? row0 : j_max_u;
            yd = gu_saddr_u32_off<8>(s_y0, (row_y * (uint32_t) sz + (t >> 3)) * 4u);
            yq = gu_saddr_u32_off<64>(s_y0, (row_y * (uint32_t) sz + 4u + t) * 4u);
        }
        fma_dual(acc_u, acc_g);
        gu_vmcnt0();

        // h = 0, sub = 1
        unpack_x_dual(1, dug_q,
            __builtin_amdgcn_mov_dpp(scu[0], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[1], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[2], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[3], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[0], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[1], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[2], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[3], 0x55, 0xf, 0xf, true),
            qlu[0], qlu[1], qlu[2], qlu[3],
            qlg[0], qlg[1], qlg[2], qlg[3],
            __builtin_amdgcn_update_dpp(qhu[0], qhu[0], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[1], qhu[1], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[2], qhu[2], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[3], qhu[3], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[0], qhg[0], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[1], qhg[1], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[2], qhg[2], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[3], qhg[3], 0x118, 0xf, 0xf, false));
        unpack_y(yd, yq);
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint32_t tid_v    = gu_pin_v(tid_base);
            const uint32_t t        = tid_v & 15u;
            const uint32_t row0     = tid_v >> 4;
            const uint32_t row_y    = (row0 < j_max_u) ? row0 : j_max_u;
            const uint32_t v_ql_off = ((row0 * stride_row_x_u) << 7) + (t << 2);
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                qlu[iter] = (int) gu_saddr_u32(su_ql + 64ull + (uint64_t) iter * st_ql, v_ql_off);
                qlg[iter] = (int) gu_saddr_u32(sg_ql + 64ull + (uint64_t) iter * st_ql, v_ql_off);
            }
            yd = gu_saddr_u32(s_y1, (row_y * (uint32_t) sz + (t >> 3)) * 4u);
            yq = gu_saddr_u32(s_y1, (row_y * (uint32_t) sz + 4u + t) * 4u);
        }
        fma_dual(acc_u, acc_g);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            ggml_gfx900_acc_half2_f32<1>(sum_u[c], acc_u[c]);
            ggml_gfx900_acc_half2_f32<1>(sum_g[c], acc_g[c]);
            acc_u[c] = __float2half2_rn(0.0f);
            acc_g[c] = __float2half2_rn(0.0f);
        }
        gu_vmcnt0();

        // h = 1, sub = 0
        unpack_x_dual(0, dug_q,
            __builtin_amdgcn_mov_dpp(scu[0], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[1], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[2], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[3], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[0], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[1], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[2], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[3], 0xAA, 0xf, 0xf, true),
            qlu[0], qlu[1], qlu[2], qlu[3],
            qlg[0], qlg[1], qlg[2], qlg[3],
            __builtin_amdgcn_update_dpp(qhu[0], qhu[0], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[1], qhu[1], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[2], qhu[2], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[3], qhu[3], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[0], qhg[0], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[1], qhg[1], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[2], qhg[2], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[3], qhg[3], 0x108, 0xf, 0xf, false));
        unpack_y(yd, yq);
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint32_t tid_v = gu_pin_v(tid_base);
            const uint32_t t     = tid_v & 15u;
            const uint32_t row0  = tid_v >> 4;
            const uint32_t row_y = (row0 < j_max_u) ? row0 : j_max_u;
            yd = gu_saddr_u32_off<8>(s_y1, (row_y * (uint32_t) sz + (t >> 3)) * 4u);
            yq = gu_saddr_u32_off<64>(s_y1, (row_y * (uint32_t) sz + 4u + t) * 4u);
        }
        fma_dual(acc_u, acc_g);
        gu_vmcnt0();

        // h = 1, sub = 1
        unpack_x_dual(1, dug_q,
            __builtin_amdgcn_mov_dpp(scu[0], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[1], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[2], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scu[3], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[0], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[1], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[2], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(scg[3], 0xFF, 0xf, 0xf, true),
            qlu[0], qlu[1], qlu[2], qlu[3],
            qlg[0], qlg[1], qlg[2], qlg[3],
            __builtin_amdgcn_update_dpp(qhu[0], qhu[0], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[1], qhu[1], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[2], qhu[2], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhu[3], qhu[3], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[0], qhg[0], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[1], qhg[1], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[2], qhg[2], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qhg[3], qhg[3], 0x108, 0xf, 0xf, false));
        unpack_y(yd, yq);
        fma_dual(acc_u, acc_g);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            ggml_gfx900_acc_half2_f32<1>(sum_u[c], acc_u[c]);
            ggml_gfx900_acc_half2_f32<1>(sum_g[c], acc_g[c]);
        }
    }

    const int i_lane  = (int) (tid_base & 63u);
    const int warp_y  = (int) (tid_base >> 6);
    const int k_block = it >> 1;
    const int iqs     = ((it & 1) << 6) + i_lane;
    const int sub_blk = iqs >> 5;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int j = c * nwarps + warp_y;
        if (j < j_sup_u) {
            const float g = sum_g[c];
            const float u = sum_u[c];
            const float v = (g * __builtin_amdgcn_rcpf(1.0f + __expf(-g))) * u;

            float amax = fabsf(v);
            amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
            amax = fmaxf(amax, __shfl_xor(amax,  8, 64));
            amax = fmaxf(amax, __shfl_xor(amax,  4, 64));
            amax = fmaxf(amax, __shfl_xor(amax,  2, 64));
            amax = fmaxf(amax, __shfl_xor(amax,  1, 64));

            const float d_inv = (amax == 0.0f) ? 0.0f : (127.0f * __builtin_amdgcn_rcpf(amax));
            const int8_t q    = (int8_t) rintf(v * d_inv);
            const float  d    = amax * (1.0f / 127.0f);

            const int64_t ib = (int64_t) k_block * (int64_t) ncols_y_u + (int64_t) (col_low + j);
            y_out[ib].qs[iqs] = q;
            if ((i_lane & 31) == 0) {
                y_out[ib].d4[sub_blk] = d;
            }
        }
    }
#else
    GGML_UNUSED_VARS(x_up, x_gate, y_in, tile_spec, y_out, stride_row_x, ncols_y, n_kb, soa_n_blks_exp);
#endif
}

bool ggml_hip_moe_q6k_gu_swiglu_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_MOE_Q6K_GU_SWIGLU");
        return e ? atoi(e) != 0 : true;
    }();
    return enabled;
}

void ggml_hip_launch_moe_q6k_gu_swiglu_q8_1(
        const void * x_up, const void * x_gate, const int * y_in,
        const ggml_cuda_mm_id_tile_spec * tile_spec, void * y_out,
        const int nrows_x, const int stride_row_x, const int ncols_y,
        const int n_kb, const int soa_n_blks_exp, const int ntj, cudaStream_t stream) {
    const dim3 block_dims(64, 4, 1);
    const dim3 grid_dims(nrows_x / 64, ntj, 1);
    mul_mat_q6_K_gate_up_swiglu_q8_1_vega<<<grid_dims, block_dims, 0, stream>>>(
        (const char *) x_up, (const char *) x_gate, y_in, tile_spec, (block_q8_1_mmq *) y_out,
        stride_row_x, ncols_y, n_kb, soa_n_blks_exp);
}

// Exp #86 Strike #1: Interleaved Dual-64-Row (128x16) Q6_K SoA MoE Kernel (82 VGPRs, 18,688 B LDS = 3 WGs/CU, 0 B spills, 100% bit-exact).
// Processes two adjacent 64-row slabs (it*128 + 0..63 and it*128 + 64..127) per WG:
// - Halves WGs along M (32 -> 16 on down_exps M=2048), halving Y HBM2 loads, unpack_y, tile_y ds_write & ds_read, and __syncthreads()!
// - Interleaves both slabs into uint4 tile_x01[16*65] (ds_write_b128/ds_read_b128, 0 bank conflicts).
// - Kill switch: GGML_HIP_MOE_Q6K_DOWN_128=0.
__launch_bounds__(256, 3)
static __global__ void mul_mat_q6_K_soa_128x16_vega(
        const char * __restrict__ x_base,
        const int * __restrict__ y_in,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int32_t * __restrict__ ids_dst,
        float * __restrict__ dst,
        const int stride_row_x,
        const int ncols_y,
        const int stride_col_dst,
        const int n_kb,
        const int soa_n_blks_exp) {
#if defined(__gfx900__)
    constexpr int nwarps   = 4;
    constexpr int sz       = sizeof(block_q8_1_mmq) / sizeof(int); // 36 ints
    constexpr int X_STRIDE = 65;
    constexpr int K2_Y     = 32;
    constexpr int K4_Y     = 8;

    const int it = blockIdx.x;
    const int jt = blockIdx.y;

    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    const int exp_x    = __builtin_amdgcn_readfirstlane(tsj.expert);
    const int col_low  = __builtin_amdgcn_readfirstlane(tsj.col_low);
    const int col_high = __builtin_amdgcn_readfirstlane(tsj.col_high);
    if (col_low == col_high) {
        return;
    }
    const int      j_sup_u = col_high - col_low;
    const uint32_t j_max_u = (uint32_t) (j_sup_u - 1);
    const bool     j16_gt8 = (j_sup_u > 8);

    __shared__ uint4 tile_x01[16 * X_STRIDE]; // 16,640 B (interleaved slab0 + slab1)
    __shared__ half2 tile_y  [16 * K2_Y];     //  2,048 B -> 18,688 B total (3 WGs/CU!)

    const uint32_t tid_base       = (uint32_t) (threadIdx.y * 64 + threadIdx.x);
    const uint32_t stride_row_x_u = (uint32_t) __builtin_amdgcn_readfirstlane(stride_row_x);
    const int      ncols_y_u      = __builtin_amdgcn_readfirstlane(ncols_y);
    const int      n_kb_u         = __builtin_amdgcn_readfirstlane(n_kb);
    const uint32_t soa_u          = (uint32_t) __builtin_amdgcn_readfirstlane(soa_n_blks_exp);
    const uint32_t off0_u         = (uint32_t) (it * 128)      * stride_row_x_u;
    const uint32_t off1_u         = (uint32_t) (it * 128 + 64) * stride_row_x_u;
    const size_t   exp_byte_off   = (size_t) exp_x * (size_t) soa_u * sizeof(block_q6_K);

    const uint64_t x_s      = gu_saddr_base(x_base + exp_byte_off);
    const uint64_t y_s      = gu_saddr_base(y_in + (size_t) col_low * sz);
    const uint64_t st_ql    = (uint64_t) stride_row_x_u << 11; // 16 * 128
    const uint64_t st_qh    = (uint64_t) stride_row_x_u << 10; // 16 * 64
    const uint64_t st_sc    = (uint64_t) stride_row_x_u << 8;  // 16 * 16
    const uint64_t y_h_step = (uint64_t) ncols_y_u * (uint64_t) (sz * 4);
    const uint4 * tile_y_u4 = (const uint4 *) tile_y;

    float sum0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float sum1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    auto unpack_x_dual = [&](int sub_c, uint32_t d01_q,
                             uint32_t sc0_0, uint32_t sc0_1, uint32_t sc0_2, uint32_t sc0_3,
                             uint32_t sc1_0, uint32_t sc1_1, uint32_t sc1_2, uint32_t sc1_3,
                             int ql0_0, int ql0_1, int ql0_2, int ql0_3,
                             int ql1_0, int ql1_1, int ql1_2, int ql1_3,
                             int qh0_0, int qh0_1, int qh0_2, int qh0_3,
                             int qh1_0, int qh1_1, int qh1_2, int qh1_3) __attribute__((always_inline)) {
        const uint32_t tid_v = gu_pin_v(tid_base);
        const uint32_t t     = tid_v & 15u;
        const uint32_t row0  = tid_v >> 4;
        const uint32_t sh    = (t & 8u) >> 2;
        const uint32_t sc_b  = t >> 2;
        const uint32_t sc_perm_sel = sc_b | ((sc_b + 4u) << 8);
        const half2 bias_q6 = __float2half2_rn(-1056.0f);
        const half2 bias_q8 = __float2half2_rn(-1152.0f);

        const uint32_t d0_q16 = d01_q & 0xFFFFu;
        const uint32_t d1_q16 = d01_q >> 16;
        const half2 d0_01 = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(d0_q16, 0x00, 0xf, 0xf, true) |
                                            (__builtin_amdgcn_mov_dpp(d0_q16, 0x55, 0xf, 0xf, true) << 16));
        const half2 d0_23 = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(d0_q16, 0xAA, 0xf, 0xf, true) |
                                            (__builtin_amdgcn_mov_dpp(d0_q16, 0xFF, 0xf, 0xf, true) << 16));
        const half2 d1_01 = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(d1_q16, 0x00, 0xf, 0xf, true) |
                                            (__builtin_amdgcn_mov_dpp(d1_q16, 0x55, 0xf, 0xf, true) << 16));
        const half2 d1_23 = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(d1_q16, 0xAA, 0xf, 0xf, true) |
                                            (__builtin_amdgcn_mov_dpp(d1_q16, 0xFF, 0xf, 0xf, true) << 16));

        const uint32_t p0_01 = __builtin_amdgcn_perm(sc0_1, sc0_0, sc_perm_sel) ^ 0x00008080u;
        const uint32_t p0_23 = __builtin_amdgcn_perm(sc0_3, sc0_2, sc_perm_sel) ^ 0x00008080u;
        const half2 s0_01 = __hmul2(d0_01, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, p0_01, 0x05010500u)), bias_q8));
        const half2 s0_23 = __hmul2(d0_23, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, p0_23, 0x05010500u)), bias_q8));

        const uint32_t p1_01 = __builtin_amdgcn_perm(sc1_1, sc1_0, sc_perm_sel) ^ 0x00008080u;
        const uint32_t p1_23 = __builtin_amdgcn_perm(sc1_3, sc1_2, sc_perm_sel) ^ 0x00008080u;
        const half2 s1_01 = __hmul2(d1_01, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, p1_01, 0x05010500u)), bias_q8));
        const half2 s1_23 = __hmul2(d1_23, __hadd2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, p1_23, 0x05010500u)), bias_q8));

        const int ql0_a[4] = { ql0_0, ql0_1, ql0_2, ql0_3 };
        const int ql1_a[4] = { ql1_0, ql1_1, ql1_2, ql1_3 };
        const int qh0_a[4] = { qh0_0, qh0_1, qh0_2, qh0_3 };
        const int qh1_a[4] = { qh1_0, qh1_1, qh1_2, qh1_3 };
        const uint32_t lds_k = t * X_STRIDE + row0;

#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int ql0 = ql0_a[iter], qh0 = qh0_a[iter];
            const uint32_t u0 = (sub_c == 0)
                ? (((uint32_t)(ql0 & 0x0F0F0F0F)) | (((uint32_t)((qh0 >> sh) << 4)) & 0x30303030u))
                : (((uint32_t)((ql0 >> 4) & 0x0F0F0F0F)) | (((uint32_t)(qh0 >> sh)) & 0x30303030u));
            const half2 s0_p  = (iter < 2) ? s0_01 : s0_23;
            const half2 sd0   = ((iter & 1) == 0) ? __low2half2(s0_p) : __high2half2(s0_p);
            const half2 b0    = __hmul2(bias_q6, sd0);
            const half2 x0_01 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u)), sd0, b0);
            const half2 x0_23 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u)), sd0, b0);

            const int ql1 = ql1_a[iter], qh1 = qh1_a[iter];
            const uint32_t u1 = (sub_c == 0)
                ? (((uint32_t)(ql1 & 0x0F0F0F0F)) | (((uint32_t)((qh1 >> sh) << 4)) & 0x30303030u))
                : (((uint32_t)((ql1 >> 4) & 0x0F0F0F0F)) | (((uint32_t)(qh1 >> sh)) & 0x30303030u));
            const half2 s1_p  = (iter < 2) ? s1_01 : s1_23;
            const half2 sd1   = ((iter & 1) == 0) ? __low2half2(s1_p) : __high2half2(s1_p);
            const half2 b1    = __hmul2(bias_q6, sd1);
            const half2 x1_01 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u)), sd1, b1);
            const half2 x1_23 = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u)), sd1, b1);

            tile_x01[lds_k + (uint32_t) (iter * 16)] = make_uint4(
                gu_half2_to_u32(x0_01), gu_half2_to_u32(x0_23),
                gu_half2_to_u32(x1_01), gu_half2_to_u32(x1_23));
        }
    };

    auto unpack_y = [&](uint32_t yd_bits, uint32_t yq) __attribute__((always_inline)) {
        const uint32_t tid_v = gu_pin_v(tid_base);
        if (j16_gt8 || tid_v < 128u) {
            const uint32_t t       = tid_v & 15u;
            const uint32_t row0    = tid_v >> 4;
            const half2    bias_q8 = __float2half2_rn(-1152.0f);
            const half2    dh2     = __float2half2_rn(__int_as_float((int) yd_bits));
            const half2    by      = __hmul2(bias_q8, dh2);
            const uint32_t yx      = yq ^ 0x80808080u;
            const half2    y01     = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, yx, 0x05010500u)), dh2, by);
            const half2    y23     = __hfma2(gu_u32_to_half2(__builtin_amdgcn_perm(0x64006400u, yx, 0x05030502u)), dh2, by);
            tile_y[row0 * K2_Y + t * 2 + 0] = y01;
            tile_y[row0 * K2_Y + t * 2 + 1] = y23;
        }
    };

    auto do_mma_dual = [&](half2 acc0[4], half2 acc1[4]) __attribute__((always_inline)) {
        __syncthreads();
        const uint32_t tid_v  = gu_pin_v(tid_base);
        const uint32_t i_lane = tid_v & 63u;
        const uint32_t warp_y = tid_v >> 6;
        if (j16_gt8) {
#pragma unroll 2
            for (int k4 = 0; k4 < K4_Y; ++k4) {
                const uint4 x01 = tile_x01[(2 * k4 + 0) * X_STRIDE + i_lane];
                const uint4 x23 = tile_x01[(2 * k4 + 1) * X_STRIDE + i_lane];
                const half2 a0 = gu_u32_to_half2(x01.x), a1 = gu_u32_to_half2(x01.y);
                const half2 b0 = gu_u32_to_half2(x01.z), b1 = gu_u32_to_half2(x01.w);
                const half2 a2 = gu_u32_to_half2(x23.x), a3 = gu_u32_to_half2(x23.y);
                const half2 b2 = gu_u32_to_half2(x23.z), b3 = gu_u32_to_half2(x23.w);

                uint4 yv0 = tile_y_u4[(0 * nwarps + warp_y) * K4_Y + k4];
                uint4 yv1 = tile_y_u4[(1 * nwarps + warp_y) * K4_Y + k4];
                acc0[0] = __hfma2(a0, gu_u32_to_half2(yv0.x), acc0[0]); acc1[0] = __hfma2(b0, gu_u32_to_half2(yv0.x), acc1[0]);
                acc0[0] = __hfma2(a1, gu_u32_to_half2(yv0.y), acc0[0]); acc1[0] = __hfma2(b1, gu_u32_to_half2(yv0.y), acc1[0]);
                acc0[0] = __hfma2(a2, gu_u32_to_half2(yv0.z), acc0[0]); acc1[0] = __hfma2(b2, gu_u32_to_half2(yv0.z), acc1[0]);
                acc0[0] = __hfma2(a3, gu_u32_to_half2(yv0.w), acc0[0]); acc1[0] = __hfma2(b3, gu_u32_to_half2(yv0.w), acc1[0]);
                acc0[1] = __hfma2(a0, gu_u32_to_half2(yv1.x), acc0[1]); acc1[1] = __hfma2(b0, gu_u32_to_half2(yv1.x), acc1[1]);
                acc0[1] = __hfma2(a1, gu_u32_to_half2(yv1.y), acc0[1]); acc1[1] = __hfma2(b1, gu_u32_to_half2(yv1.y), acc1[1]);
                acc0[1] = __hfma2(a2, gu_u32_to_half2(yv1.z), acc0[1]); acc1[1] = __hfma2(b2, gu_u32_to_half2(yv1.z), acc1[1]);
                acc0[1] = __hfma2(a3, gu_u32_to_half2(yv1.w), acc0[1]); acc1[1] = __hfma2(b3, gu_u32_to_half2(yv1.w), acc1[1]);

                yv0 = tile_y_u4[(2 * nwarps + warp_y) * K4_Y + k4];
                yv1 = tile_y_u4[(3 * nwarps + warp_y) * K4_Y + k4];
                acc0[2] = __hfma2(a0, gu_u32_to_half2(yv0.x), acc0[2]); acc1[2] = __hfma2(b0, gu_u32_to_half2(yv0.x), acc1[2]);
                acc0[2] = __hfma2(a1, gu_u32_to_half2(yv0.y), acc0[2]); acc1[2] = __hfma2(b1, gu_u32_to_half2(yv0.y), acc1[2]);
                acc0[2] = __hfma2(a2, gu_u32_to_half2(yv0.z), acc0[2]); acc1[2] = __hfma2(b2, gu_u32_to_half2(yv0.z), acc1[2]);
                acc0[2] = __hfma2(a3, gu_u32_to_half2(yv0.w), acc0[2]); acc1[2] = __hfma2(b3, gu_u32_to_half2(yv0.w), acc1[2]);
                acc0[3] = __hfma2(a0, gu_u32_to_half2(yv1.x), acc0[3]); acc1[3] = __hfma2(b0, gu_u32_to_half2(yv1.x), acc1[3]);
                acc0[3] = __hfma2(a1, gu_u32_to_half2(yv1.y), acc0[3]); acc1[3] = __hfma2(b1, gu_u32_to_half2(yv1.y), acc1[3]);
                acc0[3] = __hfma2(a2, gu_u32_to_half2(yv1.z), acc0[3]); acc1[3] = __hfma2(b2, gu_u32_to_half2(yv1.z), acc1[3]);
                acc0[3] = __hfma2(a3, gu_u32_to_half2(yv1.w), acc0[3]); acc1[3] = __hfma2(b3, gu_u32_to_half2(yv1.w), acc1[3]);
            }
        } else {
#pragma unroll 2
            for (int k4 = 0; k4 < K4_Y; ++k4) {
                const uint4 x01 = tile_x01[(2 * k4 + 0) * X_STRIDE + i_lane];
                const uint4 x23 = tile_x01[(2 * k4 + 1) * X_STRIDE + i_lane];
                const half2 a0 = gu_u32_to_half2(x01.x), a1 = gu_u32_to_half2(x01.y);
                const half2 b0 = gu_u32_to_half2(x01.z), b1 = gu_u32_to_half2(x01.w);
                const half2 a2 = gu_u32_to_half2(x23.x), a3 = gu_u32_to_half2(x23.y);
                const half2 b2 = gu_u32_to_half2(x23.z), b3 = gu_u32_to_half2(x23.w);

                const uint4 yv0 = tile_y_u4[(0 * nwarps + warp_y) * K4_Y + k4];
                const uint4 yv1 = tile_y_u4[(1 * nwarps + warp_y) * K4_Y + k4];
                acc0[0] = __hfma2(a0, gu_u32_to_half2(yv0.x), acc0[0]); acc1[0] = __hfma2(b0, gu_u32_to_half2(yv0.x), acc1[0]);
                acc0[1] = __hfma2(a0, gu_u32_to_half2(yv1.x), acc0[1]); acc1[1] = __hfma2(b0, gu_u32_to_half2(yv1.x), acc1[1]);
                acc0[0] = __hfma2(a1, gu_u32_to_half2(yv0.y), acc0[0]); acc1[0] = __hfma2(b1, gu_u32_to_half2(yv0.y), acc1[0]);
                acc0[1] = __hfma2(a1, gu_u32_to_half2(yv1.y), acc0[1]); acc1[1] = __hfma2(b1, gu_u32_to_half2(yv1.y), acc1[1]);
                acc0[0] = __hfma2(a2, gu_u32_to_half2(yv0.z), acc0[0]); acc1[0] = __hfma2(b2, gu_u32_to_half2(yv0.z), acc1[0]);
                acc0[1] = __hfma2(a2, gu_u32_to_half2(yv1.z), acc0[1]); acc1[1] = __hfma2(b2, gu_u32_to_half2(yv1.z), acc1[1]);
                acc0[0] = __hfma2(a3, gu_u32_to_half2(yv0.w), acc0[0]); acc1[0] = __hfma2(b3, gu_u32_to_half2(yv0.w), acc1[0]);
                acc0[1] = __hfma2(a3, gu_u32_to_half2(yv1.w), acc0[1]); acc1[1] = __hfma2(b3, gu_u32_to_half2(yv1.w), acc1[1]);
            }
        }
        __syncthreads();
    };

#pragma unroll 1
    for (int kb0 = 0; kb0 < n_kb_u; ++kb0) {
        const uint32_t ku   = (uint32_t) kb0;
        const uint64_t s_y0 = y_s + (uint64_t) (kb0 * 2) * y_h_step;
        const uint64_t s_y1 = s_y0 + y_h_step;

        const uint64_t s0_ql = x_s + (((uint64_t) off0_u + ku) << 7);
        const uint64_t s0_qh = x_s + ((uint64_t) soa_u << 7) + (((uint64_t) off0_u + ku) << 6);
        const uint64_t s0_sc = x_s + (uint64_t) soa_u * 192ull + (((uint64_t) off0_u + ku) << 4);
        const uint64_t s0_d  = x_s + (uint64_t) soa_u * 208ull + (((uint64_t) off0_u + ku) << 1);

        const uint64_t s1_ql = x_s + (((uint64_t) off1_u + ku) << 7);
        const uint64_t s1_qh = x_s + ((uint64_t) soa_u << 7) + (((uint64_t) off1_u + ku) << 6);
        const uint64_t s1_sc = x_s + (uint64_t) soa_u * 192ull + (((uint64_t) off1_u + ku) << 4);
        const uint64_t s1_d  = x_s + (uint64_t) soa_u * 208ull + (((uint64_t) off1_u + ku) << 1);

        uint32_t d01_q, yd, yq, sc0[4], sc1[4];
        int qh0[4], qh1[4], ql0[4], ql1[4];
        {
            const uint32_t tid_v     = gu_pin_v(tid_base);
            const uint32_t t         = tid_v & 15u;
            const uint32_t row0      = tid_v >> 4;
            const uint32_t row_y     = (row0 < j_max_u) ? row0 : j_max_u;
            const uint32_t row_blk_v = row0 * stride_row_x_u;
            const uint32_t v_d       = ((row0 + ((t & 3u) << 4)) * stride_row_x_u) << 1;
            const uint32_t v_ql      = (row_blk_v << 7) + (t << 2);
            const uint32_t v_qh      = (row_blk_v << 6) + (t << 2);
            const uint32_t v_sc      = (row_blk_v << 4) + ((t & 3u) << 2);

            const uint32_t d0_q = gu_saddr_u16(s0_d, v_d);
            const uint32_t d1_q = gu_saddr_u16(s1_d, v_d);
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                sc0[iter] = gu_saddr_u32(s0_sc + (uint64_t) iter * st_sc, v_sc);
                qh0[iter] = (int) gu_saddr_u32(s0_qh + (uint64_t) iter * st_qh, v_qh);
                ql0[iter] = (int) gu_saddr_u32(s0_ql + (uint64_t) iter * st_ql, v_ql);
                sc1[iter] = gu_saddr_u32(s1_sc + (uint64_t) iter * st_sc, v_sc);
                qh1[iter] = (int) gu_saddr_u32(s1_qh + (uint64_t) iter * st_qh, v_qh);
                ql1[iter] = (int) gu_saddr_u32(s1_ql + (uint64_t) iter * st_ql, v_ql);
            }
            yd = gu_saddr_u32(s_y0, (row_y * sz + (t >> 3)) * 4u);
            yq = gu_saddr_u32(s_y0, (row_y * sz + 4u + t) * 4u);
            gu_vmcnt0();
            d01_q = (d0_q & 0xFFFFu) | (d1_q << 16);
        }

        half2 acc0[4] = { __float2half2_rn(0.0f), __float2half2_rn(0.0f), __float2half2_rn(0.0f), __float2half2_rn(0.0f) };
        half2 acc1[4] = { __float2half2_rn(0.0f), __float2half2_rn(0.0f), __float2half2_rn(0.0f), __float2half2_rn(0.0f) };

        // h=0, sub=0
        unpack_x_dual(0, d01_q,
            __builtin_amdgcn_mov_dpp(sc0[0], 0x00, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc0[1], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc0[2], 0x00, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc0[3], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc1[0], 0x00, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc1[1], 0x00, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc1[2], 0x00, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc1[3], 0x00, 0xf, 0xf, true),
            ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3],
            __builtin_amdgcn_update_dpp(qh0[0], qh0[0], 0x118, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh0[1], qh0[1], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh0[2], qh0[2], 0x118, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh0[3], qh0[3], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh1[0], qh1[0], 0x118, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh1[1], qh1[1], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh1[2], qh1[2], 0x118, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh1[3], qh1[3], 0x118, 0xf, 0xf, false));
        unpack_y(yd, yq);
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint32_t tid_v = gu_pin_v(tid_base);
            const uint32_t t     = tid_v & 15u;
            const uint32_t row0  = tid_v >> 4;
            const uint32_t row_y = (row0 < j_max_u) ? row0 : j_max_u;
            yd = gu_saddr_u32_off<8>(s_y0, (row_y * sz + (t >> 3)) * 4u);
            yq = gu_saddr_u32_off<64>(s_y0, (row_y * sz + 4u + t) * 4u);
        }
        do_mma_dual(acc0, acc1);
        gu_vmcnt0();

        // h=0, sub=1
        unpack_x_dual(1, d01_q,
            __builtin_amdgcn_mov_dpp(sc0[0], 0x55, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc0[1], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc0[2], 0x55, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc0[3], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc1[0], 0x55, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc1[1], 0x55, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc1[2], 0x55, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc1[3], 0x55, 0xf, 0xf, true),
            ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3],
            __builtin_amdgcn_update_dpp(qh0[0], qh0[0], 0x118, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh0[1], qh0[1], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh0[2], qh0[2], 0x118, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh0[3], qh0[3], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh1[0], qh1[0], 0x118, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh1[1], qh1[1], 0x118, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh1[2], qh1[2], 0x118, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh1[3], qh1[3], 0x118, 0xf, 0xf, false));
        unpack_y(yd, yq);
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint32_t tid_v = gu_pin_v(tid_base);
            const uint32_t t     = tid_v & 15u;
            const uint32_t row0  = tid_v >> 4;
            const uint32_t row_y = (row0 < j_max_u) ? row0 : j_max_u;
            const uint32_t v_ql  = (row0 * stride_row_x_u << 7) + (t << 2);
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                ql0[iter] = (int) gu_saddr_u32_off<64>(s0_ql + (uint64_t) iter * st_ql, v_ql);
                ql1[iter] = (int) gu_saddr_u32_off<64>(s1_ql + (uint64_t) iter * st_ql, v_ql);
            }
            yd = gu_saddr_u32(s_y1, (row_y * sz + (t >> 3)) * 4u);
            yq = gu_saddr_u32(s_y1, (row_y * sz + 4u + t) * 4u);
        }
        do_mma_dual(acc0, acc1);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            ggml_gfx900_acc_half2_f32<1>(sum0[c], acc0[c]);
            ggml_gfx900_acc_half2_f32<1>(sum1[c], acc1[c]);
            acc0[c] = __float2half2_rn(0.0f);
            acc1[c] = __float2half2_rn(0.0f);
        }
        gu_vmcnt0();

        // h=1, sub=0
        unpack_x_dual(0, d01_q,
            __builtin_amdgcn_mov_dpp(sc0[0], 0xAA, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc0[1], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc0[2], 0xAA, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc0[3], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc1[0], 0xAA, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc1[1], 0xAA, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc1[2], 0xAA, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc1[3], 0xAA, 0xf, 0xf, true),
            ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3],
            __builtin_amdgcn_update_dpp(qh0[0], qh0[0], 0x108, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh0[1], qh0[1], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh0[2], qh0[2], 0x108, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh0[3], qh0[3], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh1[0], qh1[0], 0x108, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh1[1], qh1[1], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh1[2], qh1[2], 0x108, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh1[3], qh1[3], 0x108, 0xf, 0xf, false));
        unpack_y(yd, yq);
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint32_t tid_v = gu_pin_v(tid_base);
            const uint32_t t     = tid_v & 15u;
            const uint32_t row0  = tid_v >> 4;
            const uint32_t row_y = (row0 < j_max_u) ? row0 : j_max_u;
            yd = gu_saddr_u32_off<8>(s_y1, (row_y * sz + (t >> 3)) * 4u);
            yq = gu_saddr_u32_off<64>(s_y1, (row_y * sz + 4u + t) * 4u);
        }
        do_mma_dual(acc0, acc1);
        gu_vmcnt0();

        // h=1, sub=1
        unpack_x_dual(1, d01_q,
            __builtin_amdgcn_mov_dpp(sc0[0], 0xFF, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc0[1], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc0[2], 0xFF, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc0[3], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc1[0], 0xFF, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc1[1], 0xFF, 0xf, 0xf, true),
            __builtin_amdgcn_mov_dpp(sc1[2], 0xFF, 0xf, 0xf, true), __builtin_amdgcn_mov_dpp(sc1[3], 0xFF, 0xf, 0xf, true),
            ql0[0], ql0[1], ql0[2], ql0[3], ql1[0], ql1[1], ql1[2], ql1[3],
            __builtin_amdgcn_update_dpp(qh0[0], qh0[0], 0x108, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh0[1], qh0[1], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh0[2], qh0[2], 0x108, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh0[3], qh0[3], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh1[0], qh1[0], 0x108, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh1[1], qh1[1], 0x108, 0xf, 0xf, false),
            __builtin_amdgcn_update_dpp(qh1[2], qh1[2], 0x108, 0xf, 0xf, false), __builtin_amdgcn_update_dpp(qh1[3], qh1[3], 0x108, 0xf, 0xf, false));
        unpack_y(yd, yq);
        do_mma_dual(acc0, acc1);

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            ggml_gfx900_acc_half2_f32<1>(sum0[c], acc0[c]);
            ggml_gfx900_acc_half2_f32<1>(sum1[c], acc1[c]);
        }
    }

    const uint32_t tid_e  = gu_pin_v(tid_base);
    const int      i_lane = (int) (tid_e & 63u);
    const int      warp_y = (int) (tid_e >> 6);
    const int      row0   = it * 128 + i_lane;
    const int      row1   = row0 + 64;
    const size_t   ld_dst = (size_t) __builtin_amdgcn_readfirstlane(stride_col_dst);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int j = c * nwarps + warp_y;
        if (j < j_sup_u) {
            const int dst_col = ids_dst[col_low + j];
            dst[(size_t) dst_col * ld_dst + row0] = sum0[c];
            dst[(size_t) dst_col * ld_dst + row1] = sum1[c];
        }
    }
#else
    GGML_UNUSED_VARS(x_base, y_in, tile_spec, ids_dst, dst, stride_row_x, ncols_y, stride_col_dst, n_kb, soa_n_blks_exp);
#endif
}

bool ggml_hip_moe_q6k_down_128_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_MOE_Q6K_DOWN_128");
        return e ? atoi(e) != 0 : true;
    }();
    return enabled;
}

void ggml_hip_launch_moe_q6k_soa_128x16(
        const void * x, const int * y_in,
        const ggml_cuda_mm_id_tile_spec * tile_spec, const int32_t * ids_dst,
        float * dst, const int nrows_x, const int stride_row_x, const int ncols_y,
        const int stride_col_dst, const int n_kb, const int soa_n_blks_exp,
        const int ntj, cudaStream_t stream) {
    const dim3 block_dims(64, 4, 1);
    const dim3 grid_dims(nrows_x / 128, ntj, 1);
    mul_mat_q6_K_soa_128x16_vega<<<grid_dims, block_dims, 0, stream>>>(
        (const char *) x, y_in, tile_spec, ids_dst, dst,
        stride_row_x, ncols_y, stride_col_dst, n_kb, soa_n_blks_exp);
}

// ============================================================================
// Exp #89: J=32 Interleaved Dual-X Shared-Y Q6_K SoA MoE Kernels (20,736 B LDS,
// 2 WGs/CU, <=128 VGPRs, 0 B spills, 100% bit-exact vs J=16).
// - Halves extra tiles on skewed experts >16 tokens (-25%..-30% active WGs)
// - Cuts SQ_INSTS_VALU (-15.9%), SQ_WAIT_INST_LDS (-68.5%), FETCH_SIZE (-7.5%)
// - Hoisted d scales, v_bfi_b32 unpack, in-place h=1 qh DPP, zero-extra-VGPR
//   kb0+1 prefetch, and exact nc=(j_sup_u+3)>>2 branchless inner k4 loops.
// - Kill switch: GGML_HIP_MOE_Q6K_J32=0.
// ============================================================================
template <bool IS_DOWN>
__launch_bounds__(256, 2)
static __global__ void mul_mat_q6_K_moe_j32_vega(
        const char * __restrict__ x0_base,
        const char * __restrict__ x1_base,
        const int * __restrict__ y_in,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int32_t * __restrict__ ids_dst,
        void * __restrict__ out_ptr,
        const int stride_row_x,
        const int ncols_y,
        const int stride_col_dst,
        const int n_kb,
        const int soa_n_blks_exp) {
#if defined(__gfx900__)
    constexpr int nwarps   = 4;
    constexpr int sz       = sizeof(block_q8_1_mmq) / sizeof(int); // 36 ints
    constexpr int X_STRIDE = 65;
    constexpr int K2_Y     = 32;

    const int it = blockIdx.x;
    const int jt = blockIdx.y;

    const ggml_cuda_mm_id_tile_spec tsj = tile_spec[jt];
    const int exp_x    = __builtin_amdgcn_readfirstlane(tsj.expert);
    const int col_low  = __builtin_amdgcn_readfirstlane(tsj.col_low);
    const int col_high = __builtin_amdgcn_readfirstlane(tsj.col_high);
    if (col_low == col_high) {
        return;
    }

    const int      j_sup_u = col_high - col_low;
    const uint32_t j_max_u = (uint32_t) (j_sup_u - 1);
    const int      nc_act  = (j_sup_u + 3) >> 2;
    const bool     j_gt16  = (j_sup_u > 16);

    __shared__ uint4 tile_xug[16 * X_STRIDE]; // 16,640 B
    __shared__ half2 tile_y  [32 * K2_Y];     //  4,096 B -> 20,736 B total (2 WGs/CU!)

    const uint32_t tid_base       = (uint32_t) (threadIdx.y * 64 + threadIdx.x);
    const uint32_t stride_row_x_u = (uint32_t) __builtin_amdgcn_readfirstlane(stride_row_x);
    const int      ncols_y_u      = __builtin_amdgcn_readfirstlane(ncols_y);
    const int      n_kb_u         = __builtin_amdgcn_readfirstlane(n_kb);
    const uint32_t soa_u          = (uint32_t) __builtin_amdgcn_readfirstlane(soa_n_blks_exp);
    const uint32_t off0_u         = (uint32_t) (IS_DOWN ? (it * 128)      : (it * 64)) * stride_row_x_u;
    const uint32_t off1_u         = (uint32_t) (IS_DOWN ? (it * 128 + 64) : (it * 64)) * stride_row_x_u;
    const size_t   exp_byte_off   = (size_t) exp_x * (size_t) soa_u * sizeof(block_q6_K);

    const uint64_t xu_s     = gu_saddr_base(x0_base + exp_byte_off);
    const uint64_t xg_s     = IS_DOWN ? xu_s : gu_saddr_base(x1_base + exp_byte_off);
    const uint64_t y_s      = gu_saddr_base(y_in + (size_t) col_low * (size_t) sz);
    const uint64_t st_ql    = (uint64_t) stride_row_x_u << 11;
    const uint64_t st_qh    = (uint64_t) stride_row_x_u << 10;
    const uint64_t st_sc    = (uint64_t) stride_row_x_u << 8;
    const uint64_t y_h_step = (uint64_t) ncols_y_u * (uint64_t) (sz * 4);
    const uint4 * tile_y_u4 = reinterpret_cast<const uint4 *>(tile_y);

    float sum_u[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float sum_g[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    auto issue_kb = [&](int kb_idx, uint32_t & du_q, uint32_t & dg_q,
                        uint32_t * scu, uint32_t * scg, int * qhu, int * qhg, int * qlu, int * qlg,
                        uint32_t & yd0, uint32_t & yq0, uint32_t & yd1, uint32_t & yq1) __attribute__((always_inline)) {
        const uint32_t ku    = (uint32_t) kb_idx;
        const uint64_t s_y0  = y_s + (uint64_t) (kb_idx * 2) * y_h_step;
        const uint64_t su_ql = xu_s + (((uint64_t) off0_u + ku) << 7);
        const uint64_t su_qh = xu_s + ((uint64_t) soa_u << 7) + (((uint64_t) off0_u + ku) << 6);
        const uint64_t su_sc = xu_s + (uint64_t) soa_u * 192ull + (((uint64_t) off0_u + ku) << 4);
        const uint64_t su_d  = xu_s + (uint64_t) soa_u * 208ull + (((uint64_t) off0_u + ku) << 1);
        const uint64_t sg_ql = xg_s + (((uint64_t) off1_u + ku) << 7);
        const uint64_t sg_qh = xg_s + ((uint64_t) soa_u << 7) + (((uint64_t) off1_u + ku) << 6);
        const uint64_t sg_sc = xg_s + (uint64_t) soa_u * 192ull + (((uint64_t) off1_u + ku) << 4);
        const uint64_t sg_d  = xg_s + (uint64_t) soa_u * 208ull + (((uint64_t) off1_u + ku) << 1);

        const uint32_t tid_v      = gu_pin_v(tid_base);
        const uint32_t t          = tid_v & 15u;
        const uint32_t row0       = tid_v >> 4;
        const uint32_t row_y0     = (row0 < j_max_u) ? row0 : j_max_u;
        const uint32_t row_blk_v  = row0 * stride_row_x_u;
        const uint32_t v_d_q_off  = ((row0 + ((t & 3u) << 4)) * stride_row_x_u) << 1;
        const uint32_t v_ql_off   = (row_blk_v << 7) + (t << 2);
        const uint32_t v_qh_off   = (row_blk_v << 6) + (t << 2);
        const uint32_t v_sc_q_off = (row_blk_v << 4) + ((t & 3u) << 2);

        du_q = gu_saddr_u16(su_d, v_d_q_off);
        dg_q = gu_saddr_u16(sg_d, v_d_q_off);
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            scu[iter] = gu_saddr_u32(su_sc + (uint64_t) iter * st_sc, v_sc_q_off);
            qhu[iter] = (int) gu_saddr_u32(su_qh + (uint64_t) iter * st_qh, v_qh_off);
            qlu[iter] = (int) gu_saddr_u32(su_ql + (uint64_t) iter * st_ql, v_ql_off);
            scg[iter] = gu_saddr_u32(sg_sc + (uint64_t) iter * st_sc, v_sc_q_off);
            qhg[iter] = (int) gu_saddr_u32(sg_qh + (uint64_t) iter * st_qh, v_qh_off);
            qlg[iter] = (int) gu_saddr_u32(sg_ql + (uint64_t) iter * st_ql, v_ql_off);
        }
        yd0 = gu_saddr_u32(s_y0, (row_y0 * (uint32_t) sz + (t >> 3)) * 4u);
        yq0 = gu_saddr_u32(s_y0, (row_y0 * (uint32_t) sz + 4u + t) * 4u);
        if (j_gt16) {
            const uint32_t row_y1 = ((row0 + 16u) < j_max_u) ? (row0 + 16u) : j_max_u;
            yd1 = gu_saddr_u32(s_y0, (row_y1 * (uint32_t) sz + (t >> 3)) * 4u);
            yq1 = gu_saddr_u32(s_y0, (row_y1 * (uint32_t) sz + 4u + t) * 4u);
        }
    };

    uint32_t du_q = 0, dg_q = 0, yd0 = 0, yq0 = 0, yd1 = 0, yq1 = 0;
    uint32_t scu[4], scg[4];
    int qhu[4], qhg[4], qlu[4], qlg[4];
    issue_kb(0, du_q, dg_q, scu, scg, qhu, qhg, qlu, qlg, yd0, yq0, yd1, yq1);

#pragma unroll 1
    for (int kb0 = 0; kb0 < n_kb_u; ++kb0) {
        const uint32_t ku   = (uint32_t) kb0;
        const uint64_t s_y0 = y_s + (uint64_t) (kb0 * 2) * y_h_step;
        const uint64_t s_y1 = s_y0 + y_h_step;
        const uint64_t su_ql = xu_s + (((uint64_t) off0_u + ku) << 7);
        const uint64_t sg_ql = xg_s + (((uint64_t) off1_u + ku) << 7);

        gu_vmcnt0();
        const uint32_t du16 = du_q & 0xFFFFu;
        const uint32_t dg16 = dg_q & 0xFFFFu;
        const half2 du01_h = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(du16, 0x00, 0xf, 0xf, true) | (__builtin_amdgcn_mov_dpp(du16, 0x55, 0xf, 0xf, true) << 16));
        const half2 du23_h = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(du16, 0xAA, 0xf, 0xf, true) | (__builtin_amdgcn_mov_dpp(du16, 0xFF, 0xf, 0xf, true) << 16));
        const half2 dg01_h = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(dg16, 0x00, 0xf, 0xf, true) | (__builtin_amdgcn_mov_dpp(dg16, 0x55, 0xf, 0xf, true) << 16));
        const half2 dg23_h = gu_u32_to_half2(__builtin_amdgcn_mov_dpp(dg16, 0xAA, 0xf, 0xf, true) | (__builtin_amdgcn_mov_dpp(dg16, 0xFF, 0xf, 0xf, true) << 16));

        half2 acc_u[8], acc_g[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            acc_u[c] = __float2half2_rn(0.0f);
            acc_g[c] = __float2half2_rn(0.0f);
        }

        // h = 0, sub = 0
        gu_unpack_x_dual_j32<0, 0x00, 0x118>(tile_xug, tid_base, du01_h, du23_h, dg01_h, dg23_h, scu, scg, qlu, qlg, qhu, qhg);
        gu_unpack_y_j32(tile_y, tid_base, j_sup_u, j_gt16, yd0, yq0, yd1, yq1);
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint32_t tid_v  = gu_pin_v(tid_base);
            const uint32_t t      = tid_v & 15u;
            const uint32_t row0   = tid_v >> 4;
            const uint32_t row_y0 = (row0 < j_max_u) ? row0 : j_max_u;
            yd0 = gu_saddr_u32_off<8>(s_y0, (row_y0 * (uint32_t) sz + (t >> 3)) * 4u);
            yq0 = gu_saddr_u32_off<64>(s_y0, (row_y0 * (uint32_t) sz + 4u + t) * 4u);
            if (j_gt16) {
                const uint32_t row_y1 = ((row0 + 16u) < j_max_u) ? (row0 + 16u) : j_max_u;
                yd1 = gu_saddr_u32_off<8>(s_y0, (row_y1 * (uint32_t) sz + (t >> 3)) * 4u);
                yq1 = gu_saddr_u32_off<64>(s_y0, (row_y1 * (uint32_t) sz + 4u + t) * 4u);
            }
        }
        gu_fma_dispatch_j32(tile_xug, tile_y_u4, tid_base, nc_act, acc_u, acc_g);
        gu_vmcnt0();

        // h = 0, sub = 1
        gu_unpack_x_dual_j32<1, 0x55, 0x118>(tile_xug, tid_base, du01_h, du23_h, dg01_h, dg23_h, scu, scg, qlu, qlg, qhu, qhg);
        gu_unpack_y_j32(tile_y, tid_base, j_sup_u, j_gt16, yd0, yq0, yd1, yq1);
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint32_t tid_v    = gu_pin_v(tid_base);
            const uint32_t t        = tid_v & 15u;
            const uint32_t row0     = tid_v >> 4;
            const uint32_t row_y0   = (row0 < j_max_u) ? row0 : j_max_u;
            const uint32_t v_ql_off = ((row0 * stride_row_x_u) << 7) + (t << 2);
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                qlu[iter] = (int) gu_saddr_u32(su_ql + 64ull + (uint64_t) iter * st_ql, v_ql_off);
                qlg[iter] = (int) gu_saddr_u32(sg_ql + 64ull + (uint64_t) iter * st_ql, v_ql_off);
            }
            yd0 = gu_saddr_u32(s_y1, (row_y0 * (uint32_t) sz + (t >> 3)) * 4u);
            yq0 = gu_saddr_u32(s_y1, (row_y0 * (uint32_t) sz + 4u + t) * 4u);
            if (j_gt16) {
                const uint32_t row_y1 = ((row0 + 16u) < j_max_u) ? (row0 + 16u) : j_max_u;
                yd1 = gu_saddr_u32(s_y1, (row_y1 * (uint32_t) sz + (t >> 3)) * 4u);
                yq1 = gu_saddr_u32(s_y1, (row_y1 * (uint32_t) sz + 4u + t) * 4u);
            }
        }
        gu_fma_dispatch_j32(tile_xug, tile_y_u4, tid_base, nc_act, acc_u, acc_g);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            ggml_gfx900_acc_half2_f32<1>(sum_u[c], acc_u[c]);
            ggml_gfx900_acc_half2_f32<1>(sum_g[c], acc_g[c]);
            acc_u[c] = __float2half2_rn(0.0f);
            acc_g[c] = __float2half2_rn(0.0f);
        }
        gu_vmcnt0();

#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            qhu[iter] = __builtin_amdgcn_update_dpp(qhu[iter], qhu[iter], 0x108, 0xf, 0xf, false);
            qhg[iter] = __builtin_amdgcn_update_dpp(qhg[iter], qhg[iter], 0x108, 0xf, 0xf, false);
        }

        // h = 1, sub = 0
        gu_unpack_x_dual_j32<0, 0xAA, 0>(tile_xug, tid_base, du01_h, du23_h, dg01_h, dg23_h, scu, scg, qlu, qlg, qhu, qhg);
        gu_unpack_y_j32(tile_y, tid_base, j_sup_u, j_gt16, yd0, yq0, yd1, yq1);
        __builtin_amdgcn_sched_barrier(0);
        {
            const uint32_t tid_v  = gu_pin_v(tid_base);
            const uint32_t t      = tid_v & 15u;
            const uint32_t row0   = tid_v >> 4;
            const uint32_t row_y0 = (row0 < j_max_u) ? row0 : j_max_u;
            yd0 = gu_saddr_u32_off<8>(s_y1, (row_y0 * (uint32_t) sz + (t >> 3)) * 4u);
            yq0 = gu_saddr_u32_off<64>(s_y1, (row_y0 * (uint32_t) sz + 4u + t) * 4u);
            if (j_gt16) {
                const uint32_t row_y1 = ((row0 + 16u) < j_max_u) ? (row0 + 16u) : j_max_u;
                yd1 = gu_saddr_u32_off<8>(s_y1, (row_y1 * (uint32_t) sz + (t >> 3)) * 4u);
                yq1 = gu_saddr_u32_off<64>(s_y1, (row_y1 * (uint32_t) sz + 4u + t) * 4u);
            }
        }
        gu_fma_dispatch_j32(tile_xug, tile_y_u4, tid_base, nc_act, acc_u, acc_g);
        gu_vmcnt0();

        // h = 1, sub = 1
        gu_unpack_x_dual_j32<1, 0xFF, 0>(tile_xug, tid_base, du01_h, du23_h, dg01_h, dg23_h, scu, scg, qlu, qlg, qhu, qhg);
        gu_unpack_y_j32(tile_y, tid_base, j_sup_u, j_gt16, yd0, yq0, yd1, yq1);
        __builtin_amdgcn_sched_barrier(0);
        if (kb0 + 1 < n_kb_u) {
            issue_kb(kb0 + 1, du_q, dg_q, scu, scg, qhu, qhg, qlu, qlg, yd0, yq0, yd1, yq1);
        }
        gu_fma_dispatch_j32(tile_xug, tile_y_u4, tid_base, nc_act, acc_u, acc_g);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            ggml_gfx900_acc_half2_f32<1>(sum_u[c], acc_u[c]);
            ggml_gfx900_acc_half2_f32<1>(sum_g[c], acc_g[c]);
        }
    }

    const uint32_t tid_e  = gu_pin_v(tid_base);
    const int      i_lane = (int) (tid_e & 63u);
    const int      warp_y = (int) (tid_e >> 6);
    if constexpr (!IS_DOWN) {
        block_q8_1_mmq * y_out = (block_q8_1_mmq *) out_ptr;
        const int k_block = it >> 1;
        const int iqs     = ((it & 1) << 6) + i_lane;
        const int sub_blk = iqs >> 5;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int j = c * nwarps + warp_y;
            if (j < j_sup_u) {
                const float g = sum_g[c];
                const float u = sum_u[c];
                const float v = (g * __builtin_amdgcn_rcpf(1.0f + __expf(-g))) * u;

                float amax = fabsf(v);
                amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
                amax = fmaxf(amax, __shfl_xor(amax,  8, 64));
                amax = fmaxf(amax, __shfl_xor(amax,  4, 64));
                amax = fmaxf(amax, __shfl_xor(amax,  2, 64));
                amax = fmaxf(amax, __shfl_xor(amax,  1, 64));

                const float  d_inv = (amax == 0.0f) ? 0.0f : (127.0f * __builtin_amdgcn_rcpf(amax));
                const int8_t q     = (int8_t) rintf(v * d_inv);
                const float  d     = amax * (1.0f / 127.0f);

                const int64_t ib = (int64_t) k_block * (int64_t) ncols_y_u + (int64_t) (col_low + j);
                y_out[ib].qs[iqs] = q;
                if ((i_lane & 31) == 0) {
                    y_out[ib].d4[sub_blk] = d;
                }
            }
        }
    } else {
        float * dst = (float *) out_ptr;
        const int    row0   = it * 128 + i_lane;
        const int    row1   = row0 + 64;
        const size_t ld_dst = (size_t) __builtin_amdgcn_readfirstlane(stride_col_dst);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int j = c * nwarps + warp_y;
            if (j < j_sup_u) {
                const int dst_col = ids_dst[col_low + j];
                dst[(size_t) dst_col * ld_dst + row0] = sum_u[c];
                dst[(size_t) dst_col * ld_dst + row1] = sum_g[c];
            }
        }
    }
#else
    GGML_UNUSED_VARS(x0_base, x1_base, y_in, tile_spec, ids_dst, out_ptr, stride_row_x, ncols_y, stride_col_dst, n_kb, soa_n_blks_exp);
#endif
}

bool ggml_hip_moe_q6k_j32_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("GGML_HIP_MOE_Q6K_J32");
        return e ? atoi(e) != 0 : true;
    }();
    return enabled;
}

void ggml_hip_launch_moe_q6k_gu_swiglu_q8_1_j32(
        const void * x_up, const void * x_gate, const int * y_in,
        const ggml_cuda_mm_id_tile_spec * tile_spec, void * y_out,
        const int nrows_x, const int stride_row_x, const int ncols_y,
        const int n_kb, const int soa_n_blks_exp, const int ntj, cudaStream_t stream) {
    const dim3 block_dims(64, 4, 1);
    const dim3 grid_dims(nrows_x / 64, ntj, 1);
    mul_mat_q6_K_moe_j32_vega<false><<<grid_dims, block_dims, 0, stream>>>(
        (const char *) x_up, (const char *) x_gate, y_in, tile_spec, nullptr, y_out,
        stride_row_x, ncols_y, 0, n_kb, soa_n_blks_exp);
}

void ggml_hip_launch_moe_q6k_soa_128x32(
        const void * x, const int * y_in,
        const ggml_cuda_mm_id_tile_spec * tile_spec, const int32_t * ids_dst,
        float * dst, const int nrows_x, const int stride_row_x, const int ncols_y,
        const int stride_col_dst, const int n_kb, const int soa_n_blks_exp,
        const int ntj, cudaStream_t stream) {
    const dim3 block_dims(64, 4, 1);
    const dim3 grid_dims(nrows_x / 128, ntj, 1);
    mul_mat_q6_K_moe_j32_vega<true><<<grid_dims, block_dims, 0, stream>>>(
        (const char *) x, nullptr, y_in, tile_spec, ids_dst, dst,
        stride_row_x, ncols_y, stride_col_dst, n_kb, soa_n_blks_exp);
}
#endif
