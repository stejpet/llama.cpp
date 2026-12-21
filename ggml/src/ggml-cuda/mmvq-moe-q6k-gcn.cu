// Dedicated gfx900/GCN wave64 Q6_K MoE fused gate+up kernels for n_tokens = 2..4.
// Split up/gate loops achieve 48 VGPR (20 waves/CU, 0 spills) + inline exact expert dedup.
// Lives in its own translation unit to avoid perturbing mmvq.cu code layout.

#include "common.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "vecdotq.cuh"
#include "q6k-soa-hip.cuh"

#if defined(GGML_USE_HIP)

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

// ============================================================================
// Load-Time Per-Expert 4-Plane SoA Repacking for 3D Q6_K MoE Tensors (gfx900)
// ============================================================================
namespace {

constexpr int Q6K_SOA_MAX_ENTRIES = 512;
constexpr int Q6K_SOA_HASH_SIZE   = 1024;
constexpr uintptr_t Q6K_SOA_TOMB  = 1u;

struct q6k_soa_entry {
    const void * ptr;
    size_t       nbytes;
    uint32_t     n_blks_exp;
    uint32_t     n_experts;
    int          device;
};

std::mutex                     g_q6k_soa_mutex;
q6k_soa_entry                  g_q6k_soa_entries[Q6K_SOA_MAX_ENTRIES];
int                            g_q6k_soa_nentries = 0;
std::atomic<int>               g_q6k_soa_active{0};
std::atomic<uintptr_t>         g_q6k_soa_ht[Q6K_SOA_HASH_SIZE];

static inline uint32_t q6k_soa_hash(uintptr_t addr) {
    uint64_t x = (uint64_t) (addr >> 8);
    x ^= x >> 17;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 31;
    return (uint32_t) x & (Q6K_SOA_HASH_SIZE - 1u);
}

static void q6k_soa_rebuild_ht_locked() {
    for (int i = 0; i < Q6K_SOA_HASH_SIZE; ++i) {
        g_q6k_soa_ht[i].store(0u, std::memory_order_relaxed);
    }
    for (int i = 0; i < g_q6k_soa_nentries; ++i) {
        const uintptr_t addr = (uintptr_t) g_q6k_soa_entries[i].ptr;
        uint32_t idx = q6k_soa_hash(addr);
        while (g_q6k_soa_ht[idx].load(std::memory_order_relaxed) != 0u) {
            idx = (idx + 1u) & (Q6K_SOA_HASH_SIZE - 1u);
        }
        g_q6k_soa_ht[idx].store(addr, std::memory_order_relaxed);
    }
    g_q6k_soa_active.store(g_q6k_soa_nentries, std::memory_order_release);
}

// Each block of 128 threads repacks 1 block_q6_K (210 B = 105 uint16_t) per blockIdx.x, expert blockIdx.y.
static __global__ void repack_q6k_aos_to_soa_kernel(
        const uint16_t * __restrict__ src,
        uint16_t * __restrict__ dst,
        const uint32_t n_blks_exp) {
    const uint32_t t = threadIdx.x;
    if (t >= 105u) {
        return;
    }
    const size_t b = (size_t) blockIdx.x;
    const size_t e = (size_t) blockIdx.y;
    const size_t exp_u16 = (size_t) n_blks_exp * 105u;
    const uint16_t val = src[e * exp_u16 + b * 105u + t];
    uint16_t * dst_e = dst + e * exp_u16;
    if (t < 64u) {
        dst_e[b * 64u + t] = val;
    } else if (t < 96u) {
        dst_e[(size_t) n_blks_exp * 64u + b * 32u + (t - 64u)] = val;
    } else if (t < 104u) {
        dst_e[(size_t) n_blks_exp * 96u + b * 8u + (t - 96u)] = val;
    } else {
        dst_e[(size_t) n_blks_exp * 104u + b] = val;
    }
}

static __global__ void repack_q6k_soa_to_aos_kernel(
        const uint16_t * __restrict__ src,
        uint16_t * __restrict__ dst,
        const uint32_t n_blks_exp) {
    const uint32_t t = threadIdx.x;
    if (t >= 105u) {
        return;
    }
    const size_t b = (size_t) blockIdx.x;
    const size_t e = (size_t) blockIdx.y;
    const size_t exp_u16 = (size_t) n_blks_exp * 105u;
    const uint16_t * src_e = src + e * exp_u16;
    uint16_t val;
    if (t < 64u) {
        val = src_e[b * 64u + t];
    } else if (t < 96u) {
        val = src_e[(size_t) n_blks_exp * 64u + b * 32u + (t - 64u)];
    } else if (t < 104u) {
        val = src_e[(size_t) n_blks_exp * 96u + b * 8u + (t - 96u)];
    } else {
        val = src_e[(size_t) n_blks_exp * 104u + b];
    }
    dst[e * exp_u16 + b * 105u + t] = val;
}

} // anonymous namespace

bool ggml_hip_q6k_soa_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("GGML_HIP_Q6K_SOA");
        return !(env != nullptr && env[0] == '0');
    }();
    return enabled;
}

bool ggml_hip_is_q6k_soa(const void * ptr) {
    if (ptr == nullptr || g_q6k_soa_active.load(std::memory_order_acquire) == 0) {
        return false;
    }
    const uintptr_t target = (uintptr_t) ptr;
    uint32_t idx = q6k_soa_hash(target);
    for (int probe = 0; probe < Q6K_SOA_HASH_SIZE; ++probe) {
        const uintptr_t cur = g_q6k_soa_ht[idx].load(std::memory_order_relaxed);
        if (cur == target) {
            return true;
        }
        if (cur == 0u) {
            return false;
        }
        idx = (idx + 1u) & (Q6K_SOA_HASH_SIZE - 1u);
    }
    return false;
}

void ggml_hip_maybe_repack_q6k_soa(int device, const ggml_tensor * tensor, size_t offset, size_t size, cudaStream_t stream) {
    if (!ggml_hip_q6k_soa_enabled() || tensor == nullptr || tensor->data == nullptr) {
        return;
    }
    if (tensor->type != GGML_TYPE_Q6_K || tensor->view_src != nullptr) {
        return;
    }
    const size_t nbytes = ggml_nbytes(tensor);
    if (nbytes == 0 || offset + size != nbytes) {
        return;
    }
    if (tensor->ne[2] <= 1 || tensor->ne[3] != 1 || !ggml_is_contiguous(tensor)) {
        return;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_GCN(cc)) {
        return;
    }
    if (tensor->ne[0] != 2048 && tensor->ne[0] != 512) {
        return;
    }
    const uint64_t n_blks_row = (uint64_t) (tensor->ne[0] / QK_K);
    const uint64_t n_blks_exp = n_blks_row * (uint64_t) tensor->ne[1];
    const uint64_t n_experts  = (uint64_t) tensor->ne[2];
    if (n_blks_exp == 0 || (n_blks_exp % 32u) != 0 || n_blks_exp > 65535u || n_experts > 65535u) {
        return;
    }
    const size_t exp_bytes = (size_t) n_blks_exp * sizeof(block_q6_K);
    if (exp_bytes >= (1ULL << 32) || exp_bytes * n_experts != nbytes) {
        return;
    }
    if (ggml_hip_is_q6k_soa(tensor->data)) {
        return;
    }

    const uint32_t batch_exps = std::min<uint32_t>((uint32_t) n_experts, 8u);
    void * tmp = nullptr;
    if (cudaMalloc(&tmp, (size_t) batch_exps * exp_bytes) != cudaSuccess || tmp == nullptr) {
        (void) cudaGetLastError();
        return;
    }

    char * base = (char *) tensor->data;
    for (uint32_t e0 = 0; e0 < (uint32_t) n_experts; e0 += batch_exps) {
        const uint32_t batch = std::min<uint32_t>(batch_exps, (uint32_t) n_experts - e0);
        char * slice = base + (size_t) e0 * exp_bytes;
        const dim3 gdims((uint32_t) n_blks_exp, batch, 1);
        repack_q6k_aos_to_soa_kernel<<<gdims, 128, 0, stream>>>(
            (const uint16_t *) slice, (uint16_t *) tmp, (uint32_t) n_blks_exp);
        CUDA_CHECK(cudaMemcpyAsync(slice, tmp, (size_t) batch * exp_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));

    int count_now = 0;
    {
        std::lock_guard<std::mutex> lock(g_q6k_soa_mutex);
        if (g_q6k_soa_nentries < Q6K_SOA_MAX_ENTRIES) {
            g_q6k_soa_entries[g_q6k_soa_nentries++] = {
                tensor->data, nbytes, (uint32_t) n_blks_exp, (uint32_t) n_experts, device
            };
            const uintptr_t addr = (uintptr_t) tensor->data;
            uint32_t idx = q6k_soa_hash(addr);
            while (true) {
                const uintptr_t cur = g_q6k_soa_ht[idx].load(std::memory_order_relaxed);
                if (cur == 0u || cur == Q6K_SOA_TOMB || cur == addr) {
                    g_q6k_soa_ht[idx].store(addr, std::memory_order_relaxed);
                    break;
                }
                idx = (idx + 1u) & (Q6K_SOA_HASH_SIZE - 1u);
            }
            count_now = g_q6k_soa_nentries;
            g_q6k_soa_active.store(count_now, std::memory_order_release);
        }
    }
    if (count_now == 1) {
        fprintf(stderr, "ggml_hip: Q6_K 4-plane SoA repacking active (dev=%d, first=%s, n_blks_exp=%u, n_exp=%u)\n",
                device, tensor->name, (uint32_t) n_blks_exp, (uint32_t) n_experts);
    }
}

void ggml_hip_q6k_soa_unregister_range(const void * base, size_t size) {
    if (base == nullptr || size == 0 || g_q6k_soa_active.load(std::memory_order_acquire) == 0) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    std::lock_guard<std::mutex> lock(g_q6k_soa_mutex);
    int w = 0;
    bool removed = false;
    for (int r = 0; r < g_q6k_soa_nentries; ++r) {
        const uintptr_t addr = (uintptr_t) g_q6k_soa_entries[r].ptr;
        if (addr >= lo && addr < hi) {
            removed = true;
            continue;
        }
        g_q6k_soa_entries[w++] = g_q6k_soa_entries[r];
    }
    if (removed) {
        g_q6k_soa_nentries = w;
        q6k_soa_rebuild_ht_locked();
    }
}

bool ggml_hip_q6k_soa_unpack_to_host(
        int device, const ggml_tensor * tensor, void * dst_host, size_t offset, size_t size, cudaStream_t stream, bool sync) {
    if (tensor == nullptr || !ggml_hip_is_q6k_soa(tensor->data)) {
        return false;
    }
    q6k_soa_entry ent = {};
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(g_q6k_soa_mutex);
        for (int i = 0; i < g_q6k_soa_nentries; ++i) {
            if (g_q6k_soa_entries[i].ptr == tensor->data) {
                ent = g_q6k_soa_entries[i];
                found = true;
                break;
            }
        }
    }
    if (!found || size == 0) {
        return false;
    }
    ggml_cuda_set_device(device);
    const size_t exp_bytes = (size_t) ent.n_blks_exp * sizeof(block_q6_K);
    const uint32_t e_begin = (uint32_t) (offset / exp_bytes);
    const uint32_t e_end   = (uint32_t) ((offset + size + exp_bytes - 1u) / exp_bytes);
    const uint32_t batch_exps = std::min<uint32_t>(e_end - e_begin, 8u);
    void * tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, (size_t) batch_exps * exp_bytes));

    size_t copied = 0;
    for (uint32_t e0 = e_begin; e0 < e_end; e0 += batch_exps) {
        const uint32_t batch = std::min<uint32_t>(batch_exps, e_end - e0);
        const char * src_slice = (const char *) tensor->data + (size_t) e0 * exp_bytes;
        const dim3 gdims(ent.n_blks_exp, batch, 1);
        repack_q6k_soa_to_aos_kernel<<<gdims, 128, 0, stream>>>(
            (const uint16_t *) src_slice, (uint16_t *) tmp, ent.n_blks_exp);
        const size_t chunk_start = (size_t) e0 * exp_bytes;
        const size_t chunk_end   = chunk_start + (size_t) batch * exp_bytes;
        const size_t copy_lo     = std::max(offset, chunk_start);
        const size_t copy_hi     = std::min(offset + size, chunk_end);
        const size_t copy_len    = copy_hi - copy_lo;
        CUDA_CHECK(cudaMemcpyAsync((char *) dst_host + copied, (const char *) tmp + (copy_lo - chunk_start), copy_len, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        copied += copy_len;
    }
    CUDA_CHECK(cudaFree(tmp));
    GGML_UNUSED(sync);
    return true;
}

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

#if defined(__gfx900__)
    uint32_t pa0 = 0, pa1 = 0, pb0 = 0, pb1 = 0;

#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        const int vl = get_int_b4(bq6_K->ql, iqs + j);
        const int vh = get_int_b4(bq6_K->qh, qh_base + j) >> vh_shift;
        {
            const uint32_t q6_u = (uint32_t)((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            uint32_t qe, qo, yae, yao, ybe, ybo;
            ggml_gfx900_unpack_q6u4_evenodd(q6_u, qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(ya0.qs, qs_idx + j), yae, yao);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(yb0.qs, qs_idx + j), ybe, ybo);
            if (j == 0) {
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa0) : "v"(qe), "v"(yae));
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pb0) : "v"(qe), "v"(ybe));
            } else {
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qe), "v"(yae));
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb0) : "v"(qe), "v"(ybe));
            }
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qo), "v"(yao));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb0) : "v"(qo), "v"(ybo));
        }
        {
            const uint32_t q6_u = (uint32_t)(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            uint32_t qe, qo, yae, yao, ybe, ybo;
            ggml_gfx900_unpack_q6u4_evenodd(q6_u, qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(ya1.qs, qs_idx + j), yae, yao);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(yb1.qs, qs_idx + j), ybe, ybo);
            if (j == 0) {
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa1) : "v"(qe), "v"(yae));
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pb1) : "v"(qe), "v"(ybe));
            } else {
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qe), "v"(yae));
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb1) : "v"(qe), "v"(ybe));
            }
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qo), "v"(yao));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb1) : "v"(qo), "v"(ybo));
        }
    }
    const int sa0 = ggml_gfx900_hadd_i16x2(pa0);
    const int sa1 = ggml_gfx900_hadd_i16x2(pa1);
    const int sb0 = ggml_gfx900_hadd_i16x2(pb0);
    const int sb1 = ggml_gfx900_hadd_i16x2(pb1);
#else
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
#endif

    const int sc0 = bq6_K->scales[scale_offset];
    const int sc1 = bq6_K->scales[scale_offset + 4];
    const float d = __half2float(bq6_K->d);
    acc0 += d * (__low2float(ya0.ds) * (float)(sa0 * sc0) + __low2float(ya1.ds) * (float)(sa1 * sc1));
    acc1 += d * (__low2float(yb0.ds) * (float)(sb0 * sc0) + __low2float(yb1.ds) * (float)(sb1 * sc1));
}

// SADDR (64-bit uniform SGPR base + 32-bit VGPR byte offset) Q6_K dot helpers for Vega 10.
// Eliminates 64-bit VGPR pointer arithmetic + frees 6-10 VGPRs -> unlocks 5 waves/EU on down_fused_k512_n2_dedup!
template <bool is_soa = false>
static __device__ __forceinline__ float q6k_dot_x1_saddr(
        const char * __restrict__ vx_exp,
        const char * __restrict__ vy_e0,
        const uint32_t x_blk_off,
        const uint32_t x_ql_off,
        const uint32_t x_qh_off,
        const uint32_t x_sc_off,
        const uint32_t y_qs_off,
        const uint32_t y_ds_off,
        const int vh_shift) {
    constexpr uint32_t Y_BLK2 = 2u * (uint32_t) sizeof(block_q8_1);
    constexpr size_t QH_IMM = is_soa ? 0u : offsetof(block_q6_K, qh);
    constexpr size_t SC_IMM = is_soa ? 0u : offsetof(block_q6_K, scales);
    constexpr size_t D_IMM  = is_soa ? 0u : offsetof(block_q6_K, d);

    int2 vl2 = {}, vh2 = {}, y0q = {}, y1q = {};
    int sc0 = 0, sc1 = 0;
    uint16_t d_u16 = 0, y0d_u16 = 0, y1d_u16 = 0;
    if constexpr (is_soa) {
        static_assert(VDR_Q6_K_Q8_1_MMVQ == 2, "SoA int2 load expects VDR=2");
        // Issue ALL 9 loads (ql, qh, sc0, sc1, d, y0q, y1q, y0d, y1d) in ONE parallel HBM2 burst!
        vl2     = *reinterpret_cast<const int2 *>(vx_exp + (size_t) x_ql_off);
        vh2     = *reinterpret_cast<const int2 *>(vx_exp + (size_t) x_qh_off);
        sc0     = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off);
        sc1     = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + 4);
        d_u16   = *reinterpret_cast<const uint16_t *>(vx_exp + (size_t) x_blk_off);
        y0q     = *reinterpret_cast<const int2 *>(vy_e0 + (size_t) y_qs_off);
        y1q     = *reinterpret_cast<const int2 *>(vy_e0 + (size_t) y_qs_off + Y_BLK2);
        y0d_u16 = *reinterpret_cast<const uint16_t *>(vy_e0 + (size_t) y_ds_off);
        y1d_u16 = *reinterpret_cast<const uint16_t *>(vy_e0 + (size_t) y_ds_off + Y_BLK2);
#if defined(__gfx900__)
        // Prevent LLVM MachineScheduler from sinking sc0/sc1/d loads past vmcnt(0) into a cold HBM2 miss!
        asm volatile("" : "+v"(sc0), "+v"(sc1), "+v"(d_u16), "+v"(y0d_u16), "+v"(y1d_u16), "+v"(y0q.x), "+v"(y1q.x) : "v"(vl2.x), "v"(vh2.x));
#endif
    } else {
        sc0   = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + SC_IMM);
        sc1   = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + (SC_IMM + 4));
        d_u16 = *reinterpret_cast<const uint16_t *>(vx_exp + (size_t) x_blk_off + D_IMM);
    }
#if defined(__gfx900__)
    uint32_t pa0 = 0, pa1 = 0;
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        const int vl = is_soa ? (j == 0 ? vl2.x : vl2.y) : *reinterpret_cast<const int *>(vx_exp + (size_t) x_ql_off + (j * 4));
        const int vh = (is_soa ? (j == 0 ? vh2.x : vh2.y) : *reinterpret_cast<const int *>(vx_exp + (size_t) x_qh_off + (QH_IMM + j * 4))) >> vh_shift;
        const uint32_t y0w = is_soa ? (uint32_t) (j == 0 ? y0q.x : y0q.y) : *reinterpret_cast<const uint32_t *>(vy_e0 + (size_t) y_qs_off + (j * 4));
        const uint32_t y1w = is_soa ? (uint32_t) (j == 0 ? y1q.x : y1q.y) : *reinterpret_cast<const uint32_t *>(vy_e0 + (size_t) y_qs_off + (Y_BLK2 + j * 4));
        {
            const uint32_t q6_u = (uint32_t) ((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            uint32_t qe, qo, yae, yao;
            ggml_gfx900_unpack_q6u4_evenodd(q6_u, qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd(y0w, yae, yao);
            if (j == 0) {
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa0) : "v"(qe), "v"(yae));
            } else {
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qe), "v"(yae));
            }
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qo), "v"(yao));
        }
        {
            const uint32_t q6_u = (uint32_t) (((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            uint32_t qe, qo, yae, yao;
            ggml_gfx900_unpack_q6u4_evenodd(q6_u, qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd(y1w, yae, yao);
            if (j == 0) {
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa1) : "v"(qe), "v"(yae));
            } else {
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qe), "v"(yae));
            }
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qo), "v"(yao));
        }
    }
    const int sa0 = ggml_gfx900_hadd_i16x2(pa0);
    const int sa1 = ggml_gfx900_hadd_i16x2(pa1);
#else
    int sa0 = 0, sa1 = 0;
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        const int vl = is_soa ? (j == 0 ? vl2.x : vl2.y) : *reinterpret_cast<const int *>(vx_exp + (size_t) x_ql_off + (j * 4));
        const int vh = (is_soa ? (j == 0 ? vh2.x : vh2.y) : *reinterpret_cast<const int *>(vx_exp + (size_t) x_qh_off + (QH_IMM + j * 4))) >> vh_shift;
        {
            const uint32_t q6_u = (uint32_t) ((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int) ((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa0 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e0 + (size_t) y_qs_off + (j * 4)), sa0);
        }
        {
            const uint32_t q6_u = (uint32_t) (((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int) ((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa1 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e0 + (size_t) y_qs_off + (Y_BLK2 + j * 4)), sa1);
        }
    }
#endif
    __half dh_v, y0h_v, y1h_v;
    __builtin_memcpy(&dh_v, &d_u16, 2);
    const float d = __half2float(dh_v);
    float ya0_d, ya1_d;
    if constexpr (is_soa) {
        __builtin_memcpy(&y0h_v, &y0d_u16, 2);
        __builtin_memcpy(&y1h_v, &y1d_u16, 2);
        ya0_d = __half2float(y0h_v);
        ya1_d = __half2float(y1h_v);
    } else {
        ya0_d = __half2float(*reinterpret_cast<const __half *>(vy_e0 + (size_t) y_ds_off));
        ya1_d = __half2float(*reinterpret_cast<const __half *>(vy_e0 + (size_t) y_ds_off + Y_BLK2));
    }
    return d * (ya0_d * (float) (sa0 * sc0) + ya1_d * (float) (sa1 * sc1));
}

template <bool is_soa = false>
static __device__ __forceinline__ void q6k_dot_x2_saddr(
        const char * __restrict__ vx_exp,
        const char * __restrict__ vy_e0,
        const char * __restrict__ vy_e1,
        const uint32_t x_blk_off,
        const uint32_t x_ql_off,
        const uint32_t x_qh_off,
        const uint32_t x_sc_off,
        const uint32_t y_qs_off,
        const uint32_t y_ds_off,
        const int vh_shift,
        float & acc0,
        float & acc1) {
    constexpr uint32_t Y_BLK2 = 2u * (uint32_t) sizeof(block_q8_1);
    constexpr size_t QH_IMM = is_soa ? 0u : offsetof(block_q6_K, qh);
    constexpr size_t SC_IMM = is_soa ? 0u : offsetof(block_q6_K, scales);
    constexpr size_t D_IMM  = is_soa ? 0u : offsetof(block_q6_K, d);

    int2 vl2 = {}, vh2 = {};
    int sc0 = 0, sc1 = 0;
    uint16_t d_u16 = 0;
    if constexpr (is_soa) {
        static_assert(VDR_Q6_K_Q8_1_MMVQ == 2, "SoA int2 load expects VDR=2");
        vl2   = *reinterpret_cast<const int2 *>(vx_exp + (size_t) x_ql_off);
        vh2   = *reinterpret_cast<const int2 *>(vx_exp + (size_t) x_qh_off);
        sc0   = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off);
        sc1   = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + 4);
        d_u16 = *reinterpret_cast<const uint16_t *>(vx_exp + (size_t) x_blk_off);
#if defined(__gfx900__)
        asm volatile("" : "+v"(sc0), "+v"(sc1), "+v"(d_u16) : "v"(vl2.x), "v"(vh2.x));
#endif
    }
#if defined(__gfx900__)
    uint32_t pa0 = 0, pa1 = 0, pb0 = 0, pb1 = 0;
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        const int vl = is_soa ? (j == 0 ? vl2.x : vl2.y) : *reinterpret_cast<const int *>(vx_exp + (size_t) x_ql_off + (j * 4));
        const int vh = (is_soa ? (j == 0 ? vh2.x : vh2.y) : *reinterpret_cast<const int *>(vx_exp + (size_t) x_qh_off + (QH_IMM + j * 4))) >> vh_shift;
        {
            const uint32_t q6_u = (uint32_t) ((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            uint32_t qe, qo, yae, yao, ybe, ybo;
            ggml_gfx900_unpack_q6u4_evenodd(q6_u, qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd(*reinterpret_cast<const uint32_t *>(vy_e0 + (size_t) y_qs_off + (j * 4)), yae, yao);
            ggml_gfx900_unpack_i8x4_evenodd(*reinterpret_cast<const uint32_t *>(vy_e1 + (size_t) y_qs_off + (j * 4)), ybe, ybo);
            if (j == 0) {
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa0) : "v"(qe), "v"(yae));
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pb0) : "v"(qe), "v"(ybe));
            } else {
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qe), "v"(yae));
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb0) : "v"(qe), "v"(ybe));
            }
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qo), "v"(yao));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb0) : "v"(qo), "v"(ybo));
        }
        {
            const uint32_t q6_u = (uint32_t) (((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            uint32_t qe, qo, yae, yao, ybe, ybo;
            ggml_gfx900_unpack_q6u4_evenodd(q6_u, qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd(*reinterpret_cast<const uint32_t *>(vy_e0 + (size_t) y_qs_off + (Y_BLK2 + j * 4)), yae, yao);
            ggml_gfx900_unpack_i8x4_evenodd(*reinterpret_cast<const uint32_t *>(vy_e1 + (size_t) y_qs_off + (Y_BLK2 + j * 4)), ybe, ybo);
            if (j == 0) {
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa1) : "v"(qe), "v"(yae));
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pb1) : "v"(qe), "v"(ybe));
            } else {
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qe), "v"(yae));
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb1) : "v"(qe), "v"(ybe));
            }
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qo), "v"(yao));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb1) : "v"(qo), "v"(ybo));
        }
    }
    const int sa0 = ggml_gfx900_hadd_i16x2(pa0);
    const int sa1 = ggml_gfx900_hadd_i16x2(pa1);
    const int sb0 = ggml_gfx900_hadd_i16x2(pb0);
    const int sb1 = ggml_gfx900_hadd_i16x2(pb1);
#else
    int sa0 = 0, sa1 = 0, sb0 = 0, sb1 = 0;
#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        const int vl = is_soa ? (j == 0 ? vl2.x : vl2.y) : *reinterpret_cast<const int *>(vx_exp + (size_t) x_ql_off + (j * 4));
        const int vh = (is_soa ? (j == 0 ? vh2.x : vh2.y) : *reinterpret_cast<const int *>(vx_exp + (size_t) x_qh_off + (QH_IMM + j * 4))) >> vh_shift;
        {
            const uint32_t q6_u = (uint32_t) ((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int) ((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa0 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e0 + (size_t) y_qs_off + (j * 4)), sa0);
            sb0 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e1 + (size_t) y_qs_off + (j * 4)), sb0);
        }
        {
            const uint32_t q6_u = (uint32_t) (((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int) ((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa1 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e0 + (size_t) y_qs_off + (Y_BLK2 + j * 4)), sa1);
            sb1 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e1 + (size_t) y_qs_off + (Y_BLK2 + j * 4)), sb1);
        }
    }
#endif
    if constexpr (!is_soa) {
        sc0   = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + SC_IMM);
        sc1   = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + (SC_IMM + 4));
        d_u16 = *reinterpret_cast<const uint16_t *>(vx_exp + (size_t) x_blk_off + D_IMM);
    }
    __half d_h_v;
    __builtin_memcpy(&d_h_v, &d_u16, 2);
    const float d = __half2float(d_h_v);
    const float ya0_d = __half2float(*reinterpret_cast<const __half *>(vy_e0 + (size_t) y_ds_off));
    const float ya1_d = __half2float(*reinterpret_cast<const __half *>(vy_e0 + (size_t) y_ds_off + Y_BLK2));
    const float yb0_d = __half2float(*reinterpret_cast<const __half *>(vy_e1 + (size_t) y_ds_off));
    const float yb1_d = __half2float(*reinterpret_cast<const __half *>(vy_e1 + (size_t) y_ds_off + Y_BLK2));
    acc0 += d * (ya0_d * (float) (sa0 * sc0) + ya1_d * (float) (sa1 * sc1));
    acc1 += d * (yb0_d * (float) (sb0 * sc0) + yb1_d * (float) (sb1 * sc1));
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
    const uint32_t row = (uint32_t) __builtin_amdgcn_readfirstlane((int) (blockIdx.x * nwarps_y + threadIdx.y));
    if (row >= nrows_x) {
        return;
    }
    const uint32_t token       = blockIdx.z;
    const uint32_t channel_dst = blockIdx.y;
    const int      lane        = threadIdx.x;

    const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids[(size_t) token * ids_stride + channel_dst]);
    if (expert_id < 0) {
        if (lane == 0) {
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    int match_ch1 = -1;
    if (token == 1) {
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            if (__builtin_amdgcn_readfirstlane(ids[c]) == expert_id) {
                return;
            }
        }
    } else {
        const int32_t * ids1 = ids + ids_stride;
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            if (__builtin_amdgcn_readfirstlane(ids1[c]) == expert_id) {
                match_ch1 = (int) c;
                break;
            }
        }
    }

    const int kbx_start        = lane >> 4;
    const int kqs              = 2 * (lane & 15);
    const int blocks_per_row_x = (int)(ncols_x / QK_K);
    const size_t row_base_bytes = ((size_t) expert_id * stride_channel_x + (size_t) row * stride_row_x) * sizeof(block_q6_K);
    const char * vx_up_row   = reinterpret_cast<const char *>(vx_up)   + row_base_bytes;
    const char * vx_gate_row = reinterpret_cast<const char *>(vx_gate) + row_base_bytes;

    const int bq8_offset   = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((kqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_base      = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 4));
    const int qs_idx       = kqs % QI8_1;

    const uint32_t x_blk_init = (uint32_t) kbx_start * (uint32_t) sizeof(block_q6_K);
    const uint32_t x_ql_init  = x_blk_init + (uint32_t) (kqs * 4);
    const uint32_t x_qh_init  = x_blk_init + (uint32_t) (qh_base * 4);
    const uint32_t x_sc_init  = x_blk_init + (uint32_t) scale_offset;
    const uint32_t y_ds_init  = (uint32_t) ((kbx_start * (QK_K / QK8_1) + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
    const uint32_t y_qs_init  = (uint32_t) ((kbx_start * (QK_K / QK8_1) + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, qs) + qs_idx * 4);
    constexpr uint32_t X_STEP = 4u * (uint32_t) sizeof(block_q6_K);
    constexpr uint32_t Y_STEP = 4u * (uint32_t) (QK_K / QK8_1) * (uint32_t) sizeof(block_q8_1);

    const uint32_t cy0 = fastmodulo(channel_dst, nchannels_y);
    const char * ye0 = reinterpret_cast<const char *>(vy + (size_t) token * stride_col_y + (size_t) cy0 * stride_channel_y);

    if (match_ch1 < 0) {
        float sum_up = 0.0f;
        uint32_t xb = x_blk_init, xql = x_ql_init, xqh = x_qh_init, xsc = x_sc_init, yqs = y_qs_init, yds = y_ds_init;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            sum_up += q6k_dot_x1_saddr(vx_up_row, ye0, xb, xql, xqh, xsc, yqs, yds, vh_shift);
            xb += X_STEP; xql += X_STEP; xqh += X_STEP; xsc += X_STEP; yqs += Y_STEP; yds += Y_STEP;
        }
        sum_up = warp_reduce_sum<64, true>(sum_up);

        float sum_gate = 0.0f;
        xb = x_blk_init; xql = x_ql_init; xqh = x_qh_init; xsc = x_sc_init; yqs = y_qs_init; yds = y_ds_init;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            sum_gate += q6k_dot_x1_saddr(vx_gate_row, ye0, xb, xql, xqh, xsc, yqs, yds, vh_shift);
            xb += X_STEP; xql += X_STEP; xqh += X_STEP; xsc += X_STEP; yqs += Y_STEP; yds += Y_STEP;
        }
        sum_gate = warp_reduce_sum<64, true>(sum_gate);

        if (lane == 0) {
#if defined(__gfx900__)
            const float g_act = sum_gate * __builtin_amdgcn_rcpf(1.0f + __expf(-sum_gate));
#else
            const float g_act = sum_gate / (1.0f + exp2f(-sum_gate * 1.4426950408889634f));
#endif
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g_act * sum_up;
        }
    } else {
        const uint32_t cy1 = fastmodulo((uint32_t) match_ch1, nchannels_y);
        const char * ye1 = reinterpret_cast<const char *>(vy + (size_t) stride_col_y + (size_t) cy1 * stride_channel_y);

        float sum_up0 = 0.0f, sum_up1 = 0.0f;
        uint32_t xb = x_blk_init, xql = x_ql_init, xqh = x_qh_init, xsc = x_sc_init, yqs = y_qs_init, yds = y_ds_init;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            q6k_dot_x2_saddr(vx_up_row, ye0, ye1, xb, xql, xqh, xsc, yqs, yds, vh_shift, sum_up0, sum_up1);
            xb += X_STEP; xql += X_STEP; xqh += X_STEP; xsc += X_STEP; yqs += Y_STEP; yds += Y_STEP;
        }
        float su[2] = { sum_up0, sum_up1 };
        warp_reduce_sum_interleaved<64, 2>(su);
        sum_up0 = su[0]; sum_up1 = su[1];

        float sum_gt0 = 0.0f, sum_gt1 = 0.0f;
        xb = x_blk_init; xql = x_ql_init; xqh = x_qh_init; xsc = x_sc_init; yqs = y_qs_init; yds = y_ds_init;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            q6k_dot_x2_saddr(vx_gate_row, ye0, ye1, xb, xql, xqh, xsc, yqs, yds, vh_shift, sum_gt0, sum_gt1);
            xb += X_STEP; xql += X_STEP; xqh += X_STEP; xsc += X_STEP; yqs += Y_STEP; yds += Y_STEP;
        }
        float sg[2] = { sum_gt0, sum_gt1 };
        warp_reduce_sum_interleaved<64, 2>(sg);
        sum_gt0 = sg[0]; sum_gt1 = sg[1];

        if (lane == 0) {
#if defined(__gfx900__)
            const float g0 = sum_gt0 * __builtin_amdgcn_rcpf(1.0f + __expf(-sum_gt0));
            const float g1 = sum_gt1 * __builtin_amdgcn_rcpf(1.0f + __expf(-sum_gt1));
#else
            const float g0 = sum_gt0 / (1.0f + exp2f(-sum_gt0 * 1.4426950408889634f));
            const float g1 = sum_gt1 / (1.0f + exp2f(-sum_gt1 * 1.4426950408889634f));
#endif
            dst[(size_t) channel_dst * stride_channel_dst + row] = g0 * sum_up0;
            dst[(size_t) stride_col_dst + (size_t) match_ch1 * stride_channel_dst + row] = g1 * sum_up1;
        }
    }
}

template <int nwarps_y>
__launch_bounds__(64 * nwarps_y, 5)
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
    const uint32_t row = (uint32_t) __builtin_amdgcn_readfirstlane((int) (blockIdx.x * nwarps_y + threadIdx.y));
    if (row >= nrows_x) {
        return;
    }
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t token       = blockIdx.z;
    const int      lane        = threadIdx.x;

    const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids[(size_t) token * ids_stride + channel_dst]);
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
            if (__builtin_amdgcn_readfirstlane(idst[c]) == expert_id) {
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
            if (__builtin_amdgcn_readfirstlane(idst[c]) == expert_id) {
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
    const size_t row_base_bytes = ((size_t) expert_id * stride_channel_x + (size_t) row * stride_row_x) * sizeof(block_q6_K);
    const char * vx_up_row   = reinterpret_cast<const char *>(vx_up)   + row_base_bytes;
    const char * vx_gate_row = reinterpret_cast<const char *>(vx_gate) + row_base_bytes;

    const int bq8_offset   = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((kqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_base      = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 4));
    const int qs_idx       = kqs % QI8_1;

    const uint32_t x_blk_init = (uint32_t) kbx_start * (uint32_t) sizeof(block_q6_K);
    const uint32_t x_ql_init  = x_blk_init + (uint32_t) (kqs * 4);
    const uint32_t x_qh_init  = x_blk_init + (uint32_t) (qh_base * 4);
    const uint32_t x_sc_init  = x_blk_init + (uint32_t) scale_offset;
    const uint32_t y_ds_init  = (uint32_t) ((kbx_start * (QK_K / QK8_1) + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
    const uint32_t y_qs_init  = (uint32_t) ((kbx_start * (QK_K / QK8_1) + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, qs) + qs_idx * 4);
    constexpr uint32_t X_STEP = 4u * (uint32_t) sizeof(block_q6_K);
    constexpr uint32_t Y_STEP = 4u * (uint32_t) (QK_K / QK8_1) * (uint32_t) sizeof(block_q8_1);

    const uint32_t cy0 = fastmodulo(channel_dst, nchannels_y);
    const char * ye0 = reinterpret_cast<const char *>(vy + (size_t) token * stride_col_y + (size_t) cy0 * stride_channel_y);

    if (match_tok < 0) {
        float sum_up = 0.0f;
        uint32_t xb = x_blk_init, xql = x_ql_init, xqh = x_qh_init, xsc = x_sc_init, yqs = y_qs_init, yds = y_ds_init;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            sum_up += q6k_dot_x1_saddr(vx_up_row, ye0, xb, xql, xqh, xsc, yqs, yds, vh_shift);
            xb += X_STEP; xql += X_STEP; xqh += X_STEP; xsc += X_STEP; yqs += Y_STEP; yds += Y_STEP;
        }
        sum_up = warp_reduce_sum<64, true>(sum_up);

        float sum_gate = 0.0f;
        xb = x_blk_init; xql = x_ql_init; xqh = x_qh_init; xsc = x_sc_init; yqs = y_qs_init; yds = y_ds_init;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            sum_gate += q6k_dot_x1_saddr(vx_gate_row, ye0, xb, xql, xqh, xsc, yqs, yds, vh_shift);
            xb += X_STEP; xql += X_STEP; xqh += X_STEP; xsc += X_STEP; yqs += Y_STEP; yds += Y_STEP;
        }
        sum_gate = warp_reduce_sum<64, true>(sum_gate);

        if (lane == 0) {
#if defined(__gfx900__)
            const float g_act = sum_gate * __builtin_amdgcn_rcpf(1.0f + __expf(-sum_gate));
#else
            const float g_act = sum_gate / (1.0f + exp2f(-sum_gate * 1.4426950408889634f));
#endif
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g_act * sum_up;
        }
    } else {
        const uint32_t cy1 = fastmodulo((uint32_t) match_ch, nchannels_y);
        const char * ye1 = reinterpret_cast<const char *>(vy + (size_t) match_tok * stride_col_y + (size_t) cy1 * stride_channel_y);

        float sum_up0 = 0.0f, sum_up1 = 0.0f;
        uint32_t xb = x_blk_init, xql = x_ql_init, xqh = x_qh_init, xsc = x_sc_init, yqs = y_qs_init, yds = y_ds_init;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            q6k_dot_x2_saddr(vx_up_row, ye0, ye1, xb, xql, xqh, xsc, yqs, yds, vh_shift, sum_up0, sum_up1);
            xb += X_STEP; xql += X_STEP; xqh += X_STEP; xsc += X_STEP; yqs += Y_STEP; yds += Y_STEP;
        }
        float su[2] = { sum_up0, sum_up1 };
        warp_reduce_sum_interleaved<64, 2>(su);
        sum_up0 = su[0]; sum_up1 = su[1];

        float sum_gt0 = 0.0f, sum_gt1 = 0.0f;
        xb = x_blk_init; xql = x_ql_init; xqh = x_qh_init; xsc = x_sc_init; yqs = y_qs_init; yds = y_ds_init;
#pragma unroll 1
        for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
            q6k_dot_x2_saddr(vx_gate_row, ye0, ye1, xb, xql, xqh, xsc, yqs, yds, vh_shift, sum_gt0, sum_gt1);
            xb += X_STEP; xql += X_STEP; xqh += X_STEP; xsc += X_STEP; yqs += Y_STEP; yds += Y_STEP;
        }
        float sg[2] = { sum_gt0, sum_gt1 };
        warp_reduce_sum_interleaved<64, 2>(sg);
        sum_gt0 = sg[0]; sum_gt1 = sg[1];

        if (lane == 0) {
#if defined(__gfx900__)
            const float g0 = sum_gt0 * __builtin_amdgcn_rcpf(1.0f + __expf(-sum_gt0));
            const float g1 = sum_gt1 * __builtin_amdgcn_rcpf(1.0f + __expf(-sum_gt1));
#else
            const float g0 = sum_gt0 / (1.0f + exp2f(-sum_gt0 * 1.4426950408889634f));
            const float g1 = sum_gt1 / (1.0f + exp2f(-sum_gt1 * 1.4426950408889634f));
#endif
            dst[(size_t) token     * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g0 * sum_up0;
            dst[(size_t) match_tok * stride_col_dst + (size_t) match_ch    * stride_channel_dst + row] = g1 * sum_up1;
        }
    }
}


// ============================================================================
// VDR=4 (8 lanes per Q6_K block -> 64 lanes = ALL 8 Q6_K blocks of K=2048 in 1 shot!)
// Uses 16-byte dwordx4 loads for ql/qh (2-byte aligned via memcpy) and 16-element
// int16x2 accumulation (max |sum| = 8 * 32 * 127 = 32,512 <= 32,767: overflow-proof!).
// 2-pass #pragma unroll 1 over {up, gate} keeps VGPRs <= 48 (5 waves/EU N=2..4, 7 waves/EU N=1, 0 spills).
// ============================================================================
static __device__ __forceinline__ int4 q6k_load_i4_b2(const char * __restrict__ p) {
    int4 r;
    __builtin_memcpy(&r, p, 16);
    return r;
}

template <bool is_soa = false>
static __device__ __forceinline__ float q6k_dot_x1_saddr_vdr4(
        const char * __restrict__ vx_exp,
        const char * __restrict__ vy_e0,
        const uint32_t x_blk_off,
        const uint32_t x_ql_off,
        const uint32_t x_qh_off,
        const uint32_t x_sc_off,
        const uint32_t y_qs_off,
        const uint32_t y_ds_off,
        const int vh_shift) {
    constexpr uint32_t Y_BLK2 = 2u * (uint32_t) sizeof(block_q8_1);
    constexpr size_t SC_IMM = is_soa ? 0u : offsetof(block_q6_K, scales);
    constexpr size_t D_IMM  = is_soa ? 0u : offsetof(block_q6_K, d);
    const int4 vl4 = is_soa ? *reinterpret_cast<const int4 *>(vx_exp + (size_t) x_ql_off) : q6k_load_i4_b2(vx_exp + (size_t) x_ql_off);
    const int4 vh4 = is_soa ? *reinterpret_cast<const int4 *>(vx_exp + (size_t) x_qh_off) : q6k_load_i4_b2(vx_exp + (size_t) x_qh_off + offsetof(block_q6_K, qh));
    int sc0  = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + SC_IMM);
    int sc1  = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + (SC_IMM + 4));
    uint16_t d_u16 = *reinterpret_cast<const uint16_t *>(vx_exp + (size_t) x_blk_off + D_IMM);
#if defined(__gfx900__)
    if constexpr (is_soa) {
        // Issue sc0, sc1, d alongside ql/qh BEFORE vmcnt(0) so SoA never suffers a cold end-of-dot HBM2 miss!
        asm volatile("" : "+v"(sc0), "+v"(sc1), "+v"(d_u16) : "v"(vl4.x), "v"(vh4.x));
    }
#endif
    __half d_h_v;
    __builtin_memcpy(&d_h_v, &d_u16, 2);
    const float d = __half2float(d_h_v);

#if defined(__gfx900__)
    uint32_t pa0 = 0, pa1 = 0;
    auto do_half = [&](int vl0, int vl1, int vh0, int vh1, uint32_t yoff, bool first) {
        const int2 y0 = *reinterpret_cast<const int2 *>(vy_e0 + (size_t) y_qs_off + yoff);
        const int2 y1 = *reinterpret_cast<const int2 *>(vy_e0 + (size_t) y_qs_off + (Y_BLK2 + yoff));
        auto dj = [&](int vl, int vhr, int y0w, int y1w, bool f) {
            const int vh = vhr >> vh_shift;
            uint32_t qe, qo, ye, yo;
            ggml_gfx900_unpack_q6u4_evenodd((uint32_t) ((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030)), qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) y0w, ye, yo);
            if (f) asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa0) : "v"(qe), "v"(ye));
            else   asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qe), "v"(ye));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qo), "v"(yo));
            ggml_gfx900_unpack_q6u4_evenodd((uint32_t) (((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030)), qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) y1w, ye, yo);
            if (f) asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa1) : "v"(qe), "v"(ye));
            else   asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qe), "v"(ye));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qo), "v"(yo));
        };
        dj(vl0, vh0, y0.x, y1.x, first);
        dj(vl1, vh1, y0.y, y1.y, false);
    };
    do_half(vl4.x, vl4.y, vh4.x, vh4.y, 0u, true);
    do_half(vl4.z, vl4.w, vh4.z, vh4.w, 8u, false);
    const int sa0 = ggml_gfx900_hadd_i16x2(pa0);
    const int sa1 = ggml_gfx900_hadd_i16x2(pa1);
#else
    int sa0 = 0, sa1 = 0;
    auto dj = [&](int vl, int vhr, uint32_t yoff) {
        const int vh = vhr >> vh_shift;
        {
            const uint32_t q6_u = (uint32_t) ((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int) ((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa0 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e0 + (size_t) y_qs_off + yoff), sa0);
        }
        {
            const uint32_t q6_u = (uint32_t) (((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int) ((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa1 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e0 + (size_t) y_qs_off + (Y_BLK2 + yoff)), sa1);
        }
    };
    dj(vl4.x, vh4.x, 0u); dj(vl4.y, vh4.y, 4u); dj(vl4.z, vh4.z, 8u); dj(vl4.w, vh4.w, 12u);
#endif
    const float ya0_d = __half2float(*reinterpret_cast<const __half *>(vy_e0 + (size_t) y_ds_off));
    const float ya1_d = __half2float(*reinterpret_cast<const __half *>(vy_e0 + (size_t) y_ds_off + Y_BLK2));
    return d * (ya0_d * (float) (sa0 * sc0) + ya1_d * (float) (sa1 * sc1));
}

template <bool is_soa = false>
static __device__ __forceinline__ void q6k_dot_x2_saddr_vdr4(
        const char * __restrict__ vx_exp,
        const char * __restrict__ vy_e0,
        const char * __restrict__ vy_e1,
        const uint32_t x_blk_off,
        const uint32_t x_ql_off,
        const uint32_t x_qh_off,
        const uint32_t x_sc_off,
        const uint32_t y_qs_off,
        const uint32_t y_ds_off,
        const int vh_shift,
        float & acc0,
        float & acc1) {
    constexpr uint32_t Y_BLK2 = 2u * (uint32_t) sizeof(block_q8_1);
    constexpr size_t SC_IMM = is_soa ? 0u : offsetof(block_q6_K, scales);
    constexpr size_t D_IMM  = is_soa ? 0u : offsetof(block_q6_K, d);
    const int4 vl4 = is_soa ? *reinterpret_cast<const int4 *>(vx_exp + (size_t) x_ql_off) : q6k_load_i4_b2(vx_exp + (size_t) x_ql_off);
    const int4 vh4 = is_soa ? *reinterpret_cast<const int4 *>(vx_exp + (size_t) x_qh_off) : q6k_load_i4_b2(vx_exp + (size_t) x_qh_off + offsetof(block_q6_K, qh));
    int sc0  = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + SC_IMM);
    int sc1  = *reinterpret_cast<const int8_t *>(vx_exp + (size_t) x_sc_off + (SC_IMM + 4));
    uint16_t d_u16 = *reinterpret_cast<const uint16_t *>(vx_exp + (size_t) x_blk_off + D_IMM);
#if defined(__gfx900__)
    if constexpr (is_soa) {
        asm volatile("" : "+v"(sc0), "+v"(sc1), "+v"(d_u16) : "v"(vl4.x), "v"(vh4.x));
    }
#endif
    __half d_h_v;
    __builtin_memcpy(&d_h_v, &d_u16, 2);
    const float d = __half2float(d_h_v);

#if defined(__gfx900__)
    uint32_t pa0 = 0, pb0 = 0, pa1 = 0, pb1 = 0;
    auto dj = [&](int vl, int vhr, uint32_t yoff, bool first) {
        const int vh = vhr >> vh_shift;
        uint32_t qe, qo, ye, yo;
        {
            ggml_gfx900_unpack_q6u4_evenodd((uint32_t) ((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030)), qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd(*reinterpret_cast<const uint32_t *>(vy_e0 + (size_t) y_qs_off + yoff), ye, yo);
            if (first) asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa0) : "v"(qe), "v"(ye));
            else       asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qe), "v"(ye));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qo), "v"(yo));
            ggml_gfx900_unpack_i8x4_evenodd(*reinterpret_cast<const uint32_t *>(vy_e1 + (size_t) y_qs_off + yoff), ye, yo);
            if (first) asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pb0) : "v"(qe), "v"(ye));
            else       asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb0) : "v"(qe), "v"(ye));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb0) : "v"(qo), "v"(yo));
        }
        {
            ggml_gfx900_unpack_q6u4_evenodd((uint32_t) (((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030)), qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd(*reinterpret_cast<const uint32_t *>(vy_e0 + (size_t) y_qs_off + (Y_BLK2 + yoff)), ye, yo);
            if (first) asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa1) : "v"(qe), "v"(ye));
            else       asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qe), "v"(ye));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qo), "v"(yo));
            ggml_gfx900_unpack_i8x4_evenodd(*reinterpret_cast<const uint32_t *>(vy_e1 + (size_t) y_qs_off + (Y_BLK2 + yoff)), ye, yo);
            if (first) asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pb1) : "v"(qe), "v"(ye));
            else       asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb1) : "v"(qe), "v"(ye));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb1) : "v"(qo), "v"(yo));
        }
    };
    dj(vl4.x, vh4.x, 0u,  true);
    dj(vl4.y, vh4.y, 4u,  false);
    dj(vl4.z, vh4.z, 8u,  false);
    dj(vl4.w, vh4.w, 12u, false);
    const int sa0 = ggml_gfx900_hadd_i16x2(pa0);
    const int sa1 = ggml_gfx900_hadd_i16x2(pa1);
    const int sb0 = ggml_gfx900_hadd_i16x2(pb0);
    const int sb1 = ggml_gfx900_hadd_i16x2(pb1);
#else
    int sa0 = 0, sa1 = 0, sb0 = 0, sb1 = 0;
    auto dj = [&](int vl, int vhr, uint32_t yoff) {
        const int vh = vhr >> vh_shift;
        {
            const uint32_t q6_u = (uint32_t) ((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int) ((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa0 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e0 + (size_t) y_qs_off + yoff), sa0);
            sb0 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e1 + (size_t) y_qs_off + yoff), sb0);
        }
        {
            const uint32_t q6_u = (uint32_t) (((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int) ((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa1 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e0 + (size_t) y_qs_off + (Y_BLK2 + yoff)), sa1);
            sb1 = ggml_cuda_dp4a(q6_s, *reinterpret_cast<const int *>(vy_e1 + (size_t) y_qs_off + (Y_BLK2 + yoff)), sb1);
        }
    };
    dj(vl4.x, vh4.x, 0u); dj(vl4.y, vh4.y, 4u); dj(vl4.z, vh4.z, 8u); dj(vl4.w, vh4.w, 12u);
#endif
    const float ya0_d = __half2float(*reinterpret_cast<const __half *>(vy_e0 + (size_t) y_ds_off));
    const float ya1_d = __half2float(*reinterpret_cast<const __half *>(vy_e0 + (size_t) y_ds_off + Y_BLK2));
    const float yb0_d = __half2float(*reinterpret_cast<const __half *>(vy_e1 + (size_t) y_ds_off));
    const float yb1_d = __half2float(*reinterpret_cast<const __half *>(vy_e1 + (size_t) y_ds_off + Y_BLK2));
    acc0 += d * (ya0_d * (float) (sa0 * sc0) + ya1_d * (float) (sa1 * sc1));
    acc1 += d * (yb0_d * (float) (sb0 * sc0) + yb1_d * (float) (sb1 * sc1));
}

template <int nwarps_y, int min_waves_eu, bool is_soa = false>
__launch_bounds__(64 * nwarps_y, min_waves_eu)
static __global__ void mul_mat_vec_q6_K_moe_gate_up_n1_vdr4_wave64(
        const void * __restrict__ vx_up,
        const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint3 nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_channel_dst) {
    const uint32_t row = (uint32_t) __builtin_amdgcn_readfirstlane((int) (blockIdx.x * nwarps_y + threadIdx.y));
    if (row >= nrows_x) {
        return;
    }
    const uint32_t channel_dst = blockIdx.y;
    const int      lane        = threadIdx.x;
    const int32_t  expert_id   = __builtin_amdgcn_readfirstlane(ids[channel_dst]);
    if (expert_id < 0) {
        if (lane == 0) {
            dst[(size_t) channel_dst * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    const int kbx  = lane >> 3;
    const int sub  = lane & 7;
    const int half = sub >> 2;
    const int rem  = sub & 3;
    const int bq8  = 4 * half + (rem >> 1);
    const int sc_o = 8 * half + rem;
    const int vhs  = 2 * (rem >> 1);
    const int qhb  = 8 * half + ((rem & 1) << 2);
    const int qsi  = (rem & 1) << 2;

    const size_t base_bytes = is_soa
        ? ((size_t) expert_id * stride_channel_x * sizeof(block_q6_K))
        : (((size_t) expert_id * stride_channel_x + (size_t) row * stride_row_x) * sizeof(block_q6_K));
    const char * vx_up_base   = reinterpret_cast<const char *>(vx_up)   + base_bytes;
    const char * vx_gate_base = reinterpret_cast<const char *>(vx_gate) + base_bytes;

    const uint32_t blk_soa = row * stride_row_x + (uint32_t) kbx;
    const uint32_t xb  = is_soa ? (stride_channel_x * 208u + (blk_soa << 1))                          : ((uint32_t) kbx * (uint32_t) sizeof(block_q6_K));
    const uint32_t xql = is_soa ? ((blk_soa << 7) + (uint32_t) (sub << 4))                            : (xb + (uint32_t) (sub * 16));
    const uint32_t xqh = is_soa ? ((stride_channel_x << 7) + (blk_soa << 6) + (uint32_t) (qhb << 2))  : (xb + (uint32_t) (qhb * 4));
    const uint32_t xsc = is_soa ? (stride_channel_x * 192u + (blk_soa << 4) + (uint32_t) sc_o)        : (xb + (uint32_t) sc_o);
    const uint32_t yds = (uint32_t) ((kbx * (QK_K / QK8_1) + bq8) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
    const uint32_t yqs = (uint32_t) ((kbx * (QK_K / QK8_1) + bq8) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, qs) + qsi * 4);

    const uint32_t cy0 = fastmodulo(channel_dst, nchannels_y);
    const char * ye0 = reinterpret_cast<const char *>(vy + (size_t) cy0 * stride_channel_y);

    float vals[2];
#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        vals[p] = q6k_dot_x1_saddr_vdr4<is_soa>(p == 0 ? vx_up_base : vx_gate_base, ye0, xb, xql, xqh, xsc, yqs, yds, vhs);
    }
    warp_reduce_sum_interleaved<64, 2>(vals);

    if (lane == 0) {
#if defined(__gfx900__)
        const float g_act = vals[1] * __builtin_amdgcn_rcpf(1.0f + __expf(-vals[1]));
#else
        const float g_act = vals[1] / (1.0f + exp2f(-vals[1] * 1.4426950408889634f));
#endif
        dst[(size_t) channel_dst * stride_channel_dst + row] = g_act * vals[0];
    }
}

template <int nwarps_y, int min_waves_eu, bool is_soa = false>
__launch_bounds__(64 * nwarps_y, min_waves_eu)
static __global__ void mul_mat_vec_q6_K_moe_gate_up_n2_vdr4_wave64(
        const void * __restrict__ vx_up,
        const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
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
    const uint32_t row = (uint32_t) __builtin_amdgcn_readfirstlane((int) (blockIdx.x * nwarps_y + threadIdx.y));
    if (row >= nrows_x) {
        return;
    }
    const uint32_t token       = blockIdx.z;
    const uint32_t channel_dst = blockIdx.y;
    const int      lane        = threadIdx.x;

    const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids[(size_t) token * ids_stride + channel_dst]);
    if (expert_id < 0) {
        if (lane == 0) {
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    int match_ch1 = -1;
    if (token == 1) {
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            if (__builtin_amdgcn_readfirstlane(ids[c]) == expert_id) {
                return;
            }
        }
    } else {
        const int32_t * ids1 = ids + ids_stride;
        for (uint32_t c = 0; c < nchannels_dst; ++c) {
            if (__builtin_amdgcn_readfirstlane(ids1[c]) == expert_id) {
                match_ch1 = (int) c;
                break;
            }
        }
    }

    const size_t base_bytes = is_soa
        ? ((size_t) expert_id * stride_channel_x * sizeof(block_q6_K))
        : (((size_t) expert_id * stride_channel_x + (size_t) row * stride_row_x) * sizeof(block_q6_K));
    const char * vx_up_row   = reinterpret_cast<const char *>(vx_up)   + base_bytes;
    const char * vx_gate_row = reinterpret_cast<const char *>(vx_gate) + base_bytes;

    const uint32_t cy0 = fastmodulo(channel_dst, nchannels_y);
    const char * ye0 = reinterpret_cast<const char *>(vy + (size_t) token * stride_col_y + (size_t) cy0 * stride_channel_y);

    if (match_ch1 < 0) {
        float vals[2];
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int kbx  = lane >> 3;
            const int sub  = lane & 7;
            const int half = sub >> 2;
            const int rem  = sub & 3;
            const int bq8  = 4 * half + (rem >> 1);
            const uint32_t blk_soa = row * stride_row_x + (uint32_t) kbx;
            const uint32_t xb  = is_soa ? (stride_channel_x * 208u + (blk_soa << 1))                                         : ((uint32_t) kbx * (uint32_t) sizeof(block_q6_K));
            const uint32_t xql = is_soa ? ((blk_soa << 7) + (uint32_t) (sub << 4))                                           : (xb + (uint32_t) (sub * 16));
            const uint32_t xqh = is_soa ? ((stride_channel_x << 7) + (blk_soa << 6) + (uint32_t) ((8 * half + ((rem & 1) << 2)) << 2)) : (xb + (uint32_t) ((8 * half + ((rem & 1) << 2)) * 4));
            const uint32_t xsc = is_soa ? (stride_channel_x * 192u + (blk_soa << 4) + (uint32_t) (8 * half + rem))           : (xb + (uint32_t) (8 * half + rem));
            const uint32_t yds = (uint32_t) ((kbx * (QK_K / QK8_1) + bq8) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
            vals[p] = q6k_dot_x1_saddr_vdr4<is_soa>(
                p == 0 ? vx_up_row : vx_gate_row, ye0, xb, xql, xqh, xsc,
                yds + (uint32_t) (offsetof(block_q8_1, qs) - offsetof(block_q8_1, ds) + ((rem & 1) << 4)),
                yds, 2 * (rem >> 1));
        }
        warp_reduce_sum_interleaved<64, 2>(vals);
        if (lane == 0) {
#if defined(__gfx900__)
            const float g_act = vals[1] * __builtin_amdgcn_rcpf(1.0f + __expf(-vals[1]));
#else
            const float g_act = vals[1] / (1.0f + exp2f(-vals[1] * 1.4426950408889634f));
#endif
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g_act * vals[0];
        }
    } else {
        const uint32_t cy1 = fastmodulo((uint32_t) match_ch1, nchannels_y);
        const char * ye1 = reinterpret_cast<const char *>(vy + (size_t) stride_col_y + (size_t) cy1 * stride_channel_y);

        float out0[2], out1[2];
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int kbx  = lane >> 3;
            const int sub  = lane & 7;
            const int half = sub >> 2;
            const int rem  = sub & 3;
            const int bq8  = 4 * half + (rem >> 1);
            const uint32_t blk_soa = row * stride_row_x + (uint32_t) kbx;
            const uint32_t xb  = is_soa ? (stride_channel_x * 208u + (blk_soa << 1))                                         : ((uint32_t) kbx * (uint32_t) sizeof(block_q6_K));
            const uint32_t xql = is_soa ? ((blk_soa << 7) + (uint32_t) (sub << 4))                                           : (xb + (uint32_t) (sub * 16));
            const uint32_t xqh = is_soa ? ((stride_channel_x << 7) + (blk_soa << 6) + (uint32_t) ((8 * half + ((rem & 1) << 2)) << 2)) : (xb + (uint32_t) ((8 * half + ((rem & 1) << 2)) * 4));
            const uint32_t xsc = is_soa ? (stride_channel_x * 192u + (blk_soa << 4) + (uint32_t) (8 * half + rem))           : (xb + (uint32_t) (8 * half + rem));
            const uint32_t yds = (uint32_t) ((kbx * (QK_K / QK8_1) + bq8) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
            float pair[2] = { 0.0f, 0.0f };
            q6k_dot_x2_saddr_vdr4<is_soa>(
                p == 0 ? vx_up_row : vx_gate_row, ye0, ye1, xb, xql, xqh, xsc,
                yds + (uint32_t) (offsetof(block_q8_1, qs) - offsetof(block_q8_1, ds) + ((rem & 1) << 4)),
                yds, 2 * (rem >> 1), pair[0], pair[1]);
            warp_reduce_sum_interleaved<64, 2>(pair);
            out0[p] = pair[0];
            out1[p] = pair[1];
        }
        if (lane == 0) {
#if defined(__gfx900__)
            const float g0 = out0[1] * __builtin_amdgcn_rcpf(1.0f + __expf(-out0[1]));
            const float g1 = out1[1] * __builtin_amdgcn_rcpf(1.0f + __expf(-out1[1]));
#else
            const float g0 = out0[1] / (1.0f + exp2f(-out0[1] * 1.4426950408889634f));
            const float g1 = out1[1] / (1.0f + exp2f(-out1[1] * 1.4426950408889634f));
#endif
            dst[(size_t) channel_dst * stride_channel_dst + row] = g0 * out0[0];
            dst[(size_t) stride_col_dst + (size_t) match_ch1 * stride_channel_dst + row] = g1 * out1[0];
        }
    }
}

template <int nwarps_y, int min_waves_eu, bool is_soa = false>
__launch_bounds__(64 * nwarps_y, min_waves_eu)
static __global__ void mul_mat_vec_q6_K_moe_gate_up_n34_vdr4_wave64(
        const void * __restrict__ vx_up,
        const void * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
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
    const uint32_t row = (uint32_t) __builtin_amdgcn_readfirstlane((int) (blockIdx.x * nwarps_y + threadIdx.y));
    if (row >= nrows_x) {
        return;
    }
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t token       = blockIdx.z;
    const int      lane        = threadIdx.x;

    const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids[(size_t) token * ids_stride + channel_dst]);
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
            if (__builtin_amdgcn_readfirstlane(idst[c]) == expert_id) {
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
            if (__builtin_amdgcn_readfirstlane(idst[c]) == expert_id) {
                match_tok = (int) t;
                match_ch  = (int) c;
                break;
            }
        }
        if (match_tok >= 0) break;
    }

    const size_t base_bytes = is_soa
        ? ((size_t) expert_id * stride_channel_x * sizeof(block_q6_K))
        : (((size_t) expert_id * stride_channel_x + (size_t) row * stride_row_x) * sizeof(block_q6_K));
    const char * vx_up_row   = reinterpret_cast<const char *>(vx_up)   + base_bytes;
    const char * vx_gate_row = reinterpret_cast<const char *>(vx_gate) + base_bytes;

    const uint32_t cy0 = fastmodulo(channel_dst, nchannels_y);
    const char * ye0 = reinterpret_cast<const char *>(vy + (size_t) token * stride_col_y + (size_t) cy0 * stride_channel_y);

    if (match_tok < 0) {
        float vals[2];
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int kbx  = lane >> 3;
            const int sub  = lane & 7;
            const int half = sub >> 2;
            const int rem  = sub & 3;
            const int bq8  = 4 * half + (rem >> 1);
            const uint32_t blk_soa = row * stride_row_x + (uint32_t) kbx;
            const uint32_t xb  = is_soa ? (stride_channel_x * 208u + (blk_soa << 1))                                         : ((uint32_t) kbx * (uint32_t) sizeof(block_q6_K));
            const uint32_t xql = is_soa ? ((blk_soa << 7) + (uint32_t) (sub << 4))                                           : (xb + (uint32_t) (sub * 16));
            const uint32_t xqh = is_soa ? ((stride_channel_x << 7) + (blk_soa << 6) + (uint32_t) ((8 * half + ((rem & 1) << 2)) << 2)) : (xb + (uint32_t) ((8 * half + ((rem & 1) << 2)) * 4));
            const uint32_t xsc = is_soa ? (stride_channel_x * 192u + (blk_soa << 4) + (uint32_t) (8 * half + rem))           : (xb + (uint32_t) (8 * half + rem));
            const uint32_t yds = (uint32_t) ((kbx * (QK_K / QK8_1) + bq8) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
            vals[p] = q6k_dot_x1_saddr_vdr4<is_soa>(
                p == 0 ? vx_up_row : vx_gate_row, ye0, xb, xql, xqh, xsc,
                yds + (uint32_t) (offsetof(block_q8_1, qs) - offsetof(block_q8_1, ds) + ((rem & 1) << 4)),
                yds, 2 * (rem >> 1));
        }
        warp_reduce_sum_interleaved<64, 2>(vals);
        if (lane == 0) {
#if defined(__gfx900__)
            const float g_act = vals[1] * __builtin_amdgcn_rcpf(1.0f + __expf(-vals[1]));
#else
            const float g_act = vals[1] / (1.0f + exp2f(-vals[1] * 1.4426950408889634f));
#endif
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g_act * vals[0];
        }
    } else {
        const uint32_t cy1 = fastmodulo((uint32_t) match_ch, nchannels_y);
        const char * ye1 = reinterpret_cast<const char *>(vy + (size_t) match_tok * stride_col_y + (size_t) cy1 * stride_channel_y);

        float out0[2], out1[2];
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int kbx  = lane >> 3;
            const int sub  = lane & 7;
            const int half = sub >> 2;
            const int rem  = sub & 3;
            const int bq8  = 4 * half + (rem >> 1);
            const uint32_t blk_soa = row * stride_row_x + (uint32_t) kbx;
            const uint32_t xb  = is_soa ? (stride_channel_x * 208u + (blk_soa << 1))                                         : ((uint32_t) kbx * (uint32_t) sizeof(block_q6_K));
            const uint32_t xql = is_soa ? ((blk_soa << 7) + (uint32_t) (sub << 4))                                           : (xb + (uint32_t) (sub * 16));
            const uint32_t xqh = is_soa ? ((stride_channel_x << 7) + (blk_soa << 6) + (uint32_t) ((8 * half + ((rem & 1) << 2)) << 2)) : (xb + (uint32_t) ((8 * half + ((rem & 1) << 2)) * 4));
            const uint32_t xsc = is_soa ? (stride_channel_x * 192u + (blk_soa << 4) + (uint32_t) (8 * half + rem))           : (xb + (uint32_t) (8 * half + rem));
            const uint32_t yds = (uint32_t) ((kbx * (QK_K / QK8_1) + bq8) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
            float pair[2] = { 0.0f, 0.0f };
            q6k_dot_x2_saddr_vdr4<is_soa>(
                p == 0 ? vx_up_row : vx_gate_row, ye0, ye1, xb, xql, xqh, xsc,
                yds + (uint32_t) (offsetof(block_q8_1, qs) - offsetof(block_q8_1, ds) + ((rem & 1) << 4)),
                yds, 2 * (rem >> 1), pair[0], pair[1]);
            warp_reduce_sum_interleaved<64, 2>(pair);
            out0[p] = pair[0];
            out1[p] = pair[1];
        }
        if (lane == 0) {
#if defined(__gfx900__)
            const float g0 = out0[1] * __builtin_amdgcn_rcpf(1.0f + __expf(-out0[1]));
            const float g1 = out1[1] * __builtin_amdgcn_rcpf(1.0f + __expf(-out1[1]));
#else
            const float g0 = out0[1] / (1.0f + exp2f(-out0[1] * 1.4426950408889634f));
            const float g1 = out1[1] / (1.0f + exp2f(-out1[1] * 1.4426950408889634f));
#endif
            dst[(size_t) token     * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = g0 * out0[0];
            dst[(size_t) match_tok * stride_col_dst + (size_t) match_ch    * stride_channel_dst + row] = g1 * out1[0];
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
    static const bool enable_vdr4 = [] {
        const char * env = getenv("GGML_HIP_MOE_Q6K_VDR4");
        return !(env != nullptr && atoi(env) == 0);
    }();
    const bool is_soa = ggml_hip_is_q6k_soa(vx_up) && ggml_hip_is_q6k_soa(vx_gate);
    if ((!enabled && !is_soa) || ncols_dst < 1 || ncols_dst > 4) {
        return false;
    }

    // VDR=4 zero-loop 16B dwordx4 path for K == 2048 (8 Q6_K blocks = 1 wave64, 0 spills!)
    if ((enable_vdr4 || is_soa) && ncols_x == 8u * QK_K) {
        constexpr int nwarps_v4 = 2;
        const dim3 bdims_v4(64, nwarps_v4, 1);
        const dim3 gdims_v4((nrows_x + nwarps_v4 - 1) / nwarps_v4, nchannels_dst, ncols_dst);
        if (is_soa) {
            if (ncols_dst == 1) {
                mul_mat_vec_q6_K_moe_gate_up_n1_vdr4_wave64<nwarps_v4, 5, true><<<gdims_v4, bdims_v4, 0, stream>>>(
                    vx_up, vx_gate, (const block_q8_1 *) vy, ids, dst,
                    nrows_x, nchannels_y, stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst);
            } else if (ncols_dst == 2) {
                mul_mat_vec_q6_K_moe_gate_up_n2_vdr4_wave64<nwarps_v4, 5, true><<<gdims_v4, bdims_v4, 0, stream>>>(
                    vx_up, vx_gate, (const block_q8_1 *) vy, ids, dst,
                    nrows_x, nchannels_y, nchannels_dst,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, ids_stride);
            } else {
                mul_mat_vec_q6_K_moe_gate_up_n34_vdr4_wave64<nwarps_v4, 5, true><<<gdims_v4, bdims_v4, 0, stream>>>(
                    vx_up, vx_gate, (const block_q8_1 *) vy, ids, dst,
                    nrows_x, nchannels_y, nchannels_dst, ncols_dst,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, ids_stride);
            }
        } else {
            if (ncols_dst == 1) {
                mul_mat_vec_q6_K_moe_gate_up_n1_vdr4_wave64<nwarps_v4, 6, false><<<gdims_v4, bdims_v4, 0, stream>>>(
                    vx_up, vx_gate, (const block_q8_1 *) vy, ids, dst,
                    nrows_x, nchannels_y, stride_row_x, stride_channel_x, stride_channel_y, stride_channel_dst);
            } else if (ncols_dst == 2) {
                mul_mat_vec_q6_K_moe_gate_up_n2_vdr4_wave64<nwarps_v4, 5, false><<<gdims_v4, bdims_v4, 0, stream>>>(
                    vx_up, vx_gate, (const block_q8_1 *) vy, ids, dst,
                    nrows_x, nchannels_y, nchannels_dst,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, ids_stride);
            } else {
                mul_mat_vec_q6_K_moe_gate_up_n34_vdr4_wave64<nwarps_v4, 5, false><<<gdims_v4, bdims_v4, 0, stream>>>(
                    vx_up, vx_gate, (const block_q8_1 *) vy, ids, dst,
                    nrows_x, nchannels_y, nchannels_dst, ncols_dst,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
                    stride_channel_dst, stride_col_dst, ids_stride);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (ncols_dst < 2) {
        return false;
    }

    constexpr int nwarps_y = 4;
    const dim3 bdims(64, nwarps_y, 1);
    const dim3 gdims((nrows_x + nwarps_y - 1) / nwarps_y, nchannels_dst, ncols_dst);

    if (ncols_dst == 2) {
        mul_mat_vec_q6_K_moe_gate_up_n2_split_wave64<nwarps_y, 6><<<gdims, bdims, 0, stream>>>(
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


// Load one block_q6_K once from HBM2 and dot against THREE Q8_1 vectors (streaming y0, y1, y2 from L1).
static __device__ __forceinline__ void q6k_dot_x3(
        const void * __restrict__ vbq,
        const block_q8_1 * __restrict__ bq8_0,
        const block_q8_1 * __restrict__ bq8_1,
        const block_q8_1 * __restrict__ bq8_2,
        const int kbx,
        const int iqs,
        float & acc0,
        float & acc1,
        float & acc2) {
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
    const block_q8_1 & yc0 = bq8_2[bq8_offset + 0];
    const block_q8_1 & yc1 = bq8_2[bq8_offset + 2];

#if defined(__gfx900__)
    uint32_t pa0 = 0, pa1 = 0, pb0 = 0, pb1 = 0, pc0 = 0, pc1 = 0;

#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        const int vl = get_int_b4(bq6_K->ql, iqs + j);
        const int vh = get_int_b4(bq6_K->qh, qh_base + j) >> vh_shift;
        {
            const uint32_t q6_u = (uint32_t)((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            uint32_t qe, qo, yae, yao, ybe, ybo, yce, yco;
            ggml_gfx900_unpack_q6u4_evenodd(q6_u, qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(ya0.qs, qs_idx + j), yae, yao);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(yb0.qs, qs_idx + j), ybe, ybo);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(yc0.qs, qs_idx + j), yce, yco);
            if (j == 0) {
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa0) : "v"(qe), "v"(yae));
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pb0) : "v"(qe), "v"(ybe));
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pc0) : "v"(qe), "v"(yce));
            } else {
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qe), "v"(yae));
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb0) : "v"(qe), "v"(ybe));
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pc0) : "v"(qe), "v"(yce));
            }
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa0) : "v"(qo), "v"(yao));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb0) : "v"(qo), "v"(ybo));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pc0) : "v"(qo), "v"(yco));
        }
        {
            const uint32_t q6_u = (uint32_t)(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            uint32_t qe, qo, yae, yao, ybe, ybo, yce, yco;
            ggml_gfx900_unpack_q6u4_evenodd(q6_u, qe, qo);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(ya1.qs, qs_idx + j), yae, yao);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(yb1.qs, qs_idx + j), ybe, ybo);
            ggml_gfx900_unpack_i8x4_evenodd((uint32_t) get_int_b4(yc1.qs, qs_idx + j), yce, yco);
            if (j == 0) {
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pa1) : "v"(qe), "v"(yae));
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pb1) : "v"(qe), "v"(ybe));
                asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(pc1) : "v"(qe), "v"(yce));
            } else {
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qe), "v"(yae));
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb1) : "v"(qe), "v"(ybe));
                asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pc1) : "v"(qe), "v"(yce));
            }
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pa1) : "v"(qo), "v"(yao));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pb1) : "v"(qo), "v"(ybo));
            asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(pc1) : "v"(qo), "v"(yco));
        }
    }
    const int sa0   = ggml_gfx900_hadd_i16x2(pa0);
    const int sa1   = ggml_gfx900_hadd_i16x2(pa1);
    const int sb0   = ggml_gfx900_hadd_i16x2(pb0);
    const int sb1   = ggml_gfx900_hadd_i16x2(pb1);
    const int sc0_i = ggml_gfx900_hadd_i16x2(pc0);
    const int sc1_i = ggml_gfx900_hadd_i16x2(pc1);
#else
    int sa0 = 0, sa1 = 0, sb0 = 0, sb1 = 0, sc0_i = 0, sc1_i = 0;

#pragma unroll
    for (int j = 0; j < VDR_Q6_K_Q8_1_MMVQ; ++j) {
        const int vl = get_int_b4(bq6_K->ql, iqs + j);
        const int vh = get_int_b4(bq6_K->qh, qh_base + j) >> vh_shift;
        {
            const uint32_t q6_u = (uint32_t)((vl & 0x0F0F0F0F) | ((vh << 4) & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int)((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa0   = ggml_cuda_dp4a(q6_s, get_int_b4(ya0.qs, qs_idx + j), sa0);
            sb0   = ggml_cuda_dp4a(q6_s, get_int_b4(yb0.qs, qs_idx + j), sb0);
            sc0_i = ggml_cuda_dp4a(q6_s, get_int_b4(yc0.qs, qs_idx + j), sc0_i);
        }
        {
            const uint32_t q6_u = (uint32_t)(((vl >> 4) & 0x0F0F0F0F) | (vh & 0x30303030));
            const uint32_t q6_m = (~q6_u) & 0x20202020u;
            const int      q6_s = (int)((q6_u & 0x1F1F1F1Fu) | q6_m | (q6_m << 1) | (q6_m << 2));
            sa1   = ggml_cuda_dp4a(q6_s, get_int_b4(ya1.qs, qs_idx + j), sa1);
            sb1   = ggml_cuda_dp4a(q6_s, get_int_b4(yb1.qs, qs_idx + j), sb1);
            sc1_i = ggml_cuda_dp4a(q6_s, get_int_b4(yc1.qs, qs_idx + j), sc1_i);
        }
    }
#endif

    const int sc0 = bq6_K->scales[scale_offset];
    const int sc1 = bq6_K->scales[scale_offset + 4];
    const float d = __half2float(bq6_K->d);
    acc0 += d * (__low2float(ya0.ds) * (float)(sa0   * sc0) + __low2float(ya1.ds) * (float)(sa1   * sc1));
    acc1 += d * (__low2float(yb0.ds) * (float)(sb0   * sc0) + __low2float(yb1.ds) * (float)(sb1   * sc1));
    acc2 += d * (__low2float(yc0.ds) * (float)(sc0_i * sc0) + __low2float(yc1.ds) * (float)(sc1_i * sc1));
}

// Standalone gfx900 wave64 Q6_K MoE fused down-projection + weighted reduction with exact expert dedup (K=512, n_tokens=2).
// 2 rows per wave64 (32 lanes/row covers both Q6_K blocks with 0 idle lanes), 0 LDS, 0 atomics.

template <int nwarps_y, int min_waves_eu>
__launch_bounds__(64 * nwarps_y, min_waves_eu)
static __global__ void mul_mat_vec_q6_K_moe_down_fused_k512_n1_soa_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t n_expert_used,
        const uint32_t nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y) {
    const int lane     = threadIdx.x;
    const int sub_id   = lane >> 5;
    const int sub_lane = lane & 31;
    const uint32_t row = (blockIdx.x * nwarps_y + threadIdx.y) * 2 + sub_id;
    if (row >= nrows_x) {
        return;
    }

    const int kbx = sub_lane >> 4;
    const int kqs = 2 * (sub_lane & 15);
    const int kby = kbx * (QK_K / QK8_1);

    const int bq8_offset   = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((kqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_base      = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 4));
    const int qs_idx       = kqs % QI8_1;

    const uint32_t blk_soa   = row * stride_row_x + (uint32_t) kbx;
    const uint32_t x_blk_off = stride_channel_x * 208u + (blk_soa << 1);
    const uint32_t x_ql_off  = (blk_soa << 7) + (uint32_t) (kqs << 2);
    const uint32_t x_qh_off  = (stride_channel_x << 7) + (blk_soa << 6) + (uint32_t) (qh_base << 2);
    const uint32_t x_sc_off  = stride_channel_x * 192u + (blk_soa << 4) + (uint32_t) scale_offset;
    const uint32_t y_ds_off  = (uint32_t) ((kby + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
    const uint32_t y_qs_off  = (uint32_t) ((kby + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, qs) + qs_idx * 4);

    const size_t exp_stride_bytes = (size_t) stride_channel_x * sizeof(block_q6_K);
    float acc0 = 0.0f;

#pragma unroll 1
    for (uint32_t e0 = 0; e0 < n_expert_used; ++e0) {
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids[e0]);
        if (expert_id < 0) {
            continue;
        }
        float w0 = weights[e0];
        if (expert_scale != nullptr) {
            w0 *= expert_scale[e0];
        }
        const uint32_t ey0 = (nchannels_y == 1) ? 0u : e0;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e0  = (const char *) (vy + (size_t) ey0 * stride_channel_y);
        acc0 += w0 * q6k_dot_x1_saddr<true>(vx_exp, vy_e0, x_blk_off, x_ql_off, x_qh_off, x_sc_off, y_qs_off, y_ds_off, vh_shift);
    }

    acc0 = warp_reduce_sum<32, true>(acc0);
    if (sub_lane == 0) {
        dst[row] = acc0;
    }
}

template <int nwarps_y, int min_waves_eu, bool is_soa = false>
__launch_bounds__(64 * nwarps_y, min_waves_eu)
static __global__ void mul_mat_vec_q6_K_moe_down_fused_k512_n2_dedup_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t n_expert_used,
        const uint32_t nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t ids_stride) {
    const int lane     = threadIdx.x;
    const int sub_id   = lane >> 5;       // 0 or 1 -> 2 rows per wave64
    const int sub_lane = lane & 31;       // 0..31 -> covers both Q6_K blocks (K=512)
    const uint32_t row = (blockIdx.x * nwarps_y + threadIdx.y) * 2 + sub_id;
    if (row >= nrows_x) {
        return;
    }

    const int kbx = sub_lane >> 4;        // 0 or 1
    const int kqs = 2 * (sub_lane & 15);
    const int kby = kbx * (QK_K / QK8_1);

    const int bq8_offset   = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((kqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_base      = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 4));
    const int qs_idx       = kqs % QI8_1;

    // Loop-invariant 32-bit byte offsets within each expert slice (SADDR mode)
    const uint32_t blk_soa   = (uint32_t) row * stride_row_x + (uint32_t) kbx;
    const uint32_t x_blk_off = is_soa ? (stride_channel_x * 208u + (blk_soa << 1))                         : (blk_soa * (uint32_t) sizeof(block_q6_K));
    const uint32_t x_ql_off  = is_soa ? ((blk_soa << 7) + (uint32_t) (kqs << 2))                           : (x_blk_off + (uint32_t) (kqs * 4));
    const uint32_t x_qh_off  = is_soa ? ((stride_channel_x << 7) + (blk_soa << 6) + (uint32_t) (qh_base << 2)) : (x_blk_off + (uint32_t) (qh_base * 4));
    const uint32_t x_sc_off  = is_soa ? (stride_channel_x * 192u + (blk_soa << 4) + (uint32_t) scale_offset)   : (x_blk_off + (uint32_t) scale_offset);
    const uint32_t y_ds_off  = (uint32_t) ((kby + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
    const uint32_t y_qs_off  = (uint32_t) ((kby + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, qs) + qs_idx * 4);

    const int32_t * ids0 = ids;
    const int32_t * ids1 = ids + ids_stride;
    const size_t exp_stride_bytes = (size_t) stride_channel_x * sizeof(block_q6_K);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint32_t matched1 = 0u;

#pragma unroll 1
    for (uint32_t e0 = 0; e0 < n_expert_used; ++e0) {
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids0[e0]);
        if (expert_id < 0) {
            continue;
        }
        int match_e1 = -1;
        for (uint32_t c = 0; c < n_expert_used; ++c) {
            if (__builtin_amdgcn_readfirstlane(ids1[c]) == expert_id) {
                match_e1 = (int) c;
                break;
            }
        }
        float w0 = weights[e0];
        if (expert_scale != nullptr) {
            w0 *= expert_scale[e0];
        }
        const uint32_t ey0 = (nchannels_y == 1) ? 0u : e0;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e0  = (const char *) (vy + (size_t) ey0 * stride_channel_y);

        if (match_e1 >= 0) {
            matched1 |= (1u << match_e1);
            float w1 = weights[n_expert_used + (uint32_t) match_e1];
            if (expert_scale != nullptr) {
                w1 *= expert_scale[n_expert_used + (uint32_t) match_e1];
            }
            const uint32_t ey1 = (nchannels_y == 1) ? 0u : (uint32_t) match_e1;
            const char * vy_e1 = (const char *) (vy + (size_t) stride_col_y + (size_t) ey1 * stride_channel_y);
            float d0 = 0.0f, d1 = 0.0f;
            q6k_dot_x2_saddr<is_soa>(vx_exp, vy_e0, vy_e1, x_blk_off, x_ql_off, x_qh_off, x_sc_off, y_qs_off, y_ds_off, vh_shift, d0, d1);
            acc0 += w0 * d0;
            acc1 += w1 * d1;
        } else {
            acc0 += w0 * q6k_dot_x1_saddr<is_soa>(vx_exp, vy_e0, x_blk_off, x_ql_off, x_qh_off, x_sc_off, y_qs_off, y_ds_off, vh_shift);
        }
    }

#pragma unroll 1
    for (uint32_t e1 = 0; e1 < n_expert_used; ++e1) {
        if (matched1 & (1u << e1)) {
            continue;
        }
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids1[e1]);
        if (expert_id < 0) {
            continue;
        }
        float w1 = weights[n_expert_used + e1];
        if (expert_scale != nullptr) {
            w1 *= expert_scale[n_expert_used + e1];
        }
        const uint32_t ey1 = (nchannels_y == 1) ? 0u : e1;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e1  = (const char *) (vy + (size_t) stride_col_y + (size_t) ey1 * stride_channel_y);
        acc1 += w1 * q6k_dot_x1_saddr<is_soa>(vx_exp, vy_e1, x_blk_off, x_ql_off, x_qh_off, x_sc_off, y_qs_off, y_ds_off, vh_shift);
    }

    float acc_pair[2] = { acc0, acc1 };
    warp_reduce_sum_interleaved<32, 2>(acc_pair);
    acc0 = acc_pair[0];
    acc1 = acc_pair[1];
    if (sub_lane == 0) {
        dst[row]                    = acc0;
        dst[(size_t) nrows_x + row] = acc1;
    }
}

// Standalone gfx900 wave64 Q6_K MoE fused down-projection + weighted reduction for n_tokens=3..4.
// Launches gdims.y = 2 parallel token-pair slices: blockIdx.y==0 -> tokens (0,1), blockIdx.y==1 -> tokens (2,3) or (2).
// Gives 2x CU wavefront saturation (512 blocks = 2048 waves vs 256 blocks), 36 VGPR (7 waves/EU), 0 LDS, 0 spills,
// AND full intra-slot expert deduplication (in -np 2 MTP1, tokens 0&1 belong to slot 0 and tokens 2&3 to slot 1!).
template <int NT, int nwarps_y, int min_waves_eu, bool is_soa = false>
__launch_bounds__(64 * nwarps_y, min_waves_eu)
static __global__ void mul_mat_vec_q6_K_moe_down_fused_k512_n34_pair_dedup_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        float * __restrict__ dst,
        const uint32_t nrows_x,
        const uint32_t n_expert_used,
        const uint32_t nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t ids_stride) {
    const int lane     = threadIdx.x;
    const int sub_id   = lane >> 5;       // 0 or 1 -> 2 rows per wave64
    const int sub_lane = lane & 31;       // 0..31 -> covers both Q6_K blocks (K=512)
    const uint32_t row = (blockIdx.x * nwarps_y + threadIdx.y) * 2u + (uint32_t) sub_id;
    if (row >= nrows_x) {
        return;
    }

    const uint32_t t_base = blockIdx.y * 2u;
    const bool has_second = (t_base + 1u) < (uint32_t) NT;

    const int kbx = sub_lane >> 4;
    const int kqs = 2 * (sub_lane & 15);
    const int kby = kbx * (QK_K / QK8_1);

    const int bq8_offset   = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift     = 2 * ((kqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_base      = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 4));
    const int qs_idx       = kqs % QI8_1;

    const uint32_t blk_soa   = (uint32_t) row * stride_row_x + (uint32_t) kbx;
    const uint32_t x_blk_off = is_soa ? (stride_channel_x * 208u + (blk_soa << 1))                         : (blk_soa * (uint32_t) sizeof(block_q6_K));
    const uint32_t x_ql_off  = is_soa ? ((blk_soa << 7) + (uint32_t) (kqs << 2))                           : (x_blk_off + (uint32_t) (kqs * 4));
    const uint32_t x_qh_off  = is_soa ? ((stride_channel_x << 7) + (blk_soa << 6) + (uint32_t) (qh_base << 2)) : (x_blk_off + (uint32_t) (qh_base * 4));
    const uint32_t x_sc_off  = is_soa ? (stride_channel_x * 192u + (blk_soa << 4) + (uint32_t) scale_offset)   : (x_blk_off + (uint32_t) scale_offset);
    const uint32_t y_ds_off  = (uint32_t) ((kby + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
    const uint32_t y_qs_off  = (uint32_t) ((kby + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, qs) + qs_idx * 4);

    const int32_t * ids0 = ids + (size_t) t_base * ids_stride;
    const block_q8_1 * vy0_base = vy + (size_t) t_base * stride_col_y;
    const size_t w0_base = (size_t) t_base * n_expert_used;
    const size_t exp_stride_bytes = (size_t) stride_channel_x * sizeof(block_q6_K);

    if (!has_second) {
        float acc0 = 0.0f;
#pragma unroll 1
        for (uint32_t e0 = 0; e0 < n_expert_used; ++e0) {
            const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids0[e0]);
            if (expert_id < 0) continue;
            float w0 = weights[w0_base + e0];
            if (expert_scale != nullptr) w0 *= expert_scale[w0_base + e0];
            const uint32_t ey0 = (nchannels_y == 1) ? 0u : e0;
            const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
            const char * vy_e0  = (const char *) (vy0_base + (size_t) ey0 * stride_channel_y);
            acc0 += w0 * q6k_dot_x1_saddr<is_soa>(vx_exp, vy_e0, x_blk_off, x_ql_off, x_qh_off, x_sc_off, y_qs_off, y_ds_off, vh_shift);
        }
        acc0 = warp_reduce_sum<32, true>(acc0);
        if (sub_lane == 0) {
            dst[(size_t) t_base * nrows_x + row] = acc0;
        }
        return;
    }

    const int32_t * ids1 = ids0 + ids_stride;
    const block_q8_1 * vy1_base = vy0_base + stride_col_y;
    const size_t w1_base = w0_base + n_expert_used;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint32_t matched1 = 0u;

#pragma unroll 1
    for (uint32_t e0 = 0; e0 < n_expert_used; ++e0) {
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids0[e0]);
        if (expert_id < 0) continue;
        int match_e1 = -1;
        for (uint32_t c = 0; c < n_expert_used; ++c) {
            if (__builtin_amdgcn_readfirstlane(ids1[c]) == expert_id) {
                match_e1 = (int) c;
                break;
            }
        }
        float w0 = weights[w0_base + e0];
        if (expert_scale != nullptr) w0 *= expert_scale[w0_base + e0];
        const uint32_t ey0 = (nchannels_y == 1) ? 0u : e0;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e0  = (const char *) (vy0_base + (size_t) ey0 * stride_channel_y);

        if (match_e1 >= 0) {
            matched1 |= (1u << match_e1);
            float w1 = weights[w1_base + (uint32_t) match_e1];
            if (expert_scale != nullptr) w1 *= expert_scale[w1_base + (uint32_t) match_e1];
            const uint32_t ey1 = (nchannels_y == 1) ? 0u : (uint32_t) match_e1;
            const char * vy_e1 = (const char *) (vy1_base + (size_t) ey1 * stride_channel_y);
            float d0 = 0.0f, d1 = 0.0f;
            q6k_dot_x2_saddr<is_soa>(vx_exp, vy_e0, vy_e1, x_blk_off, x_ql_off, x_qh_off, x_sc_off, y_qs_off, y_ds_off, vh_shift, d0, d1);
            acc0 += w0 * d0;
            acc1 += w1 * d1;
        } else {
            acc0 += w0 * q6k_dot_x1_saddr<is_soa>(vx_exp, vy_e0, x_blk_off, x_ql_off, x_qh_off, x_sc_off, y_qs_off, y_ds_off, vh_shift);
        }
    }

#pragma unroll 1
    for (uint32_t e1 = 0; e1 < n_expert_used; ++e1) {
        if (matched1 & (1u << e1)) continue;
        const int32_t expert_id = __builtin_amdgcn_readfirstlane(ids1[e1]);
        if (expert_id < 0) continue;
        float w1 = weights[w1_base + e1];
        if (expert_scale != nullptr) w1 *= expert_scale[w1_base + e1];
        const uint32_t ey1 = (nchannels_y == 1) ? 0u : e1;
        const char * vx_exp = (const char *) vx + (size_t) expert_id * exp_stride_bytes;
        const char * vy_e1  = (const char *) (vy1_base + (size_t) ey1 * stride_channel_y);
        acc1 += w1 * q6k_dot_x1_saddr<is_soa>(vx_exp, vy_e1, x_blk_off, x_ql_off, x_qh_off, x_sc_off, y_qs_off, y_ds_off, vh_shift);
    }

    float acc_pair[2] = { acc0, acc1 };
    warp_reduce_sum_interleaved<32, 2>(acc_pair);
    if (sub_lane == 0) {
        dst[(size_t) t_base       * nrows_x + row] = acc_pair[0];
        dst[(size_t) (t_base + 1) * nrows_x + row] = acc_pair[1];
    }
}

bool ggml_hip_launch_q6_K_moe_down_fused_k512_dedup(
        const void * vx,
        const void * vy,
        const int32_t * ids,
        const float * expert_scale,
        const float * weights,
        float * dst,
        const uint32_t nrows_x,
        const uint32_t n_expert_used,
        const uint32_t n_tokens,
        const uint32_t nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t ids_stride,
        cudaStream_t stream) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_MOE_Q6K_DOWN_DEDUP");
        return !(env != nullptr && atoi(env) == 0);
    }();
    const bool is_soa = ggml_hip_is_q6k_soa(vx);
    if ((!enabled && !is_soa) || n_tokens < 1 || n_tokens > 4 || (!is_soa && n_tokens < 2) || n_expert_used > 32 ||
            (uint64_t) nrows_x * stride_row_x * sizeof(block_q6_K) >= (1ULL << 32)) {
        return false;
    }

    constexpr int nwarps_y = 4;
    const dim3 bdims(64, nwarps_y, 1);
    const dim3 gdims((nrows_x + 2 * nwarps_y - 1) / (2 * nwarps_y), 1, 1);

    if (is_soa) {
        if (n_tokens == 1) {
            mul_mat_vec_q6_K_moe_down_fused_k512_n1_soa_wave64<nwarps_y, 5><<<gdims, bdims, 0, stream>>>(
                vx, (const block_q8_1 *) vy, ids, expert_scale, weights, dst,
                nrows_x, n_expert_used, nchannels_y,
                stride_row_x, stride_channel_x, stride_channel_y);
        } else if (n_tokens == 2) {
            mul_mat_vec_q6_K_moe_down_fused_k512_n2_dedup_wave64<nwarps_y, 5, true><<<gdims, bdims, 0, stream>>>(
                vx, (const block_q8_1 *) vy, ids, expert_scale, weights, dst,
                nrows_x, n_expert_used, nchannels_y,
                stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride);
        } else {
            const dim3 gdims_p((nrows_x + 2 * nwarps_y - 1) / (2 * nwarps_y), 2, 1);
            if (n_tokens == 3) {
                mul_mat_vec_q6_K_moe_down_fused_k512_n34_pair_dedup_wave64<3, nwarps_y, 5, true><<<gdims_p, bdims, 0, stream>>>(
                    vx, (const block_q8_1 *) vy, ids, expert_scale, weights, dst,
                    nrows_x, n_expert_used, nchannels_y,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride);
            } else {
                mul_mat_vec_q6_K_moe_down_fused_k512_n34_pair_dedup_wave64<4, nwarps_y, 5, true><<<gdims_p, bdims, 0, stream>>>(
                    vx, (const block_q8_1 *) vy, ids, expert_scale, weights, dst,
                    nrows_x, n_expert_used, nchannels_y,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride);
            }
        }
    } else {
        if (n_tokens == 2) {
            mul_mat_vec_q6_K_moe_down_fused_k512_n2_dedup_wave64<nwarps_y, 5, false><<<gdims, bdims, 0, stream>>>(
                vx, (const block_q8_1 *) vy, ids, expert_scale, weights, dst,
                nrows_x, n_expert_used, nchannels_y,
                stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride);
        } else {
            const dim3 gdims_p((nrows_x + 2 * nwarps_y - 1) / (2 * nwarps_y), 2, 1);
            if (n_tokens == 3) {
                mul_mat_vec_q6_K_moe_down_fused_k512_n34_pair_dedup_wave64<3, nwarps_y, 5, false><<<gdims_p, bdims, 0, stream>>>(
                    vx, (const block_q8_1 *) vy, ids, expert_scale, weights, dst,
                    nrows_x, n_expert_used, nchannels_y,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride);
            } else {
                mul_mat_vec_q6_K_moe_down_fused_k512_n34_pair_dedup_wave64<4, nwarps_y, 5, false><<<gdims_p, bdims, 0, stream>>>(
                    vx, (const block_q8_1 *) vy, ids, expert_scale, weights, dst,
                    nrows_x, n_expert_used, nchannels_y,
                    stride_row_x, stride_channel_x, stride_channel_y, stride_col_y, ids_stride);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <int nwarps_y>
static __global__ void mul_mat_vec_q6_K_moe_unfused_soa_wave64(
        const void * __restrict__ vx,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint3 nchannels_y,
        const uint32_t stride_row_x,
        const uint32_t stride_channel_x,
        const uint32_t stride_channel_y,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_dst,
        const uint32_t stride_col_dst,
        const uint32_t ids_stride) {
    const uint32_t row = (uint32_t) __builtin_amdgcn_readfirstlane((int) (blockIdx.x * nwarps_y + threadIdx.y));
    if (row >= nrows_x) {
        return;
    }
    const uint32_t channel_dst = blockIdx.y;
    const uint32_t token       = blockIdx.z;
    const int      lane        = threadIdx.x;
    const int32_t  expert_id   = __builtin_amdgcn_readfirstlane(ids[(size_t) token * ids_stride + channel_dst]);
    if (expert_id < 0) {
        if (lane == 0) {
            dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = 0.0f;
        }
        return;
    }

    const int kbx_start        = lane >> 4;
    const int kqs              = 2 * (lane & 15);
    const int blocks_per_row_x = (int) (ncols_x / QK_K);
    const int bq8_offset       = 2 * QR6_K * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset     = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift         = 2 * ((kqs % (QI6_K / 2)) / (QI6_K / 4));
    const int qh_base          = (QI6_K / 4) * (kqs / (QI6_K / 2)) + (kqs % (QI6_K / 4));
    const int qs_idx           = kqs % QI8_1;

    const char * vx_exp = reinterpret_cast<const char *>(vx) + (size_t) expert_id * stride_channel_x * sizeof(block_q6_K);
    const uint32_t cy0  = fastmodulo(channel_dst, nchannels_y);
    const char * ye0    = reinterpret_cast<const char *>(vy + (size_t) token * stride_col_y + (size_t) cy0 * stride_channel_y);

    float sum = 0.0f;
#pragma unroll 1
    for (int kbx = kbx_start; kbx < blocks_per_row_x; kbx += 4) {
        const uint32_t blk_soa = row * stride_row_x + (uint32_t) kbx;
        const uint32_t xb  = stride_channel_x * 208u + (blk_soa << 1);
        const uint32_t xql = (blk_soa << 7) + (uint32_t) (kqs << 2);
        const uint32_t xqh = (stride_channel_x << 7) + (blk_soa << 6) + (uint32_t) (qh_base << 2);
        const uint32_t xsc = stride_channel_x * 192u + (blk_soa << 4) + (uint32_t) scale_offset;
        const uint32_t yds = (uint32_t) ((kbx * (QK_K / QK8_1) + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, ds));
        const uint32_t yqs = (uint32_t) ((kbx * (QK_K / QK8_1) + bq8_offset) * (int) sizeof(block_q8_1) + (int) offsetof(block_q8_1, qs) + qs_idx * 4);
        sum += q6k_dot_x1_saddr<true>(vx_exp, ye0, xb, xql, xqh, xsc, yqs, yds, vh_shift);
    }
    sum = warp_reduce_sum<64, true>(sum);
    if (lane == 0) {
        dst[(size_t) token * stride_col_dst + (size_t) channel_dst * stride_channel_dst + row] = sum;
    }
}

bool ggml_hip_launch_q6_K_moe_unfused_soa(
        const void * vx, const void * vy, const int32_t * ids, float * dst,
        uint32_t ncols_x, uint32_t nrows_x, uint3 nchannels_y, uint32_t nchannels_dst, uint32_t ncols_dst,
        uint32_t stride_row_x, uint32_t stride_channel_x, uint32_t stride_channel_y, uint32_t stride_col_y,
        uint32_t stride_channel_dst, uint32_t stride_col_dst, uint32_t ids_stride, cudaStream_t stream) {
    if (!ggml_hip_is_q6k_soa(vx)) {
        return false;
    }
    constexpr int nwarps_y = 4;
    const dim3 bdims(64, nwarps_y, 1);
    const dim3 gdims((nrows_x + nwarps_y - 1) / nwarps_y, nchannels_dst, ncols_dst);
    mul_mat_vec_q6_K_moe_unfused_soa_wave64<nwarps_y><<<gdims, bdims, 0, stream>>>(
        vx, (const block_q8_1 *) vy, ids, dst,
        ncols_x, nrows_x, nchannels_y,
        stride_row_x, stride_channel_x, stride_channel_y, stride_col_y,
        stride_channel_dst, stride_col_dst, ids_stride);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // GGML_USE_HIP
