#pragma once

#include "ggml.h"
#include "common.cuh"

#if defined(GGML_USE_HIP)

#include <cstddef>
#include <cstdint>

// Per-expert 4-plane SoA layout for 3D Q6_K MoE tensors [K, M, n_experts]:
// Within each expert slice of n_blks_exp = (K / QK_K) * M blocks (same total bytes = n_blks_exp * 210):
//   Plane 0 (ql):     offset 0,                n_blks_exp * 128 B  (64B-aligned, block b at b << 7)
//   Plane 1 (qh):     offset n_blks_exp * 128, n_blks_exp *  64 B  (64B-aligned, block b at b << 6)
//   Plane 2 (scales): offset n_blks_exp * 192, n_blks_exp *  16 B  (64B-aligned, block b at b << 4)
//   Plane 3 (d):      offset n_blks_exp * 208, n_blks_exp *   2 B  (64B-aligned, block b at b << 1)
// Zero extra permanent VRAM; disable at runtime with GGML_HIP_Q6K_SOA=0.

bool ggml_hip_q6k_soa_enabled();
bool ggml_hip_is_q6k_soa(const void * ptr);
void ggml_hip_maybe_repack_q6k_soa(int device, const ggml_tensor * tensor, size_t offset, size_t size, cudaStream_t stream);
void ggml_hip_q6k_soa_unregister_range(const void * base, size_t size);
bool ggml_hip_q6k_soa_unpack_to_host(int device, const ggml_tensor * tensor, void * dst_host, size_t offset, size_t size, cudaStream_t stream, bool sync);

#endif // GGML_USE_HIP
