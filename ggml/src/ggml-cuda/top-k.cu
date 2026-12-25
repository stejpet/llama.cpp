#include <unordered_map>
#include <mutex>
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

#if defined(GGML_USE_HIP)
static bool ggml_hip_topk_radix_fast_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_HIP_TOPK_RADIX_FAST");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

__launch_bounds__(256, 4)
static __global__ void top_k_radix_select_par_wave64(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 256;
    const int row     = blockIdx.x;
    const int tid     = threadIdx.x; // 0..255 (4 wave64s)
    const int wid     = tid >> 6;
    const int lane    = tid & 63;
    const int rev_bin = (NBINS - 1) - tid;

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + rev_bin];
    }

    int scan = count;
#pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const int o = __shfl_up(scan, off, 64);
        if (lane >= off) {
            scan += o;
        }
    }
    __shared__ int wsum[4];
    if (lane == 63) {
        wsum[wid] = scan;
    }
    __syncthreads();

    const int woff = (wid > 0 ? wsum[0] : 0) + (wid > 1 ? wsum[1] : 0) + (wid > 2 ? wsum[2] : 0);
    const int inc  = scan + woff;
    const int exc  = inc - count;

    top_k_radix_state state = states[row];
    if (exc < state.rank && (state.rank <= inc || rev_bin == 0)) {
        state.rank        -= exc;
        state.prefix      |= (uint32_t) rev_bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

// Single-launch 4-pass radix-256 top-k for decode / moderate ncols (<= 4096, nrows <= 64):
// replaces 10 launches (init + 4*hist + 4*select + gather) and global histogram traffic with 1 launch.
__launch_bounds__(256, 4)
static __global__ void top_k_radix_single_block_wave64(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;
    const float * row_src = src + (size_t) row * ncols;
    int *         row_dst = dst + (size_t) row * k;

    __shared__ int      hist[256];
    __shared__ int      wsum[4];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_rank;
    __shared__ int      s_greater_cnt;
    __shared__ int      s_tie_cnt;

    if (tid == 0) {
        s_prefix      = 0;
        s_mask        = 0;
        s_rank        = k;
        s_greater_cnt = 0;
        s_tie_cnt     = 0;
    }
    __syncthreads();

#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();

        const uint32_t pfx  = s_prefix;
        const uint32_t mask = s_mask;
        for (int col = tid; col < ncols; col += 256) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & mask) == pfx) {
                atomicAdd(&hist[(key >> shift) & 255u], 1);
            }
        }
        __syncthreads();

        const int rev_bin = 255 - tid;
        const int c       = hist[rev_bin];
        int scan = c;
#pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            const int o = __shfl_up(scan, off, 64);
            if (lane >= off) {
                scan += o;
            }
        }
        if (lane == 63) {
            wsum[wid] = scan;
        }
        __syncthreads();

        const int woff = (wid > 0 ? wsum[0] : 0) + (wid > 1 ? wsum[1] : 0) + (wid > 2 ? wsum[2] : 0);
        const int inc  = scan + woff;
        const int exc  = inc - c;
        const int rk   = s_rank;
        if (exc < rk && (rk <= inc || rev_bin == 0)) {
            s_prefix = pfx  | ((uint32_t) rev_bin << shift);
            s_mask   = mask | (255u << shift);
            s_rank   = rk - exc;
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int rem_rank       = s_rank;
    const int tie_base       = k - rem_rank;
    for (int base = 0; base < ncols; base += 256) {
        const int      col   = base + tid;
        const bool     in_b  = col < ncols;
        const uint32_t key   = in_b ? top_k_float_to_ordered(row_src[col]) : 0u;
        const bool     is_gt = in_b && (key > threshold);
        const bool     is_eq = in_b && (key == threshold);

        const uint64_t gt_mask = __ballot(is_gt);
        const int      gt_cnt  = __popcll(gt_mask);
        int gt_base = 0;
        if (lane == 0 && gt_cnt > 0) {
            gt_base = atomicAdd(&s_greater_cnt, gt_cnt);
        }
        gt_base = __shfl(gt_base, 0, 64);
        if (is_gt) {
            const int pos = gt_base + __popcll(gt_mask & ((1ULL << lane) - 1));
            row_dst[pos] = col;
        }

        const uint64_t eq_mask = __ballot(is_eq);
        const int      eq_cnt  = __popcll(eq_mask);
        if (lane == 0) {
            wsum[wid] = eq_cnt;
        }
        __syncthreads();
        const int cur_t  = s_tie_cnt;
        const int w_eq   = (wid > 0 ? wsum[0] : 0) + (wid > 1 ? wsum[1] : 0) + (wid > 2 ? wsum[2] : 0);
        const int tot_eq = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        if (is_eq) {
            const int tpos = cur_t + w_eq + __popcll(eq_mask & ((1ULL << lane) - 1));
            if (tpos < rem_rank) {
                row_dst[tie_base + tpos] = col;
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_tie_cnt = cur_t + tot_eq;
        }
        __syncthreads();
    }
}
#endif

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

#if defined(GGML_USE_HIP)
static bool ggml_hip_topk_radix_fused_row_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("GGML_HIP_TOPK_RADIX_FUSED_ROW");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

// Single-launch 1-block-per-row 4-pass radix-256 top-k for prefill (nrows >= 32, arbitrary ncols).
// Eliminates 9 extra launches + 31 MB global histogram traffic, uses 1 KiB LDS (4 WGs/CU),
// exact hist[bin] == rank early exit (skips Passes 2-3 when k-th boundary is unique), and 0 global atomics.
__launch_bounds__(256, 4)
static __global__ void top_k_radix_fused_row_wave64(
        const float * __restrict__ src,
        int         * __restrict__ dst,
        const int ncols,
        const int k) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 63;
    const int warp = tid >> 6;

    const float * __restrict__ row_src = src + (size_t) row * (size_t) ncols;
    int         * __restrict__ row_dst = dst + (size_t) row * (size_t) k;

    __shared__ int      hist[256];
    __shared__ int      s_warp[4];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int      s_rank;
    __shared__ int      s_done;
    __shared__ int      s_gt_cnt;

    uint32_t prefix      = 0u;
    uint32_t prefix_mask = 0u;
    int      rank        = k;
    int      done        = 0;

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();

        int col = tid;
        for (; col + 3 * 256 < ncols; col += 4 * 256) {
            const uint32_t k0 = top_k_float_to_ordered(row_src[col + 0 * 256]);
            const uint32_t k1 = top_k_float_to_ordered(row_src[col + 1 * 256]);
            const uint32_t k2 = top_k_float_to_ordered(row_src[col + 2 * 256]);
            const uint32_t k3 = top_k_float_to_ordered(row_src[col + 3 * 256]);
            if (shift == 24) {
                atomicAdd(&hist[(k0 >> 24) & 255u], 1);
                atomicAdd(&hist[(k1 >> 24) & 255u], 1);
                atomicAdd(&hist[(k2 >> 24) & 255u], 1);
                atomicAdd(&hist[(k3 >> 24) & 255u], 1);
            } else {
                if ((k0 & prefix_mask) == prefix) atomicAdd(&hist[(k0 >> shift) & 255u], 1);
                if ((k1 & prefix_mask) == prefix) atomicAdd(&hist[(k1 >> shift) & 255u], 1);
                if ((k2 & prefix_mask) == prefix) atomicAdd(&hist[(k2 >> shift) & 255u], 1);
                if ((k3 & prefix_mask) == prefix) atomicAdd(&hist[(k3 >> shift) & 255u], 1);
            }
        }
        for (; col < ncols; col += 256) {
            const uint32_t ky = top_k_float_to_ordered(row_src[col]);
            if (shift == 24 || (ky & prefix_mask) == prefix) {
                atomicAdd(&hist[(ky >> shift) & 255u], 1);
            }
        }
        __syncthreads();

        // Parallel 4-wave64 reverse inclusive prefix sum over hist[255..0]
        const int rbin = 255 - tid;
        const int c = hist[rbin];
        int v = c;
#pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            const int up = __shfl_up(v, off, 64);
            if (lane >= off) v += up;
        }
        if (lane == 63) s_warp[warp] = v;
        __syncthreads();
        int w_pre = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp) w_pre += s_warp[w];
        }
        const int incl = v + w_pre;
        const int excl = incl - c;
        if (excl < rank && incl >= rank) {
            const int new_rank = rank - excl;
            s_rank   = new_rank;
            s_prefix = prefix | ((uint32_t) rbin << shift);
            s_mask   = prefix_mask | (0xFFu << shift);
            s_done   = (c == new_rank) ? 1 : 0;
        }
        __syncthreads();
        prefix      = s_prefix;
        prefix_mask = s_mask;
        rank        = s_rank;
        done        = s_done;
        if (done) break;
    }

    if (tid == 0) s_gt_cnt = 0;
    __syncthreads();

    int tie_pos = 0;
    for (int tile = 0; tile < ncols; tile += 256) {
        const int col = tile + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (col < ncols) {
            const uint32_t ky = top_k_float_to_ordered(row_src[col]);
            if (done) {
                is_gt = ((ky & prefix_mask) >= prefix);
            } else {
                is_gt = (ky > prefix);
                is_eq = (ky == prefix);
            }
        }

        // Emit greater elements with 1 LDS atomic per wave64
        const uint64_t gt_ballot = __ballot(is_gt);
        const int w_gt = __popcll(gt_ballot);
        int w_base = 0;
        if (lane == 0 && w_gt > 0) {
            w_base = atomicAdd(&s_gt_cnt, w_gt);
        }
        w_base = __shfl(w_base, 0, 64);
        if (is_gt) {
            const int off = __popcll(gt_ballot & ((1ULL << lane) - 1ULL));
            row_dst[w_base + off] = col;
        }

        // Emit ties in strictly ascending column order (only when !done and tie_pos < rank)
        if (!done && tie_pos < rank) {
            const uint64_t eq_ballot = __ballot(is_eq);
            if (lane == 0) s_warp[warp] = __popcll(eq_ballot);
            __syncthreads();
            int before = 0;
            int tot    = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < warp) before += s_warp[w];
                tot += s_warp[w];
            }
            if (is_eq) {
                const int tp = tie_pos + before + __popcll(eq_ballot & ((1ULL << lane) - 1ULL));
                if (tp < rank) {
                    row_dst[k - rank + tp] = col;
                }
            }
            tie_pos += tot;
            __syncthreads();
        }
    }
}
#endif

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
#if defined(GGML_USE_HIP)
    const int dev_warp = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (ggml_hip_topk_radix_fast_enabled() && dev_warp == 64 &&
            ncols > 0 && k >= 1 && k <= ncols && ncols <= 4096 && nrows <= 16) {
        top_k_radix_single_block_wave64<<<(int) nrows, 256, 0, stream>>>(src, dst, ncols, k);
        return;
    }
    if (ggml_hip_topk_radix_fused_row_enabled() && dev_warp == 64 &&
            ncols > 0 && k >= 1 && k <= ncols && nrows >= 32 && nrows <= INT_MAX) {
        top_k_radix_fused_row_wave64<<<(int) nrows, 256, 0, stream>>>(src, dst, ncols, k);
        return;
    }
#endif
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
#if defined(GGML_USE_HIP)
            if (ggml_hip_topk_radix_fast_enabled() && dev_warp == 64 && iter_nrows <= 16) {
                top_k_radix_select_par_wave64<<<iter_nrows, 256, 0, stream>>>(histograms, states, blocks_per_row, shift);
            } else
#endif
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}


// ============================================================================
// Fast exact wave64/warp GPU Top-K for large vocab & small k (k <= 64)
// - k == 1: 2-kernel wave64 argmax (~8 us total)
// - 2 <= k <= 64: 256-block max -> 256-elem bitonic threshold tau ->
//   coalesced threshold gather (<= 512 cands) -> 512-elem bitonic sort (~20-25 us!)
// - Exact tie-breaking: larger value wins; on ties, smaller index wins
// - Propagates NaN (or candidate overflow > 512) to out_vals[row*k] for exact CPU fallback
// ============================================================================
static constexpr int TOPK_FAST_MAX_K      = 64;
static constexpr int TOPK_ARGMAX_BLOCKS   = 64;
static constexpr int TOPK_ARGMAX_THREADS  = 256;
static constexpr int TOPK_BM_BLOCKS       = 256;
static constexpr int TOPK_BM_THREADS      = 256;
static constexpr int TOPK_GATHER_BLOCKS   = 64;
static constexpr int TOPK_GATHER_THREADS  = 256;
static constexpr int TOPK_MAX_CANDS       = 512;

__device__ __forceinline__ bool topk_pair_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void topk_warp_argmax(float & v, int & idx) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
#if defined(GGML_USE_HIP)
        float ov = __shfl_xor(v, offset, WARP_SIZE);
        int   oi = __shfl_xor(idx, offset, WARP_SIZE);
#else
        float ov = __shfl_xor_sync(0xffffffff, v, offset, WARP_SIZE);
        int   oi = __shfl_xor_sync(0xffffffff, idx, offset, WARP_SIZE);
#endif
        if (topk_pair_better(ov, oi, v, idx)) {
            v   = ov;
            idx = oi;
        }
    }
}

// ---------- Case 1: k == 1 (exact argmax in 2 tiny kernels) ----------
__global__ void k_topk1_pass1(
        const float * __restrict__ src,
        float * __restrict__       tmp_vals,
        int32_t * __restrict__     tmp_ids,
        const int                  ncols) {
    constexpr int NWARPS = TOPK_ARGMAX_THREADS / WARP_SIZE;
    __shared__ float s_v[NWARPS];
    __shared__ int   s_i[NWARPS];
    __shared__ int   s_nan;

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int bx   = blockIdx.x;
    const int row  = blockIdx.y;

    if (tid == 0) {
        s_nan = 0;
    }
    __syncthreads();

    const float * row_src = src + (size_t) row * ncols;
    constexpr int STRIDE  = TOPK_ARGMAX_BLOCKS * TOPK_ARGMAX_THREADS;

    float best_v = -INFINITY;
    int   best_i = INT_MAX;
    bool  local_nan = false;

    for (int col = bx * TOPK_ARGMAX_THREADS + tid; col < ncols; col += STRIDE) {
        float x = row_src[col];
        if (isnan(x)) {
            local_nan = true;
        } else if (topk_pair_better(x, col, best_v, best_i)) {
            best_v = x;
            best_i = col;
        }
    }

    if (local_nan) {
        atomicOr(&s_nan, 1);
    }

    topk_warp_argmax(best_v, best_i);
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float win_v = s_v[0];
        int   win_i = s_i[0];
#pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            if (topk_pair_better(s_v[w], s_i[w], win_v, win_i)) {
                win_v = s_v[w];
                win_i = s_i[w];
            }
        }
        const int out_idx = row * TOPK_ARGMAX_BLOCKS + bx;
        tmp_vals[out_idx] = s_nan ? NAN : win_v;
        tmp_ids [out_idx] = win_i;
    }
}

__global__ void k_topk1_pass2(
        const float * __restrict__   tmp_vals,
        const int32_t * __restrict__ tmp_ids,
        float * __restrict__         out_vals,
        int32_t * __restrict__       out_ids) {
    constexpr int NWARPS = TOPK_ARGMAX_BLOCKS / WARP_SIZE;
    __shared__ float s_v[NWARPS > 0 ? NWARPS : 1];
    __shared__ int   s_i[NWARPS > 0 ? NWARPS : 1];
    __shared__ int   s_nan;

    const int tid  = threadIdx.x; // 64 threads = 1 wave64 on gfx900!
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row  = blockIdx.y;

    if (tid == 0) {
        s_nan = 0;
    }
    __syncthreads();

    const int p = row * TOPK_ARGMAX_BLOCKS + tid;
    float v = tmp_vals[p];
    int   i = tmp_ids[p];
    if (isnan(v)) {
        atomicOr(&s_nan, 1);
        v = -INFINITY;
        i = INT_MAX;
    }

    topk_warp_argmax(v, i);
    if (NWARPS > 1) {
        if (lane == 0) {
            s_v[warp] = v;
            s_i[warp] = i;
        }
        __syncthreads();
        if (tid == 0) {
            float win_v = s_v[0];
            int   win_i = s_i[0];
            for (int w = 1; w < NWARPS; ++w) {
                if (topk_pair_better(s_v[w], s_i[w], win_v, win_i)) {
                    win_v = s_v[w];
                    win_i = s_i[w];
                }
            }
            if (out_vals) {
                out_vals[row] = s_nan ? NAN : win_v;
            }
            out_ids[row] = win_i;
        }
    } else {
        __syncthreads();
        if (tid == 0) {
            if (out_vals) {
                out_vals[row] = s_nan ? NAN : v;
            }
            out_ids[row] = i;
        }
    }
}

// ---------- Case 2: 2 <= k <= 64 (Block-Max + Threshold Gather + Bitonic Sort) ----------
__global__ void k_topk_bm_pass1(
        const float * __restrict__ src,
        float * __restrict__       bmax_out,
        const int                  ncols) {
    constexpr int NWARPS = TOPK_BM_THREADS / WARP_SIZE;
    __shared__ float s_v[NWARPS];
    __shared__ int   s_nan;

    const int tid  = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int bx   = blockIdx.x;
    const int row  = blockIdx.y;

    if (tid == 0) {
        s_nan = 0;
    }
    __syncthreads();

    const float * row_src = src + (size_t) row * ncols;
    constexpr int STRIDE  = TOPK_BM_BLOCKS * TOPK_BM_THREADS;

    float best_v = -INFINITY;
    bool  local_nan = false;

    for (int col = bx * TOPK_BM_THREADS + tid; col < ncols; col += STRIDE) {
        float x = row_src[col];
        if (isnan(x)) {
            local_nan = true;
        } else if (x > best_v) {
            best_v = x;
        }
    }

    if (local_nan) {
        atomicOr(&s_nan, 1);
    }

#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
#if defined(GGML_USE_HIP)
        float ov = __shfl_xor(best_v, offset, WARP_SIZE);
#else
        float ov = __shfl_xor_sync(0xffffffff, best_v, offset, WARP_SIZE);
#endif
        if (ov > best_v) {
            best_v = ov;
        }
    }

    if (lane == 0) {
        s_v[warp] = best_v;
    }
    __syncthreads();

    if (tid == 0) {
        float win_v = s_v[0];
#pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            if (s_v[w] > win_v) {
                win_v = s_v[w];
            }
        }
        bmax_out[row * TOPK_BM_BLOCKS + bx] = s_nan ? NAN : win_v;
    }
}

// 1 block of 256 threads per row: bitonic-sorts the 256 block-maxes and outputs tau = sorted[k-1]
// Propagates NAN into tau_out[row] if any block saw NaN, and zeroes cand_count[row] for Pass 2.
__global__ void k_topk_bm_threshold(
        const float * __restrict__ bmax_in,
        float * __restrict__       tau_out,
        int32_t * __restrict__     cand_count,
        const int                  k) {
    __shared__ float s_v[TOPK_BM_BLOCKS];
    __shared__ int   s_nan;
    const int tid = threadIdx.x;
    const int row = blockIdx.y;

    if (tid == 0) {
        s_nan = 0;
        cand_count[row] = 0;
    }
    __syncthreads();

    float v = bmax_in[row * TOPK_BM_BLOCKS + tid];
    if (isnan(v)) {
        atomicOr(&s_nan, 1);
        v = -INFINITY;
    }
    s_v[tid] = v;
    __syncthreads();

    // 256-element descending bitonic sort using in-warp __shfl_xor for stride < WARP_SIZE
    float reg_v = s_v[tid];
    for (int size = 2; size <= TOPK_BM_BLOCKS; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (stride < WARP_SIZE) {
#if defined(GGML_USE_HIP)
                float ov = __shfl_xor(reg_v, stride, WARP_SIZE);
#else
                float ov = __shfl_xor_sync(0xffffffff, reg_v, stride, WARP_SIZE);
#endif
                const bool desc = ((tid & size) == 0);
                const bool take_max = (tid & stride) == 0 ? desc : !desc;
                reg_v = take_max ? fmaxf(reg_v, ov) : fminf(reg_v, ov);
            } else {
                s_v[tid] = reg_v;
                __syncthreads();
                const int partner = tid ^ stride;
                const bool desc = ((tid & size) == 0);
                const bool take_max = (tid & stride) == 0 ? desc : !desc;
                float ov = s_v[partner];
                reg_v = take_max ? fmaxf(reg_v, ov) : fminf(reg_v, ov);
                __syncthreads();
            }
        }
    }
    s_v[tid] = reg_v;
    __syncthreads();

    if (tid == 0) {
        tau_out[row] = s_nan ? NAN : s_v[k - 1];
    }
}

// Coalesced threshold gather: appends every (val, col) with val >= tau into cand_vals/cand_ids
__global__ void k_topk_threshold_gather(
        const float * __restrict__ src,
        const float * __restrict__ tau_in,
        float * __restrict__       cand_vals,
        int32_t * __restrict__     cand_ids,
        int32_t * __restrict__     cand_count,
        const int                  ncols) {
    const int tid    = threadIdx.x;
    const int bx     = blockIdx.x;
    const int row    = blockIdx.y;
    const float tau  = tau_in[row];
    if (isnan(tau)) {
        return;
    }

    const float * row_src = src + (size_t) row * ncols;
    float *       out_v   = cand_vals + (size_t) row * TOPK_MAX_CANDS;
    int32_t *     out_i   = cand_ids  + (size_t) row * TOPK_MAX_CANDS;
    constexpr int STRIDE  = TOPK_GATHER_BLOCKS * TOPK_GATHER_THREADS;

    for (int col = bx * TOPK_GATHER_THREADS + tid; col < ncols; col += STRIDE) {
        const float x = row_src[col];
        if (x >= tau) {
            const int pos = atomicAdd(&cand_count[row], 1);
            if (pos < TOPK_MAX_CANDS) {
                out_v[pos] = x;
                out_i[pos] = col;
            }
        }
    }
}

// 1 block of 256 threads per row: 512-element bitonic sort in LDS with exact tie-breaking
__global__ void k_topk_finalize_bitonic512(
        const float * __restrict__   cand_vals,
        const int32_t * __restrict__ cand_ids,
        const int32_t * __restrict__ cand_count,
        const float * __restrict__   tau_in,
        float * __restrict__         out_vals,
        int32_t * __restrict__       out_ids,
        const int                    k,
        uint32_t * __restrict__      flag_done = nullptr) {
    auto signal_done = [&]() {
#if defined(GGML_USE_HIP)
        if (flag_done != nullptr) {
            __syncthreads();
            if (threadIdx.x == 0) {
                __threadfence_system();
                __hip_atomic_fetch_add(flag_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
#else
        GGML_UNUSED(flag_done);
#endif
    };
    __shared__ float   s_v[TOPK_MAX_CANDS];
    __shared__ int32_t s_i[TOPK_MAX_CANDS];

    const int tid = threadIdx.x; // 256 threads, each loads 2 elements
    const int row = blockIdx.y;
    const int cnt = cand_count[row];
    const bool overflow = (cnt > TOPK_MAX_CANDS) || (cnt < k) || isnan(tau_in[row]);

    if (overflow) {
        if (tid < k) {
            if (out_vals) {
                out_vals[row * k + tid] = (tid == 0) ? NAN : -INFINITY;
            }
            out_ids[row * k + tid] = tid;
        }
        signal_done();
        return;
    }

    const float *   in_v = cand_vals + (size_t) row * TOPK_MAX_CANDS;
    const int32_t * in_i = cand_ids  + (size_t) row * TOPK_MAX_CANDS;

    // Choose smallest power-of-2 sort size >= cnt (64, 128, 256, or 512)
    int sort_sz = WARP_SIZE;
    while (sort_sz < cnt) {
        sort_sz <<= 1;
    }

    // Ultra-fast single-warp path (cnt <= 64 on gfx900: ZERO __syncthreads()!)
    if (sort_sz == WARP_SIZE) {
        if (tid < WARP_SIZE) {
            float   rv = (tid < cnt) ? in_v[tid] : -INFINITY;
            int32_t ri = (tid < cnt) ? in_i[tid] : INT_MAX;
            for (int size = 2; size <= WARP_SIZE; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
#if defined(GGML_USE_HIP)
                    float   ov = __shfl_xor(rv, stride, WARP_SIZE);
                    int32_t oi = __shfl_xor(ri, stride, WARP_SIZE);
#else
                    float   ov = __shfl_xor_sync(0xffffffff, rv, stride, WARP_SIZE);
                    int32_t oi = __shfl_xor_sync(0xffffffff, ri, stride, WARP_SIZE);
#endif
                    const bool desc = ((tid & size) == 0);
                    const bool want_better = ((tid & stride) == 0) ? desc : !desc;
                    const bool ov_better = topk_pair_better(ov, oi, rv, ri);
                    if (want_better ? ov_better : !ov_better) {
                        rv = ov;
                        ri = oi;
                    }
                }
            }
            if (tid < k) {
                if (out_vals) {
                    out_vals[row * k + tid] = rv;
                }
                out_ids[row * k + tid] = ri;
            }
        }
        signal_done();
        return;
    }

    if (sort_sz <= 256) {
        // 1 element per thread for tid < sort_sz, using in-warp __shfl_xor for stride < WARP_SIZE
        float   rv = (tid < cnt) ? in_v[tid] : -INFINITY;
        int32_t ri = (tid < cnt) ? in_i[tid] : INT_MAX;
        for (int size = 2; size <= sort_sz; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                if (stride < WARP_SIZE) {
#if defined(GGML_USE_HIP)
                    float   ov = __shfl_xor(rv, stride, WARP_SIZE);
                    int32_t oi = __shfl_xor(ri, stride, WARP_SIZE);
#else
                    float   ov = __shfl_xor_sync(0xffffffff, rv, stride, WARP_SIZE);
                    int32_t oi = __shfl_xor_sync(0xffffffff, ri, stride, WARP_SIZE);
#endif
                    const bool desc = ((tid & size) == 0);
                    const bool want_better = ((tid & stride) == 0) ? desc : !desc;
                    const bool ov_better = topk_pair_better(ov, oi, rv, ri);
                    if (want_better ? ov_better : !ov_better) {
                        rv = ov;
                        ri = oi;
                    }
                } else {
                    if (tid < sort_sz) {
                        s_v[tid] = rv;
                        s_i[tid] = ri;
                    }
                    __syncthreads();
                    if (tid < sort_sz) {
                        const int partner = tid ^ stride;
                        float   ov = s_v[partner];
                        int32_t oi = s_i[partner];
                        const bool desc = ((tid & size) == 0);
                        const bool want_better = ((tid & stride) == 0) ? desc : !desc;
                        const bool ov_better = topk_pair_better(ov, oi, rv, ri);
                        if (want_better ? ov_better : !ov_better) {
                            rv = ov;
                            ri = oi;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        if (tid < k) {
            if (out_vals) {
                out_vals[row * k + tid] = rv;
            }
            out_ids[row * k + tid] = ri;
        }
        signal_done();
        return;
    }

    // 512-element fallback (rare: cnt in 257..512)
    const int p0 = tid;
    const int p1 = tid + 256;
    s_v[p0] = (p0 < cnt) ? in_v[p0] : -INFINITY;
    s_i[p0] = (p0 < cnt) ? in_i[p0] : INT_MAX;
    s_v[p1] = (p1 < cnt) ? in_v[p1] : -INFINITY;
    s_i[p1] = (p1 < cnt) ? in_i[p1] : INT_MAX;
    __syncthreads();

    for (int size = 2; size <= TOPK_MAX_CANDS; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int half = stride;
            const int block_id = tid / half;
            const int in_block = tid % half;
            const int idx0 = block_id * (half * 2) + in_block;
            const int idx1 = idx0 + half;
            const bool desc = ((idx0 & size) == 0);

            float   v0 = s_v[idx0], v1 = s_v[idx1];
            int32_t i0 = s_i[idx0], i1 = s_i[idx1];
            const bool v1_better = topk_pair_better(v1, i1, v0, i0);
            if (desc ? v1_better : !v1_better) {
                s_v[idx0] = v1; s_i[idx0] = i1;
                s_v[idx1] = v0; s_i[idx1] = i0;
            }
            __syncthreads();
        }
    }

    if (tid < k) {
        if (out_vals) {
            out_vals[row * k + tid] = s_v[tid];
        }
        out_ids[row * k + tid] = s_i[tid];
    }
    signal_done();
}

static bool top_k_fast_small_k_launch(
        ggml_cuda_pool & pool,
        const float *    src,
        float *          out_vals_d,
        int32_t *        out_ids_d,
        int              ncols,
        int              nrows,
        int              k,
        cudaStream_t     stream) {
    if (ncols < 8192 || k < 1 || k > TOPK_FAST_MAX_K || nrows < 1 || nrows > 8) {
        return false;
    }

    if (k == 1) {
        const size_t tmp_n = (size_t) nrows * TOPK_ARGMAX_BLOCKS;
        ggml_cuda_pool_alloc<float>   tmp_vals(pool, tmp_n);
        ggml_cuda_pool_alloc<int32_t> tmp_ids (pool, tmp_n);
        k_topk1_pass1<<<dim3(TOPK_ARGMAX_BLOCKS, nrows), TOPK_ARGMAX_THREADS, 0, stream>>>(
                src, tmp_vals.get(), tmp_ids.get(), ncols);
        k_topk1_pass2<<<dim3(1, nrows), TOPK_ARGMAX_BLOCKS, 0, stream>>>(
                tmp_vals.get(), tmp_ids.get(), out_vals_d, out_ids_d);
        return true;
    }

    // Only use threshold gather when out_vals_d != nullptr (host can check NAN overflow fallback)
    if (out_vals_d == nullptr) {
        return false;
    }

    const size_t n_bmax  = (size_t) nrows * TOPK_BM_BLOCKS;
    const size_t n_cands = (size_t) nrows * TOPK_MAX_CANDS;
    const size_t n_row_pad = ((size_t) nrows + 63u) & ~size_t(63u);
    const size_t total_f32 = n_bmax + n_row_pad + n_row_pad + n_cands + n_cands;
    ggml_cuda_pool_alloc<float> scratch(pool, total_f32);
    float *   bmax       = scratch.get();
    float *   tau        = bmax + n_bmax;
    int32_t * cand_count = (int32_t *) (tau + n_row_pad);
    float *   cand_vals  = (float *)   (cand_count + n_row_pad);
    int32_t * cand_ids   = (int32_t *) (cand_vals + n_cands);

    k_topk_bm_pass1<<<dim3(TOPK_BM_BLOCKS, nrows), TOPK_BM_THREADS, 0, stream>>>(
            src, bmax, ncols);
    k_topk_bm_threshold<<<dim3(1, nrows), TOPK_BM_BLOCKS, 0, stream>>>(
            bmax, tau, cand_count, k);
    k_topk_threshold_gather<<<dim3(TOPK_GATHER_BLOCKS, nrows), TOPK_GATHER_THREADS, 0, stream>>>(
            src, tau, cand_vals, cand_ids, cand_count, ncols);
    k_topk_finalize_bitonic512<<<dim3(1, nrows), 256, 0, stream>>>(
            cand_vals, cand_ids, cand_count, tau, out_vals_d, out_ids_d, k);
    return true;
}

bool ggml_cuda_topk_logits_async(
        ggml_backend_cuda_context & ctx,
        const float *               logits_d,
        int                         ncols,
        int                         nrows,
        int                         k,
        float *                     host_vals,
        int32_t *                   host_ids) {
    if (!logits_d || !host_vals || !host_ids) {
        return false;
    }
    if (ncols < 8192 || k < 1 || k > TOPK_FAST_MAX_K || nrows < 1 || nrows > 8) {
        return false;
    }

    ggml_cuda_set_device(ctx.device);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    const size_t out_n = (size_t) nrows * k;
    ggml_cuda_pool_alloc<float>   out_vals_d(pool, out_n);
    ggml_cuda_pool_alloc<int32_t> out_ids_d (pool, out_n);

    if (!top_k_fast_small_k_launch(pool, logits_d, out_vals_d.get(), out_ids_d.get(), ncols, nrows, k, stream)) {
        return false;
    }

    CUDA_CHECK(cudaMemcpyAsync(host_vals, out_vals_d.get(), out_n * sizeof(float),   cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_ids,  out_ids_d.get(),  out_n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    return true;
}

bool ggml_cuda_topk_logits_in_graph(
        ggml_backend_cuda_context & ctx,
        const float *               logits_d,
        int                         ncols,
        int                         nrows,
        int                         k,
        float *                     coherent_vals,
        int32_t *                   coherent_ids,
        uint32_t *                  coherent_flag) {
    if (!logits_d || !coherent_vals || !coherent_ids || !coherent_flag) {
        return false;
    }
    if (ncols < 8192 || k < 2 || k > TOPK_FAST_MAX_K || nrows < 1 || nrows > 8) {
        return false;
    }

    static std::mutex s_scratch_mtx;
    static std::unordered_map<const ggml_backend_cuda_context *, float *> s_scratch_map;
    const size_t n_bmax    = (size_t) 8 * TOPK_BM_BLOCKS;
    const size_t n_row_pad = 64u;
    const size_t n_cands   = (size_t) 8 * TOPK_MAX_CANDS;
    const size_t need_f32  = n_bmax + n_row_pad + n_row_pad + n_cands + n_cands;
    float * base_scratch = nullptr;
    {
        std::lock_guard<std::mutex> lock(s_scratch_mtx);
        auto & ptr = s_scratch_map[&ctx];
        if (ptr == nullptr) {
            ggml_cuda_set_device(ctx.device);
            CUDA_CHECK(cudaMalloc(&ptr, need_f32 * sizeof(float)));
        }
        base_scratch = ptr;
    }

    const size_t r_bmax = (size_t) nrows * TOPK_BM_BLOCKS;
    const size_t r_pad  = ((size_t) nrows + 63u) & ~size_t(63u);
    const size_t r_cand = (size_t) nrows * TOPK_MAX_CANDS;
    float *   bmax       = base_scratch;
    float *   tau        = bmax + r_bmax;
    int32_t * cand_count = (int32_t *) (tau + r_pad);
    float *   cand_vals  = (float *)   (cand_count + r_pad);
    int32_t * cand_ids   = (int32_t *) (cand_vals + r_cand);

    cudaStream_t stream = ctx.stream();
    k_topk_bm_pass1<<<dim3(TOPK_BM_BLOCKS, nrows), TOPK_BM_THREADS, 0, stream>>>(
            logits_d, bmax, ncols);
    k_topk_bm_threshold<<<dim3(1, nrows), TOPK_BM_BLOCKS, 0, stream>>>(
            bmax, tau, cand_count, k);
    k_topk_threshold_gather<<<dim3(TOPK_GATHER_BLOCKS, nrows), TOPK_GATHER_THREADS, 0, stream>>>(
            logits_d, tau, cand_vals, cand_ids, cand_count, ncols);
    k_topk_finalize_bitonic512<<<dim3(1, nrows), 256, 0, stream>>>(
            cand_vals, cand_ids, cand_count, tau, coherent_vals, coherent_ids, k, coherent_flag);
    return true;
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (ncols >= 8192 && k >= 1 && k <= TOPK_FAST_MAX_K && nrows <= 8) {
        if (top_k_fast_small_k_launch(pool, src0_d, nullptr, dst_d, (int) ncols, (int) nrows, (int) k, stream)) {
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
