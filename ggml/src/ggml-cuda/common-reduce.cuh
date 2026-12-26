#pragma once

#include "common.cuh"

#include <type_traits>

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl(T value, int src_lane, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_sync(mask, value, src_lane, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_up(T value, unsigned delta, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_up_sync(mask, value, delta, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_xor(T value, int lane_mask, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_xor_sync(mask, value, lane_mask, width);
}

static __device__ __forceinline__ ggml_cuda_thread_mask_t ggml_cuda_ballot(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __ballot_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_popc(ggml_cuda_thread_mask_t x) {
    static_assert(sizeof(ggml_cuda_thread_mask_t) == 4 || sizeof(ggml_cuda_thread_mask_t) == 8, "unsupported thread mask type");
    if constexpr (sizeof(ggml_cuda_thread_mask_t) == 4) {
        return __popc(x);
    } else {
        return __popcll(x);
    }
}
template<typename T> static __device__ __forceinline__ int ggml_cuda_popc(T x) = delete; // Makes implicit type casts result in an error.

static __device__ __forceinline__ int ggml_cuda_all(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __all_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_any(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __any_sync(mask, predicate);
}

// If only_lane0_is_used is set to true, then the performance can be better but only lane 0 is guaranteed to have the correct result.
template<typename T, int width, bool only_lane0_is_used = false>
static __device__ __forceinline__ T warp_reduce_sum_impl(T x) {
#if defined(GGML_USE_HIP)
    if constexpr (width <= 64 && width <= ggml_cuda_get_physical_warp_size()) {
        static_assert(width >= 2 && width <= 64 && (width & (width - 1)) == 0, "width must be a power of two between 2 and 64");
        x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x);
        if constexpr (width >= 4) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x);
        }
        if constexpr (width >= 8) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x);
        }
        if constexpr (width >= 16) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x);
        }
        if constexpr (width == 64) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(x);
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31>(x);
            if constexpr (only_lane0_is_used) {
                return ggml_hip_dpp_update<GGML_HIP_DPP_WAVE_ROR_1>(x);
            } else {
#if defined(__gfx900__)
                union { T t; int i; } u;
                u.t = x;
                u.i = __builtin_amdgcn_readlane(u.i, 63);
                return u.t;
#else
                return ggml_cuda_shfl(x, 63, 64);
#endif
            }
        }
        if constexpr (width == 32) {
            return x + ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(x);
        }
        return x;
    } else
#endif // defined(GGML_USE_HIP)
    {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x += ggml_cuda_shfl_xor(x, offset, width);
        }
        return x;
    }
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ int warp_reduce_sum(int x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    if (width == WARP_SIZE) {
        return __reduce_add_sync(GGML_CUDA_FULL_THREAD_MASK, x);
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return warp_reduce_sum_impl<int, width, only_lane0_is_used>(x);
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
    return warp_reduce_sum_impl<float, width, only_lane0_is_used>(x);
}

// Interleaved multi-accumulator DPP warp_reduce_sum for Vega 10 (gfx900):
// Runs each DPP stage in lockstep across N independent floats so the 2-cycle VALU->DPP hazard
// is hidden by sibling accumulators (eliminates s_nop stalls) and broadcasts lane 63 via v_readlane_b32.
template<int width, int N>
static __device__ __forceinline__ void warp_reduce_sum_interleaved(float * vals) {
#if defined(GGML_USE_HIP) && defined(__gfx900__)
    if constexpr (width <= 64 && width <= ggml_cuda_get_physical_warp_size() && N >= 2) {
        static_assert(width >= 2 && width <= 64 && (width & (width - 1)) == 0, "bad width");
#pragma unroll
        for (int k = 0; k < N; ++k) { vals[k] += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(vals[k]); }
        if constexpr (width >= 4) {
#pragma unroll
            for (int k = 0; k < N; ++k) { vals[k] += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(vals[k]); }
        }
        if constexpr (width >= 8) {
#pragma unroll
            for (int k = 0; k < N; ++k) { vals[k] += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(vals[k]); }
        }
        if constexpr (width >= 16) {
#pragma unroll
            for (int k = 0; k < N; ++k) { vals[k] += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(vals[k]); }
        }
        if constexpr (width == 64) {
#pragma unroll
            for (int k = 0; k < N; ++k) { vals[k] += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(vals[k]); }
#pragma unroll
            for (int k = 0; k < N; ++k) { vals[k] += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31>(vals[k]); }
#pragma unroll
            for (int k = 0; k < N; ++k) { vals[k] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(vals[k]), 63)); }
        } else if constexpr (width == 32) {
#pragma unroll
            for (int k = 0; k < N; ++k) { vals[k] += ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(vals[k]); }
        }
        return;
    }
#endif
#pragma unroll
    for (int k = 0; k < N; ++k) {
        vals[k] = warp_reduce_sum<width>(vals[k]);
    }
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
    a.x = warp_reduce_sum_impl<float, width, only_lane0_is_used>(a.x);
    a.y = warp_reduce_sum_impl<float, width, only_lane0_is_used>(a.y);
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_sum(half2 a) {
#ifdef FP16_AVAILABLE
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        a = __hadd2(a, ggml_cuda_shfl_xor(a, offset, width));
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_all(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_all(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) && x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_any(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_any(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) || x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_max(float x) {
#if defined(GGML_USE_HIP)
    if constexpr (width <= 64 && width <= ggml_cuda_get_physical_warp_size()) {
        static_assert(width >= 2 && width <= 64 && (width & (width - 1)) == 0, "width must be a power of two between 2 and 64");
#if defined(__gfx900__)
        // Direct 1-insn v_max_f32_dpp with explicit 2-cycle VALU->DPP wait states (s_nop 1)
        // + row_bcast + v_readlane_b32(63) for width==64 (eliminates 3x extra VALU + ds_bpermute!).
        if constexpr (width == 2) {
            asm("s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                : "+v"(x));
        } else if constexpr (width == 4) {
            asm("s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
                : "+v"(x));
        } else if constexpr (width == 8) {
            asm("s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf"
                : "+v"(x));
        } else if constexpr (width == 16) {
            asm("s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf"
                : "+v"(x));
        } else if constexpr (width == 32) {
            asm("s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf"
                : "+v"(x));
            x = fmaxf(x, ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(x));
        } else { // width == 64
            asm("s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
                "s_nop 1\n\t"
                "v_max_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf"
                : "+v"(x));
            x = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 63));
        }
        return x;
#else
        x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x));
        if constexpr (width >= 4) {
            x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x));
        }
        if constexpr (width >= 8) {
            x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x));
        }
        if constexpr (width >= 16) {
            x = fmaxf(x, ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x));
        }
        if constexpr (width >= 32) {
            x = fmaxf(x, ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(x));
        }
        if constexpr (width == 64) {
            x = fmaxf(x, ggml_cuda_shfl_xor(x, 32, 64));
        }
        return x;
#endif
    } else
#endif // defined(GGML_USE_HIP)
    {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = fmaxf(x, ggml_cuda_shfl_xor(x, offset, width));
        }
        return x;
    }
}

template<typename T, int width = WARP_SIZE>
static __device__ __forceinline__ T warp_prefix_inclusive_sum(T x) {
    static_assert(width <= ggml_cuda_get_physical_warp_size(), "width must not exceed the physical warp size");
#if defined(GGML_USE_HIP)
    if constexpr (std::is_same_v<T, float> && (width == 32 || width == 64)) {
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_1, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_2, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_4, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_8, 0xf, false>(x);

#if defined(GCN) || defined(CDNA)
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15, 0xa, false>(x);
        if constexpr (width == 64) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31, 0xc, false>(x);
        }
#else
        // Propagate the previous 16-lane row sum to rows 1 and 3.
        const float sum_16 = __uint_as_float(__builtin_amdgcn_permlanex16(0u, __float_as_uint(x), 0xffffffffu, 0xffffffffu, false, false));
        x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_ID, 0xa, false>(sum_16);

        if constexpr (width == 64) {
            // Propagate the lower 32-lane sum to rows 2 and 3.
            const float sum_32 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 31));
            x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_ID, 0xc, false>(sum_32);
        }
#endif // defined(GCN) || defined(CDNA)
        return x;
    }
#endif // defined(GGML_USE_HIP)
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const T t = ggml_cuda_shfl_up(x, offset, width);
        if (lane_id >= offset) {
            x += t;
        }
    }
    return x;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float2 warp_prefix_inclusive_sum(float2 a) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const float t_x = ggml_cuda_shfl_up(a.x, offset, width);
        const float t_y = ggml_cuda_shfl_up(a.y, offset, width);
        if (lane_id >= offset) {
            a.x += t_x;
            a.y += t_y;
        }
    }
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_prefix_inclusive_sum(half2 a) {
#ifdef FP16_AVAILABLE
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const half2 t = ggml_cuda_shfl_up(a, offset, width);
        if (lane_id >= offset) {
            a = __hadd2(a, t);
        }
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

enum class block_reduce_method {
    MAX,
    SUM,
};

template<block_reduce_method method_t, typename T>
struct block_reduce_policy;

template <typename T, typename... Ts>
inline constexpr bool is_any = (std::is_same_v<T, Ts> || ...);

template<typename...>
inline constexpr bool ggml_cuda_dependent_false_v = false;

template <typename T> struct block_reduce_policy<block_reduce_method::SUM, T> {
    static __device__ T reduce(T val) {
        if constexpr(is_any<T, float, float2, half2, int>) {
            return warp_reduce_sum(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return 0.0f;
        } else if constexpr (std::is_same_v<T, float2>) {
            return make_float2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, int>) {
            return 0;
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }
};

template <typename T> struct block_reduce_policy<block_reduce_method::MAX, T> {
    static __device__ T reduce(T val) {
        if constexpr (is_any<T, float, half2>) {
            return warp_reduce_max(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return -INFINITY;
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(-INFINITY, -INFINITY);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }
};

template <block_reduce_method reduce_method_t, const unsigned int block_size_template = 0, typename T>
static __device__ T block_reduce(T val, [[maybe_unused]] T * shared_vals) {
    // for multi-warp reductions, callers must not reuse shared_vals until all reads from this invocation have completed
    val                           = block_reduce_policy<reduce_method_t, T>::reduce(val);
    const unsigned int block_size = block_size_template == 0 ? blockDim.x : block_size_template;
    if (block_size > WARP_SIZE) {
        assert((block_size <= 1024) && (block_size % WARP_SIZE) == 0);
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            shared_vals[warp_id] = val;
        }
        __syncthreads();
        val = block_reduce_policy<reduce_method_t, T>::sentinel();
        if (lane_id < (static_cast<int>(block_size) / WARP_SIZE)) {
            val = shared_vals[lane_id];
        }
        return block_reduce_policy<reduce_method_t, T>::reduce(val);
    }

    return val;
}

static __device__ __forceinline__ half ggml_cuda_hmax(const half a, const half b) {
#ifdef FP16_AVAILABLE

#if !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX
    return __float2half(fmaxf(__half2float(a), __half2float(b)));
#else
    return __hmax(a, b);
#endif // !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX

#else
   NO_DEVICE_CODE;
   GGML_UNUSED(b);
   return a;
#endif // FP16_AVAILABLE
}

static __device__ __forceinline__ half2 ggml_cuda_hmax2(const half2 a, const half2 b) {
#if defined(GGML_USE_HIP)
    return half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
#elif CUDART_VERSION >= CUDART_HMAX
    return __hmax2(a, b);
#else
    half2 ret;
    reinterpret_cast<half&>(ret.x) = __float2half(fmaxf( __low2float(a),  __low2float(b)));
    reinterpret_cast<half&>(ret.y) = __float2half(fmaxf(__high2float(a), __high2float(b)));
    return ret;
#endif
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_max(half2 x) {
#pragma unroll
   for (int offset = width/2; offset > 0; offset >>= 1) {
       x = ggml_cuda_hmax2(x, ggml_cuda_shfl_xor(x, offset, width));
   }
   return x;
}

#if (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || \
    (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
static __device__ __forceinline__ uint32_t __hgt2_mask(const half2 a, const half2 b) {
    const uint32_t mask_low  = 0x0000FFFF * (float( __low2half(a)) > float( __low2half(b)));
    const uint32_t mask_high = 0xFFFF0000 * (float(__high2half(a)) > float(__high2half(b)));
    return mask_low | mask_high;
}
#endif // (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
