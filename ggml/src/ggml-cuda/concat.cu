#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "concat.cuh"

#include <stdint.h>

// contiguous kernels
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE) concat_cont(const T * x,
                                                                             const T * y,
                                                                             T *       dst,
                                                                             int64_t   ne00,
                                                                             int64_t   ne01,
                                                                             int64_t   ne02,
                                                                             int64_t   ne0,
                                                                             int64_t   ne1,
                                                                             int64_t   ne2,
                                                                             int64_t   ne3,
                                                                             size_t    stride_x,
                                                                             size_t    stride_y,
                                                                             size_t    stride_dst) {
    static_assert(dim >= 0 && dim <= 2, "dim must be in [0, 2]");

    const int64_t n = ne0 * ne1 * ne2;

    ggml_cuda_pdl_sync();
    for (int64_t i3 = blockIdx.y; i3 < ne3; i3 += gridDim.y) {
        const T * x_slice   = x + i3 * stride_x;
        const T * y_slice   = y + i3 * stride_y;
        T *       dst_slice = dst + i3 * stride_dst;

        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
            if constexpr (dim == 0) {
                const int64_t row = i / ne0;
                const int64_t i0  = i - row * ne0;

                if (i0 < ne00) {
                    dst_slice[i] = x_slice[row * ne00 + i0];
                } else {
                    dst_slice[i] = y_slice[row * (ne0 - ne00) + (i0 - ne00)];
                }
            } else if constexpr (dim == 1) {
                const int64_t dst_plane  = ne0 * ne1;
                const int64_t src0_plane = ne0 * ne01;
                const int64_t src1_plane = dst_plane - src0_plane;
                const int64_t i2         = i / dst_plane;
                const int64_t i01        = i - i2 * dst_plane;

                if (i01 < src0_plane) {
                    dst_slice[i] = x_slice[i2 * src0_plane + i01];
                } else {
                    dst_slice[i] = y_slice[i2 * src1_plane + (i01 - src0_plane)];
                }
            } else {
                const int64_t src0_size = ne0 * ne1 * ne02;

                if (i < src0_size) {
                    dst_slice[i] = x_slice[i];
                } else {
                    dst_slice[i] = y_slice[i - src0_size];
                }
            }
        }
    }
}

template <typename T>
static void concat_cont_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                             int dim, cudaStream_t stream) {
    const T * x     = (const T *) src0->data;
    const T * y     = (const T *) src1->data;
    T *       dst_d = (T *) dst->data;

    const int64_t ne00 = ggml_row_size(src0->type, src0->ne[0]) / sizeof(T);
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne0  = ggml_row_size(dst->type, dst->ne[0]) / sizeof(T);
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];
    const int64_t ne3  = dst->ne[3];

    const size_t stride_x   = src0->nb[3] / sizeof(T);
    const size_t stride_y   = src1->nb[3] / sizeof(T);
    const size_t stride_dst = dst->nb[3] / sizeof(T);
    const int64_t n         = ne0 * ne1 * ne2;
    const int64_t blocks_x  = (n + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;
    // Each block strides over additional slices when the outer extent exceeds the grid Y limit.
    const dim3 grid(static_cast<unsigned int>(std::min<int64_t>(blocks_x, INT32_MAX)),
                    static_cast<unsigned int>(std::min<int64_t>(ne3, 65535)));

    if (dim == 0) {
        const ggml_cuda_kernel_launch_params launch_params(grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(concat_cont<T, 0>, launch_params, x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                stride_x, stride_y, stride_dst);
        return;
    }
    if (dim == 1) {
        concat_cont<T, 1><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                                                     stride_x, stride_y, stride_dst);
        return;
    }
    concat_cont<T, 2><<<grid, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst_d, ne00, ne01, ne02, ne0, ne1, ne2, ne3,
                                                                 stride_x, stride_y, stride_dst);
}

template <typename T, int dim>
static __device__ __forceinline__ void concat_non_cont_copy_elem(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3,
           int64_t   i0,
           int64_t   i1,
           int64_t   i2,
           int64_t   i3) {
    static_assert(dim >= 0 && dim <= 3, "dim must be in [0, 3]");

    bool is_src0 = false;
    if constexpr (dim == 0) {
        is_src0 = i0 < ne00;
    } else if constexpr (dim == 1) {
        is_src0 = i1 < ne01;
    } else if constexpr (dim == 2) {
        is_src0 = i2 < ne02;
    } else {
        is_src0 = i3 < ne03;
    }

    const T * x;
    if (is_src0) {
        x = (const T *) (src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
    } else {
        if constexpr (dim == 0) {
            x = (const T *) (src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
        } else if constexpr (dim == 1) {
            x = (const T *) (src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
        } else if constexpr (dim == 2) {
            x = (const T *) (src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
        } else {
            x = (const T *) (src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
        }
    }

    T * y = (T *) (dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);
    *y = *x;
}

// Flat 1D non-contiguous kernel for small dst->ne[0] (<= CUDA_CONCAT_BLOCK_SIZE / 2),
// avoiding mostly-idle thread blocks when rows are much shorter than the block size.
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont_flat(
        const char * __restrict__ src0,
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
          uint32_t   total,
             uint3   ne0_fd,
             uint3   ne1_fd,
             uint3   ne2_fd,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    ggml_cuda_pdl_sync();
    for (uint32_t idx = (uint32_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (uint32_t) blockDim.x * gridDim.x) {
        const uint2 dm0 = fast_div_modulo(idx,   ne0_fd);
        const uint2 dm1 = fast_div_modulo(dm0.x, ne1_fd);
        const uint2 dm2 = fast_div_modulo(dm1.x, ne2_fd);

        concat_non_cont_copy_elem<T, dim>(
            src0, src1, dst,
            ne00, ne01, ne02, ne03,
            nb00, nb01, nb02, nb03,
            nb10, nb11, nb12, nb13,
            nb0, nb1, nb2, nb3,
            dm0.y, dm1.y, dm2.y, dm2.x);
    }
}

// Fast 2-stage dim==0 concat when src1 is transposed (nb11 == 4, nb10 > 4) and dst/src0 are contiguous along dim 0
// (e.g. GDN ssm_conv prefix [3, 8192] + transposed qkv [512, 8192] -> [515, 8192]).
static __global__ void concat_dim0_copy_prefix_u32(
        const char * __restrict__ src0,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne1,
           int64_t   ne2,
           int64_t   ne3,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    const int64_t total_rows = ne1 * ne2 * ne3;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = total_rows * ne00;
    if (idx >= total) {
        return;
    }
    const int64_t i0 = idx % ne00;
    int64_t rem = idx / ne00;
    const int64_t i1 = rem % ne1;
    rem /= ne1;
    const int64_t i2 = rem % ne2;
    const int64_t i3 = rem / ne2;
    const uint32_t v = *(const uint32_t *) (src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*4);
    *(uint32_t *) (dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*4) = v;
}

static __global__ void concat_dim0_transpose_src1_u32(
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne10,
           int64_t   ne1,
           int64_t   ne2,
           int64_t   ne3,
          uint64_t   nb10,
          uint64_t   nb12,
          uint64_t   nb13,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    __shared__ uint32_t tile[32][33];

    const int64_t tile_i0 = (int64_t) blockIdx.x * 32;
    const int64_t tile_i1 = (int64_t) blockIdx.y * 32;
    const int64_t tx      = threadIdx.x; // 0..31
    const int64_t ty      = threadIdx.y; // 0..7
    const int64_t n23     = ne2 * ne3;

    for (int64_t iz = blockIdx.z; iz < n23; iz += gridDim.z) {
        const int64_t i2 = iz % ne2;
        const int64_t i3 = iz / ne2;
        const char * s1_plane = src1 + i3*nb13 + i2*nb12;
        char       * d_plane  = dst  + i3*nb3  + i2*nb2;

        // Coalesced load from src1: tx varies i1 (stride 4B), r varies i0_s1 (stride nb10)
        const int64_t load_i1 = tile_i1 + tx;
        if (load_i1 < ne1) {
#pragma unroll
            for (int dy = 0; dy < 32; dy += 8) {
                const int64_t r = ty + dy;
                const int64_t load_i0 = tile_i0 + r;
                if (load_i0 < ne10) {
                    tile[r][tx] = *(const uint32_t *) (s1_plane + load_i0*nb10 + load_i1*4);
                }
            }
        }
        __syncthreads();

        // Coalesced store to dst: tx varies i0_s1 (stride 4B), c varies i1 (stride nb1)
        const int64_t store_i0 = tile_i0 + tx;
        if (store_i0 < ne10) {
#pragma unroll
            for (int dy = 0; dy < 32; dy += 8) {
                const int64_t c = ty + dy;
                const int64_t store_i1 = tile_i1 + c;
                if (store_i1 < ne1) {
                    *(uint32_t *) (d_plane + store_i1*nb1 + (ne00 + store_i0)*4) = tile[tx][c];
                }
            }
        }
        __syncthreads();
    }
}

#if defined(GGML_USE_HIP)
static __global__ void concat_dim0_transpose_src1_u32_flat(
        const char * __restrict__ src1,
              char * __restrict__ dst,
           int64_t   ne00,
           int64_t   ne10,
           int64_t   ne1,
          uint3      gx_fd,
          uint3      gy_fd,
          uint3      ne2_fd,
          uint32_t   total_tiles,
          uint64_t   nb10,
          uint64_t   nb12,
          uint64_t   nb13,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    __shared__ uint32_t tile[32][33];

    const int64_t tx = threadIdx.x; // 0..31
    const int64_t ty = threadIdx.y; // 0..7

    for (uint32_t tidx = blockIdx.x; tidx < total_tiles; tidx += gridDim.x) {
        const uint32_t q1 = fastdiv(tidx, gx_fd);
        const uint32_t bx = tidx - q1 * gx_fd.z;
        const uint32_t iz = fastdiv(q1, gy_fd);
        const uint32_t by = q1 - iz * gy_fd.z;
        const uint32_t i3 = fastdiv(iz, ne2_fd);
        const uint32_t i2 = iz - i3 * ne2_fd.z;

        const int64_t tile_i0 = (int64_t) bx * 32;
        const int64_t tile_i1 = (int64_t) by * 32;

        const char * s1_plane = src1 + (uint64_t) i3 * nb13 + (uint64_t) i2 * nb12;
        char       * d_plane  = dst  + (uint64_t) i3 * nb3  + (uint64_t) i2 * nb2;

        const int64_t load_i1 = tile_i1 + tx;
        if (load_i1 < ne1) {
#pragma unroll
            for (int dy = 0; dy < 32; dy += 8) {
                const int64_t r = ty + dy;
                const int64_t load_i0 = tile_i0 + r;
                if (load_i0 < ne10) {
                    tile[r][tx] = *(const uint32_t *) (s1_plane + (uint64_t) load_i0 * nb10 + (uint64_t) load_i1 * 4);
                }
            }
        }
        __syncthreads();

        const int64_t store_i0 = tile_i0 + tx;
        if (store_i0 < ne10) {
#pragma unroll
            for (int dy = 0; dy < 32; dy += 8) {
                const int64_t c = ty + dy;
                const int64_t store_i1 = tile_i1 + c;
                if (store_i1 < ne1) {
                    *(uint32_t *) (d_plane + (uint64_t) store_i1 * nb1 + (uint64_t) (ne00 + store_i0) * 4) = tile[tx][c];
                }
            }
        }
        __syncthreads();
    }
}
#endif

// non-contiguous kernel (slow)
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    concat_non_cont(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t   ne2,
           int64_t   ne3,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    const int64_t i1 = blockIdx.x;

    // gridDim.y and gridDim.z are capped at 65535, loop over the rest of ne2 and ne3
    for (int64_t i3 = blockIdx.z; i3 < ne3; i3 += gridDim.z) {
        for (int64_t i2 = blockIdx.y; i2 < ne2; i2 += gridDim.y) {
            for (int64_t i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
                concat_non_cont_copy_elem<T, dim>(
                    src0, src1, dst,
                    ne00, ne01, ne02, ne03,
                    nb00, nb01, nb02, nb03,
                    nb10, nb11, nb12, nb13,
                    nb0, nb1, nb2, nb3,
                    i0, i1, i2, i3);
            }
        }
    }
}

template <typename T>
static void concat_cuda(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, int dim, cudaStream_t stream) {
    if (dim != 3 && ggml_is_contiguous_to_3(src0) && ggml_is_contiguous_to_3(src1)) {
        concat_cont_cuda<T>(src0, src1, dst, dim, stream);
    } else if (dim == 3 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);

        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
    } else {
        GGML_ASSERT(!ggml_is_quantized(src0->type));

        const int64_t total_elems = ggml_nelements(dst);
        const bool use_flat = dst->ne[0] <= CUDA_CONCAT_BLOCK_SIZE / 2
            && total_elems > 0
            && total_elems <= INT32_MAX;

        auto launch_kernel = [&](auto dim) {
            if (use_flat) {
                const uint3 ne0_fd = init_fastdiv_values((uint64_t) dst->ne[0]);
                const uint3 ne1_fd = init_fastdiv_values((uint64_t) dst->ne[1]);
                const uint3 ne2_fd = init_fastdiv_values((uint64_t) dst->ne[2]);
                const int flat_blocks = (int) std::min<int64_t>(
                    (total_elems + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE, 65535);
                concat_non_cont_flat<T, dim><<<flat_blocks, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    (uint32_t) total_elems, ne0_fd, ne1_fd, ne2_fd,
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            } else if constexpr (dim == 0 && sizeof(T) == 4) {
                const bool transposed_src1 =
                    src0->nb[0] == 4 && src1->nb[1] == 4 && src1->nb[0] > 4 && dst->nb[0] == 4 &&
                    src1->ne[0] >= 32 && dst->ne[1] >= 32;
                if (transposed_src1) {
                    const int64_t total_prefix = src0->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
                    if (total_prefix > 0) {
                        const int pblocks = (int) ((total_prefix + 255) / 256);
                        concat_dim0_copy_prefix_u32<<<pblocks, 256, 0, stream>>>(
                            (const char *) src0->data, (char *) dst->data,
                            src0->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                            src0->nb[1], src0->nb[2], src0->nb[3],
                            dst->nb[1], dst->nb[2], dst->nb[3]);
                    }
                    const int64_t n23 = dst->ne[2] * dst->ne[3];
                    const int64_t gx = (src1->ne[0] + 31) / 32;
                    const int64_t gy = (dst->ne[1] + 31) / 32;
                    const dim3 tblk(32, 8, 1);
#if defined(GGML_USE_HIP)
                    const int64_t total_tiles = gx * gy * n23;
                    if (total_tiles > 0 && total_tiles <= std::numeric_limits<uint32_t>::max()) {
                        const uint32_t num_blocks = std::min((uint32_t) total_tiles, 256u);
                        const uint3 gx_fd  = init_fastdiv_values((uint32_t) gx);
                        const uint3 gy_fd  = init_fastdiv_values((uint32_t) gy);
                        const uint3 ne2_fd = init_fastdiv_values((uint32_t) dst->ne[2]);
                        concat_dim0_transpose_src1_u32_flat<<<num_blocks, tblk, 0, stream>>>(
                            (const char *) src1->data, (char *) dst->data,
                            src0->ne[0], src1->ne[0], dst->ne[1],
                            gx_fd, gy_fd, ne2_fd, (uint32_t) total_tiles,
                            src1->nb[0], src1->nb[2], src1->nb[3],
                            dst->nb[1], dst->nb[2], dst->nb[3]);
                    } else
#endif
                    {
                        const dim3 tgrid((unsigned int) gx, (unsigned int) gy, (unsigned int) std::min<int64_t>(n23, 65535));
                        concat_dim0_transpose_src1_u32<<<tgrid, tblk, 0, stream>>>(
                            (const char *) src1->data, (char *) dst->data,
                            src0->ne[0], src1->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                            src1->nb[0], src1->nb[2], src1->nb[3],
                            dst->nb[1], dst->nb[2], dst->nb[3]);
                    }
                } else {
                    dim3 grid_dim(dst->ne[1], std::min<int64_t>(dst->ne[2], 65535), std::min<int64_t>(dst->ne[3], 65535));
                    concat_non_cont<T, dim><<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                        (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                        src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                        dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                        dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
                }
            } else {
                dim3 grid_dim(dst->ne[1], std::min<int64_t>(dst->ne[2], 65535), std::min<int64_t>(dst->ne[3], 65535));
                concat_non_cont<T, dim><<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                    src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                    dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
                    dst->nb[0], dst->nb[1], dst->nb[2], dst->nb[3]);
            }
        };
        switch (dim) {
            case 0:
                launch_kernel(std::integral_constant<int, 0>{});
                break;
            case 1:
                launch_kernel(std::integral_constant<int, 1>{});
                break;
            case 2:
                launch_kernel(std::integral_constant<int, 2>{});
                break;
            case 3:
                launch_kernel(std::integral_constant<int, 3>{});
                break;
            default:
                GGML_ABORT("Invalid dim: %d", dim);
        }
    }
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    GGML_ASSERT(src0->type == src1->type);
    GGML_ASSERT(dst->type  == src0->type);

    if (ggml_is_quantized(src0->type)) {
        if (dim == 3) {
            GGML_ASSERT(ggml_is_contiguous(src0));
            GGML_ASSERT(ggml_is_contiguous(src1));
        } else {
            GGML_ASSERT(ggml_is_contiguous_to_3(src0));
            GGML_ASSERT(ggml_is_contiguous_to_3(src1));
        }
        GGML_ASSERT(src0->ne[0] % ggml_blck_size(src0->type) == 0);
        GGML_ASSERT(src1->ne[0] % ggml_blck_size(src1->type) == 0);

        // if first 3 dimensions are contiguous and ne[0] is multiple of the block size we can concat both tensors as byte tensors
        concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
    } else {
        GGML_ASSERT(ggml_blck_size(src0->type) == 1);

        switch (ggml_type_size(src0->type)) {
            case 1:
                concat_cuda<uint8_t>(src0, src1, dst, dim, stream);
                break;
            case 2:
                concat_cuda<uint16_t>(src0, src1, dst, dim, stream);
                break;
            case 4:
                concat_cuda<uint32_t>(src0, src1, dst, dim, stream);
                break;
            case 8:
                concat_cuda<uint64_t>(src0, src1, dst, dim, stream);
                break;
            default:
                GGML_ABORT("Unsupported type size: %zu", ggml_type_size(src0->type));
        }
    }
}
