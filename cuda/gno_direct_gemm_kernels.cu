#include "nse/gno_device_kernels.h"
#include <cuda_runtime.h>

namespace nse {
namespace {

constexpr uint32_t kGnoCudaGridCap = 65535u;

__global__ void gno_byteplane_direct4_gemm_kernel(GnoDeviceGemmArgs args, uint32_t* status) {
    __shared__ GnoBp4SharedState smem;
    gno_dev::CudaWarpCtx ctx(threadIdx.x & (kGnoWarpSize - 1u));
    for (uint32_t p = blockIdx.x; p < args.num_pages; p += gridDim.x) {
        const bool ok = gno_dev::gno_warp_byteplane_direct4_gemm(ctx, args, p, smem);
        if (threadIdx.x == 0u && status != nullptr) {
            status[p] = ok ? 1u : 0u;
        }
        __syncthreads();
    }
}

__global__ void gno_lowrank_gemm_kernel(GnoDeviceGemmArgs args, GnoDeviceLowRankDesc lr,
                                        uint32_t* status) {
    __shared__ GnoLowRankSharedState smem;
    gno_dev::CudaWarpCtx ctx(threadIdx.x & (kGnoWarpSize - 1u));
    for (uint32_t p = blockIdx.x; p < args.num_pages; p += gridDim.x) {
        const bool ok = gno_dev::gno_warp_lowrank_gemm(ctx, args, lr, p, smem);
        if (threadIdx.x == 0u && status != nullptr) {
            status[p] = ok ? 1u : 0u;
        }
        __syncthreads();
    }
}

__global__ void gno_fused_blocklz_gemm_kernel(GnoDeviceGemmArgs args, uint32_t* status) {
    __shared__ GnoBlockLzSharedState smem;
    gno_dev::CudaWarpCtx ctx(threadIdx.x & (kGnoWarpSize - 1u));
    for (uint32_t p = blockIdx.x; p < args.num_pages; p += gridDim.x) {
        const bool ok = gno_dev::gno_warp_fused_blocklz_gemm(ctx, args, p, smem);
        if (threadIdx.x == 0u && status != nullptr) {
            status[p] = ok ? 1u : 0u;
        }
        __syncthreads();
    }
}

union GnoUnifiedSharedState {
    GnoBp4SharedState bp4;
    GnoLowRankSharedState lr;
    GnoBlockLzSharedState lz;
};
static_assert(sizeof(GnoUnifiedSharedState) <= kGnoMaxSharedBytes,
              "Unified shared state must fit within 48 KiB");

__global__ void gno_direct_gemm_dispatch_kernel(GnoDeviceGemmArgs args, GnoDeviceLowRankDesc lr,
                                                uint32_t* status) {
    __shared__ GnoUnifiedSharedState smem;
    gno_dev::CudaWarpCtx ctx(threadIdx.x & (kGnoWarpSize - 1u));
    for (uint32_t p = blockIdx.x; p < args.num_pages; p += gridDim.x) {
        bool ok = false;
        const uint8_t mode = args.extents[p].codec_mode;
        if (mode == kGnoCodecBytePlaneDirect4) {
            ok = gno_dev::gno_warp_byteplane_direct4_gemm(ctx, args, p, smem.bp4);
        } else if (mode == kGnoCodecLowRankPage) {
            ok = gno_dev::gno_warp_lowrank_gemm(ctx, args, lr, p, smem.lr);
        } else if (mode == kGnoCodecBlockLz) {
            ok = gno_dev::gno_warp_fused_blocklz_gemm(ctx, args, p, smem.lz);
        } else if (mode == kGnoCodecRaw) {
            ok = gno_dev::gno_warp_raw_page_gemm(ctx, args, p, smem.lz.reduce_buf);
        }
        if (threadIdx.x == 0u && status != nullptr) {
            status[p] = ok ? 1u : 0u;
        }
        __syncthreads();
    }
}

} // namespace

bool launch_gno_direct_gemm_cuda(const GnoDeviceGemmArgs& args,
                                 const GnoDeviceLowRankDesc& lr,
                                 uint32_t* d_status,
                                 void* cuda_stream) {
    if (!args.arena_base || !args.extents || !args.X || !args.Y ||
        args.rows == 0u || args.cols == 0u || args.K == 0u || args.num_pages == 0u) {
        return false;
    }
    const uint32_t blocks = (args.num_pages < kGnoCudaGridCap) ? args.num_pages : kGnoCudaGridCap;
    const cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    gno_direct_gemm_dispatch_kernel<<<blocks, kGnoWarpSize, 0, stream>>>(args, lr, d_status);
    return cudaGetLastError() == cudaSuccess;
}

namespace {

union GnoUnifiedSwizzledSharedState {
    GnoBp4SwizzledSharedState bp4;
    GnoLowRankSharedState lr;
    GnoBlockLzCoopSharedState lz;
};
static_assert(sizeof(GnoUnifiedSwizzledSharedState) <= kGnoMaxSharedBytes,
              "Unified swizzled shared state must fit within 48 KiB");

__global__ void gno_byteplane_direct4_swizzled_gemm_kernel(GnoDeviceGemmArgs args,
                                                           uint32_t* status) {
    __shared__ GnoBp4SwizzledSharedState smem;
    gno_dev::CudaWarpCtx ctx(threadIdx.x & (kGnoWarpSize - 1u));
    for (uint32_t p = blockIdx.x; p < args.num_pages; p += gridDim.x) {
        const bool ok = gno_dev::gno_warp_byteplane_direct4_swizzled_gemm(ctx, args, p, smem);
        if (threadIdx.x == 0u && status != nullptr) {
            status[p] = ok ? 1u : 0u;
        }
        __syncthreads();
    }
}

__global__ void gno_fused_blocklz_coop_gemm_kernel(GnoDeviceGemmArgs args, uint32_t* status) {
    __shared__ GnoBlockLzCoopSharedState smem;
    gno_dev::CudaWarpCtx ctx(threadIdx.x & (kGnoWarpSize - 1u));
    for (uint32_t p = blockIdx.x; p < args.num_pages; p += gridDim.x) {
        const bool ok = gno_dev::gno_warp_fused_blocklz_coop_gemm(ctx, args, p, smem);
        if (threadIdx.x == 0u && status != nullptr) {
            status[p] = ok ? 1u : 0u;
        }
        __syncthreads();
    }
}

__global__ void gno_direct_gemm_swizzled_dispatch_kernel(GnoDeviceGemmArgs args,
                                                         GnoDeviceLowRankDesc lr,
                                                         uint32_t* status) {
    __shared__ GnoUnifiedSwizzledSharedState smem;
    gno_dev::CudaWarpCtx ctx(threadIdx.x & (kGnoWarpSize - 1u));
    for (uint32_t p = blockIdx.x; p < args.num_pages; p += gridDim.x) {
        bool ok = false;
        const uint8_t mode = args.extents[p].codec_mode;
        if (mode == kGnoCodecBytePlaneDirect4) {
            ok = gno_dev::gno_warp_byteplane_direct4_swizzled_gemm(ctx, args, p, smem.bp4);
        } else if (mode == kGnoCodecLowRankPage) {
            ok = gno_dev::gno_warp_lowrank_gemm(ctx, args, lr, p, smem.lr);
        } else if (mode == kGnoCodecBlockLz) {
            ok = gno_dev::gno_warp_fused_blocklz_coop_gemm(ctx, args, p, smem.lz);
        } else if (mode == kGnoCodecRaw) {
            ok = gno_dev::gno_warp_raw_page_gemm(ctx, args, p, smem.lr.reduce_buf);
        }
        if (threadIdx.x == 0u && status != nullptr) {
            status[p] = ok ? 1u : 0u;
        }
        __syncthreads();
    }
}

__global__ void gno_shared_basis_lowrank_batch_gemm_kernel(GnoDeviceLowRankBatchArgs batch,
                                                           GnoDeviceLowRankDesc lr,
                                                           uint32_t num_pages,
                                                           uint32_t* status) {
    __shared__ GnoLowRankBatchSharedState smem;
    gno_dev::CudaWarpCtx ctx(threadIdx.x & (kGnoWarpSize - 1u));
    for (uint32_t p = blockIdx.x; p < num_pages; p += gridDim.x) {
        const bool ok = gno_dev::gno_warp_shared_basis_lowrank_batch_gemm(ctx, batch, lr, p, smem);
        if (threadIdx.x == 0u && status != nullptr) {
            status[p] = ok ? 1u : 0u;
        }
        __syncthreads();
    }
}

} // namespace

bool launch_gno_direct_gemm_swizzled_cuda(const GnoDeviceGemmArgs& args,
                                          const GnoDeviceLowRankDesc& lr,
                                          uint32_t* d_status,
                                          void* cuda_stream) {
    if (!args.arena_base || !args.extents || !args.X || !args.Y ||
        args.rows == 0u || args.cols == 0u || args.K == 0u || args.num_pages == 0u) {
        return false;
    }
    const uint32_t blocks = (args.num_pages < kGnoCudaGridCap) ? args.num_pages : kGnoCudaGridCap;
    const cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    gno_direct_gemm_swizzled_dispatch_kernel<<<blocks, kGnoWarpSize, 0, stream>>>(args, lr, d_status);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gno_shared_basis_lowrank_batch_cuda(const GnoDeviceLowRankBatchArgs& batch,
                                                const GnoDeviceLowRankDesc& lr,
                                                uint32_t num_pages,
                                                uint32_t* d_status,
                                                void* cuda_stream) {
    if (!batch.objects || !batch.X || batch.num_objects == 0u ||
        batch.rows == 0u || batch.cols == 0u || batch.K == 0u || num_pages == 0u) {
        return false;
    }
    const uint32_t blocks = (num_pages < kGnoCudaGridCap) ? num_pages : kGnoCudaGridCap;
    const cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    gno_shared_basis_lowrank_batch_gemm_kernel<<<blocks, kGnoWarpSize, 0, stream>>>(
        batch, lr, num_pages, d_status);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace nse
