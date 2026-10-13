#ifndef SRC_CUDA_LAUNCH_CUH_
#define SRC_CUDA_LAUNCH_CUH_
// Launch helper for the one-block-per-batch-item kernels, and the device-side
// access to the per-block scratch it sets up.
#include <algorithm>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace diffsqp {
namespace cuda {

inline void CudaCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(e));
}

// Per-item scratch sizes are rounded up so every item's slice stays 16-byte
// aligned.
inline size_t Align16(size_t bytes) {
    return (bytes + 15) & ~static_cast<size_t>(15);
}

// Launches `kernel<<<n_batch, ...>>>(args..., gscratch, item_bytes)`. Each
// block gets `item_bytes` of scratch: in shared memory when it fits (opting in
// above 48 KiB), otherwise in a stream-ordered global allocation (gscratch !=
// nullptr, item i at gscratch + i*item_bytes).
template <class... KArgs, class... Args>
void LaunchPerItem(void (*kernel)(KArgs...), int n_batch, size_t item_bytes,
                   int n_dim, cudaStream_t stream, const char* what,
                   const Args&... args) {
    item_bytes = Align16(item_bytes);
    int dev = 0, optin = 0;
    CudaCheck(cudaGetDevice(&dev), "cudaGetDevice");
    CudaCheck(cudaDeviceGetAttribute(
                  &optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev),
              "cudaDeviceGetAttribute");

    unsigned char* gscratch = nullptr;
    size_t smem = 0;
    if (item_bytes <= 48 * 1024) {
        smem = item_bytes;
    } else if (item_bytes <= static_cast<size_t>(optin)) {
        CudaCheck(cudaFuncSetAttribute(
                      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                      static_cast<int>(item_bytes)),
                  "cudaFuncSetAttribute");
        smem = item_bytes;
    } else {
        CudaCheck(
            cudaMallocAsync(reinterpret_cast<void**>(&gscratch),
                            static_cast<size_t>(n_batch) * item_bytes, stream),
            "cudaMallocAsync scratch");
    }

    const int n_threads =
        std::min(256, std::max(32, ((n_dim * n_dim + 31) / 32) * 32));
    kernel<<<n_batch, n_threads, smem, stream>>>(args..., gscratch, item_bytes);
    const cudaError_t e = cudaGetLastError();
    if (gscratch) cudaFreeAsync(gscratch, stream);
    CudaCheck(e, what);
}

// This block's scratch slice of `item_bytes`, as laid out by LaunchPerItem:
// dynamic shared memory, or the block's part of `gscratch` when that is set.
__device__ inline void* BlockScratch(unsigned char* gscratch,
                                     size_t item_bytes) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    return gscratch ? gscratch + blockIdx.x * item_bytes : smem_raw;
}

}  // namespace cuda
}  // namespace diffsqp

#endif  // SRC_CUDA_LAUNCH_CUH_
