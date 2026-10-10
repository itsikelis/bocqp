#pragma once
// Host-side launch helper for the one-block-per-batch-item kernels.
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace diffsqp {
namespace cuda_detail {

inline void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Per-item scratch sizes are rounded up so every item's slice stays 16-byte aligned.
inline size_t align16(size_t bytes) { return (bytes + 15) & ~size_t(15); }

// Launches `kernel<<<n_batch, ...>>>(args..., gscratch, item_bytes)`. Each block gets
// `item_bytes` of scratch: in shared memory when it fits (opting in above 48 KiB), otherwise
// in a stream-ordered global allocation (gscratch != nullptr, item i at gscratch + i*item_bytes).
template <class... KArgs, class... Args>
void launch_per_item(void (*kernel)(KArgs...), int n_batch, size_t item_bytes, int n_dim,
                     cudaStream_t stream, const char* what, const Args&... args) {
  item_bytes = align16(item_bytes);
  int dev = 0, optin = 0;
  cuda_check(cudaGetDevice(&dev), "cudaGetDevice");
  cuda_check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev),
             "cudaDeviceGetAttribute");

  unsigned char* gscratch = nullptr;
  size_t smem = 0;
  if (item_bytes <= 48 * 1024) {
    smem = item_bytes;
  } else if (item_bytes <= (size_t)optin) {
    cuda_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)item_bytes),
               "cudaFuncSetAttribute");
    smem = item_bytes;
  } else {
    cuda_check(cudaMallocAsync(reinterpret_cast<void**>(&gscratch), (size_t)n_batch * item_bytes, stream),
               "cudaMallocAsync scratch");
  }

  const int n_threads = std::min(256, std::max(32, ((n_dim * n_dim + 31) / 32) * 32));
  kernel<<<n_batch, n_threads, smem, stream>>>(args..., gscratch, item_bytes);
  const cudaError_t e = cudaGetLastError();
  if (gscratch) cudaFreeAsync(gscratch, stream);
  cuda_check(e, what);
}

}  // namespace cuda_detail
}  // namespace diffsqp
