#ifndef SRC_CUDA_LAUNCH_CUH_
#define SRC_CUDA_LAUNCH_CUH_
// Error checking and block-size selection for the one-block-per-batch-item
// kernels.
#include <algorithm>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace bocqp {
namespace cuda {

inline void CudaCheck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(e));
}

// Threads per block for `n_batch` items of `kernel`. The kernels stride their
// loops by blockDim.x, so any multiple of 32 is valid. More threads shorten an
// item (the factorization's products have up to n_dim^2 entries), but each
// thread holds many registers, so large blocks leave few items resident per
// SM. Take the largest block (up to n_dim^2 threads, at most 256) with which
// the whole batch is resident at once; when none is, the one with the most
// items in flight.
template <class Kernel>
int ThreadsPerItem(Kernel kernel, int n_batch, int n_dim, size_t smem,
                   int dev) {
    int n_sm = 0;
    CudaCheck(
        cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev),
        "cudaDeviceGetAttribute");
    const int max_threads =
        std::min(256, std::max(32, ((n_dim * n_dim + 31) / 32) * 32));
    int fit = 0, busiest = 32, busiest_items = 0;
    for (int n_threads = 32; n_threads <= max_threads; n_threads += 32) {
        int blocks_per_sm = 0;
        CudaCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                      &blocks_per_sm, kernel, n_threads, smem),
                  "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        const int items = blocks_per_sm * n_sm;
        if (items >= n_batch) fit = n_threads;
        if (items > busiest_items) {
            busiest = n_threads;
            busiest_items = items;
        }
    }
    return fit > 0 ? fit : busiest;
}

}  // namespace cuda
}  // namespace bocqp

#endif  // SRC_CUDA_LAUNCH_CUH_
