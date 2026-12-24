#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "bocqp/riccati.h"
#include "cuda/launch.cuh"
#include "cuda/riccati_single.cuh"

namespace bocqp {
namespace cuda {
namespace {

template <class T>
__global__ void BackwardKernel(RiccatiBatch<T> r) {
    const size_t i = blockIdx.x;
    const RiccatiItem<T> r_i = r.Item(i);
    RiccatiBackwardItem<T>(r_i);
}

template <class T>
__global__ void ForwardKernel(RiccatiBatch<T> r) {
    const size_t i = blockIdx.x;
    const RiccatiItem<T> r_i = r.Item(i);
    RiccatiForwardItem<T>(r_i);
}

template <class T>
__global__ void BackwardLinearKernel(RiccatiBatch<T> r) {
    const size_t i = blockIdx.x;
    const RiccatiItem<T> r_i = r.Item(i);
    RiccatiBackwardLinearItem<T>(r_i);
}

// Launches `kernel` with one block per batch item. No scratch: the state lives
// in `r`. The block size is set by ThreadsPerItem.
template <class T>
void Launch(void (*kernel)(RiccatiBatch<T>), const RiccatiBatch<T>& r,
            cudaStream_t stream, const char* what) {
    if (r.n_batch == 0) return;
    int dev = 0;
    CudaCheck(cudaGetDevice(&dev), "cudaGetDevice");
    const int n_dim = static_cast<int>(std::max(r.n_x, r.n_u + r.n_h));
    const int n_threads =
        ThreadsPerItem(kernel, static_cast<int>(r.n_batch), n_dim, 0, dev);
    kernel<<<r.n_batch, n_threads, 0, stream>>>(r);
    CudaCheck(cudaGetLastError(), what);
}

}  // namespace
}  // namespace cuda

template <class T>
void RiccatiBackwardBatch(const RiccatiBatch<T>& r, cudaStream_t stream) {
    cuda::Launch(cuda::BackwardKernel<T>, r, stream,
                 "riccati backward kernel launch");
}

template <class T>
void RiccatiForwardBatch(const RiccatiBatch<T>& r, cudaStream_t stream) {
    cuda::Launch(cuda::ForwardKernel<T>, r, stream,
                 "riccati forward kernel launch");
}

template <class T>
void RiccatiBackwardLinearBatch(const RiccatiBatch<T>& r, cudaStream_t stream) {
    cuda::Launch(cuda::BackwardLinearKernel<T>, r, stream,
                 "riccati backward linear kernel launch");
}

template <class T>
RiccatiBatch<T> MakeRiccatiCuda(size_t n_batch, size_t horizon, size_t n_x,
                                size_t n_u, size_t n_h, size_t n_h_K) {
    if (n_h > n_x + n_u) throw std::invalid_argument("need n_h <= n_x + n_u");
    if (n_h_K > n_x) throw std::invalid_argument("need n_h_K <= n_x");
    // Value-initialized: every array starts as nullptr, so FreeRiccatiCuda
    // can clean up after a failed allocation.
    RiccatiBatch<T> r{};
    r.n_batch = n_batch;
    r.horizon = horizon;
    r.n_x = n_x;
    r.n_u = n_u;
    r.n_h = n_h;
    r.n_h_K = n_h_K;
    try {
        ForEachRiccatiArray(r, [](auto& ptr, size_t n) {
            using Ptr = std::remove_reference_t<decltype(ptr)>;
            using U = std::remove_pointer_t<Ptr>;
            if (n == 0) return;
            void* p = nullptr;
            cuda::CudaCheck(cudaMalloc(&p, n * sizeof(U)), "cudaMalloc");
            ptr = static_cast<Ptr>(p);
            cuda::CudaCheck(cudaMemset(p, 0, n * sizeof(U)), "cudaMemset");
        });
    } catch (...) {
        FreeRiccatiCuda(r);
        throw;
    }
    return r;
}

template <class T>
void FreeRiccatiCuda(RiccatiBatch<T>& r) {
    ForEachRiccatiArray(r, [](auto& ptr, size_t) {
        cudaFree(ptr);
        ptr = nullptr;
    });
}

#define BOCQP_INST(T)                                                    \
    template void RiccatiBackwardBatch<T>(const RiccatiBatch<T>&,        \
                                          cudaStream_t);                 \
    template void RiccatiForwardBatch<T>(const RiccatiBatch<T>&,         \
                                         cudaStream_t);                  \
    template void RiccatiBackwardLinearBatch<T>(const RiccatiBatch<T>&,  \
                                                cudaStream_t);           \
    template RiccatiBatch<T> MakeRiccatiCuda<T>(size_t, size_t, size_t,  \
                                                size_t, size_t, size_t); \
    template void FreeRiccatiCuda<T>(RiccatiBatch<T>&);
BOCQP_INST(float)
BOCQP_INST(double)
#undef BOCQP_INST

}  // namespace bocqp
