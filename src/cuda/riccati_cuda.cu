#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "bocqp/riccati.h"
#include "common/riccati_util.h"
#include "cuda/launch.cuh"
#include "cuda/riccati_single.cuh"

namespace bocqp {
namespace cuda {
namespace {

template <class T>
__global__ void FactorizeKernel(RiccatiBatch<T> r) {
    const RiccatiItem<T> r_i = r.Item(blockIdx.x);
    const RiccatiStatus status = RiccatiFactorize<T>(r_i);
    if (threadIdx.x == 0) *r_i.status = static_cast<int32_t>(status);
}

template <class T>
__global__ void SolveKernel(RiccatiBatch<T> r) {
    const RiccatiItem<T> r_i = r.Item(blockIdx.x);
    const bool skip = FactorizationFailed(*r_i.status);
    __syncthreads();  // every thread has read the status
    if (skip) return;
    const RiccatiStatus status = RiccatiSolve<T>(r_i);
    if (threadIdx.x == 0) *r_i.status = static_cast<int32_t>(status);
}

// Launches `kernel` with one block per batch item. No scratch: the state lives
// in `r`. The block size is set by ThreadsPerItem.
template <class T>
void Launch(void (*kernel)(RiccatiBatch<T>), const RiccatiBatch<T>& r,
            cudaStream_t stream, const char* what) {
    if (r.n_batch == 0) return;
    int dev = 0;
    CudaCheck(cudaGetDevice(&dev), "cudaGetDevice");
    const int n_dim = static_cast<int>(r.n_x + r.n_u);
    const int n_threads =
        ThreadsPerItem(kernel, static_cast<int>(r.n_batch), n_dim, 0, dev);
    kernel<<<r.n_batch, n_threads, 0, stream>>>(r);
    CudaCheck(cudaGetLastError(), what);
}

}  // namespace
}  // namespace cuda

template <class T>
void RiccatiFactorizeBatch(const RiccatiBatch<T>& r, cudaStream_t stream) {
    cuda::Launch(cuda::FactorizeKernel<T>, r, stream,
                 "riccati factorize kernel launch");
}

template <class T>
void RiccatiSolveBatch(const RiccatiBatch<T>& r, cudaStream_t stream) {
    cuda::Launch(cuda::SolveKernel<T>, r, stream,
                 "riccati solve kernel launch");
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
        auto allocate = [](auto& ptr, size_t n) {
            using Ptr = std::remove_reference_t<decltype(ptr)>;
            using U = std::remove_pointer_t<Ptr>;
            if (n == 0) return;
            void* p = nullptr;
            cuda::CudaCheck(cudaMalloc(&p, n * sizeof(U)), "cudaMalloc");
            ptr = static_cast<Ptr>(p);
            cuda::CudaCheck(cudaMemset(p, 0, n * sizeof(U)), "cudaMemset");
        };
        ForEachRiccatiArray(r, allocate);
        ForEachCudaFactorsArray(r, allocate);
    } catch (...) {
        FreeRiccatiCuda(r);
        throw;
    }
    return r;
}

template <class T>
void FreeRiccatiCuda(RiccatiBatch<T>& r) {
    auto release = [](auto& ptr, size_t) {
        cudaFree(ptr);
        ptr = nullptr;
    };
    ForEachRiccatiArray(r, release);
    ForEachCudaFactorsArray(r, release);
}

#define BOCQP_INST(T)                                                         \
    template void RiccatiFactorizeBatch<T>(const RiccatiBatch<T>&,            \
                                           cudaStream_t);                     \
    template void RiccatiSolveBatch<T>(const RiccatiBatch<T>&, cudaStream_t); \
    template RiccatiBatch<T> MakeRiccatiCuda<T>(size_t, size_t, size_t,       \
                                                size_t, size_t, size_t);      \
    template void FreeRiccatiCuda<T>(RiccatiBatch<T>&);
BOCQP_INST(float)
BOCQP_INST(double)
#undef BOCQP_INST

}  // namespace bocqp
