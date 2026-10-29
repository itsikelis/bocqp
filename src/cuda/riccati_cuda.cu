#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "bsqp/riccati.h"
#include "cuda/launch.cuh"
#include "cuda/riccati_single.cuh"

namespace bsqp {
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

template <class T>
void RunBackward(const RiccatiBatch<T>& r, cudaStream_t stream) {
    LaunchPerItem(BackwardKernel<T>, r.n_batch, bytes,
                  std::max(static_cast<int>(prob.n_x), n_ext), stream,
                  "riccati kernel launch", params, prob, sol);
}

template <class T>
void RunForward(const RiccatiBatch<T>& r, cudaStream_t stream) {
    LaunchPerItem(ForwardKernel<T>, r.n_batch, bytes,
                  std::max(static_cast<int>(prob.n_x), n_ext), stream,
                  "riccati kernel launch", params, prob, sol);
}

// One block per batch item; no scratch, the state lives in `r`.
template <class T>
void RunBackwardLinear(const RiccatiBatch<T>& r, cudaStream_t stream) {
    int dev = 0;
    CudaCheck(cudaGetDevice(&dev), "cudaGetDevice");
    const int n_dim = static_cast<int>(std::max(r.n_x, r.n_u + r.n_h));
    const int n_threads = ThreadsPerItem(BackwardLinearKernel<T>,
                                         static_cast<int>(r.n_batch), n_dim,
                                         0, dev);
    BackwardLinearKernel<T><<<r.n_batch, n_threads, 0, stream>>>(r);
    CudaCheck(cudaGetLastError(), "riccati backward linear kernel launch");
}

}  // namespace
}  // namespace cuda

template <class T>
void RiccatiBackwardBatch(const RiccatiBatch<T>& r, cudaStream_t stream) {
    // CheckEq(prob, sol);
    return cuda::RunBackward<T>(r, stream)
}

template <class T>
void RiccatiForwardBatch(const RiccatiBatch<T>& r, cudaStream_t stream) {
    // CheckEq(prob, sol);
    return cuda::RunForward<T>(r, stream)
}

template <class T>
void RiccatiBackwardLinearBatch(const RiccatiBatch<T>& r, cudaStream_t stream) {
    return cuda::RunBackwardLinear<T>(r, stream);
}

template <class T>
RiccatiBatch<T> MakeRiccatiCuda(size_t n_batch, size_t horizon, size_t n_x,
                                size_t n_u, size_t n_h) {
    if (n_h > n_u) throw std::invalid_argument("need n_h <= n_u");
    // Value-initialized: every array starts as nullptr, so FreeRiccatiCuda
    // can clean up after a failed allocation.
    RiccatiBatch<T> r{};
    r.n_batch = n_batch;
    r.horizon = horizon;
    r.n_x = n_x;
    r.n_u = n_u;
    r.n_h = n_h;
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

#define BSQP_INST(T)                                                        \
    template void Riccati<T>(const LqrParameters<T>&, const LqrProblem<T>&, \
                             const LqrSolution<T>&, cudaStream_t);          \
    template void RiccatiBackwardLinearBatch<T>(const RiccatiBatch<T>&,     \
                                                cudaStream_t);              \
    template RiccatiBatch<T> MakeRiccatiCuda<T>(size_t, size_t, size_t,     \
                                                size_t, size_t);            \
    template void FreeRiccatiCuda<T>(RiccatiBatch<T>&);
BSQP_INST(float)
BSQP_INST(double)
#undef BSQP_INST

}  // namespace bsqp
