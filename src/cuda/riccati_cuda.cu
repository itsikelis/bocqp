#include <algorithm>

#include "cuda/launch.cuh"
#include "cuda/riccati_single.cuh"
#include "diffsqp/riccati.h"
#include "eq_check.h"

namespace diffsqp {
namespace cuda {
namespace {

// One block per batch item. Scratch: RiccatiScratchSize T's, then n_ext pivots
// (has_eq only).
template <class T, bool has_eq>
__global__ void RiccatiKernel(LqrParameters<T> params, LqrProblem<T> prob,
                              LqrSolution<T> sol, unsigned char* gscratch,
                              size_t item_bytes) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const size_t i = blockIdx.x;
    const LqrProblemSingle<T> prob_i = prob.AtBatchIdx(i);
    const LqrSolutionSingle<T> sol_i = sol.AtBatchIdx(prob, i);
    const int n_ext = prob.n_u + (has_eq ? prob.n_h : 0);

    T* scr =
        reinterpret_cast<T*>(gscratch ? gscratch + i * item_bytes : smem_raw);
    int* piv = reinterpret_cast<int*>(
        scr + RiccatiScratchSize(prob.n_x, prob.n_u, n_ext));
    RiccatiBackwardSingle<T, has_eq>(params, prob_i, sol_i, scr, nullptr, piv);
    RiccatiForwardSingle<T, has_eq>(prob_i, sol_i);
}

template <class T, bool has_eq>
void Run(const LqrParameters<T>& params, const LqrProblem<T>& prob,
         const LqrSolution<T>& sol, void* stream) {
    const int n_h = has_eq ? prob.n_h : 0;
    const int n_ext = prob.n_u + n_h;
    const size_t bytes =
        RiccatiScratchSize(prob.n_x, prob.n_u, n_ext) * sizeof(T) +
        (has_eq ? n_ext * sizeof(int) : 0);
    LaunchPerItem(RiccatiKernel<T, has_eq>, prob.n_batch, bytes,
                  std::max(static_cast<int>(prob.n_x), n_ext),
                  static_cast<cudaStream_t>(stream), "riccati kernel launch",
                  params, prob, sol);
}

}  // namespace
}  // namespace cuda

template <class T>
void RiccatiCuda(const LqrParameters<T>& params, const LqrProblem<T>& prob,
                 const LqrSolution<T>& sol, void* stream) {
    cuda::Run<T, false>(params, prob, sol, stream);
}

template <class T>
void RiccatiEqCuda(const LqrParameters<T>& params, const LqrProblem<T>& prob,
                   const LqrSolution<T>& sol, void* stream) {
    CheckEq(prob, sol);
    cuda::Run<T, true>(params, prob, sol, stream);
}

#define DIFFSQP_INST(T)                                                       \
    template void RiccatiCuda<T>(const LqrParameters<T>&,                     \
                                 const LqrProblem<T>&, const LqrSolution<T>&, \
                                 void*);                                      \
    template void RiccatiEqCuda<T>(const LqrParameters<T>&,                   \
                                   const LqrProblem<T>&,                      \
                                   const LqrSolution<T>&, void*);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
