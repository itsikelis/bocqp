#include <vector>

#include "cpu/riccati_single.h"
#include "diffsqp/riccati.h"
#include "eq_check.h"

namespace diffsqp {
namespace cpu {
namespace {

template <class T, bool has_eq>
void Run(const LqrParameters<T>& params, const LqrProblem<T>& prob,
         const LqrSolution<T>& sol) {
    const int n_x = prob.n_x, n_u = prob.n_u,
              n_ext = n_u + (has_eq ? prob.n_h : 0);
#pragma omp parallel
    {
        std::vector<unsigned char> slice(
            RiccatiState<T>::Bytes(n_x, n_u, n_ext, has_eq));
        const RiccatiState<T> state(slice.data(), n_x, n_u, n_ext);

#pragma omp for schedule(static)
        for (size_t i = 0; i < prob.n_batch; ++i) {
            const LqrProblemSingle<T> prob_i = prob.AtBatchIdx(i);
            const LqrSolutionSingle<T> sol_i = sol.AtBatchIdx(prob, i);
            RiccatiBackwardSingle<T, has_eq>(params, prob_i, sol_i, state);
            RiccatiForwardSingle<T, has_eq>(prob_i, sol_i);
        }
    }
}

}  // namespace
}  // namespace cpu

// Typical Riccati recursion (no constraints), Cholesky on R'.
template <class T>
void RiccatiCpu(const LqrParameters<T>& params, const LqrProblem<T>& prob,
                const LqrSolution<T>& sol) {
    cpu::Run<T, false>(params, prob, sol);
}

// Equality-constrained recursion: LU on [R' D^T; D -eps I].
template <class T>
void RiccatiEqCpu(const LqrParameters<T>& params, const LqrProblem<T>& prob,
                  const LqrSolution<T>& sol) {
    CheckEq(prob, sol);
    cpu::Run<T, true>(params, prob, sol);
}

#define DIFFSQP_INST(T)                                                        \
    template void RiccatiCpu<T>(const LqrParameters<T>&, const LqrProblem<T>&, \
                                const LqrSolution<T>&);                        \
    template void RiccatiEqCpu<T>(                                             \
        const LqrParameters<T>&, const LqrProblem<T>&, const LqrSolution<T>&);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
