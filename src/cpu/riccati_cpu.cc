#include "cpu/riccati_single.h"
#include "diffsqp/riccati.h"
#include "eq_check.h"

namespace diffsqp {
namespace cpu {
namespace {

template <class T, bool has_eq>
void Run(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    const int n_h = has_eq ? prob.n_h : 0;
#pragma omp parallel
    {
        RiccatiWork<T, has_eq> w(prob.horizon, prob.n_x, prob.n_u, n_h);

#pragma omp for schedule(static)
        for (int bi = 0; bi < prob.n_batch; ++bi) {
            const size_t i = bi;
            const LqrProblemSingle<T> prob_i = prob.AtBatchIdx(i);
            const LqrSolutionSingle<T> sol_i = sol.AtBatchIdx(prob, i);
            RiccatiBackwardSingle<T, has_eq>(prob_i, sol_i, w);
            RiccatiForwardSingle<T, has_eq>(prob_i, sol_i);
        }
    }
}

}  // namespace
}  // namespace cpu

// Typical Riccati recursion (no constraints), Cholesky on R'.
template <class T>
void RiccatiCpu(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    cpu::Run<T, false>(prob, sol);
}

// Equality-constrained recursion: LU on [R' D^T; D -eps I].
template <class T>
void RiccatiEqCpu(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    CheckEq(prob, sol);
    cpu::Run<T, true>(prob, sol);
}

#define DIFFSQP_INST(T)                                                       \
    template void RiccatiCpu<T>(const LqrProblem<T>&, const LqrSolution<T>&); \
    template void RiccatiEqCpu<T>(const LqrProblem<T>&, const LqrSolution<T>&);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
