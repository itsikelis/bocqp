#include "cpu/riccati_item.h"
#include "diffsqp/riccati.h"
#include "eq_check.h"

namespace diffsqp {
namespace cpu_detail {
namespace {

template <class T, bool has_eq>
void Run(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    const int n_h = has_eq ? prob.n_h : 0;
#pragma omp parallel
    {
        RiccatiWork<T, has_eq> w(prob.horizon, prob.n_x, prob.n_u, n_h);

#pragma omp for schedule(static)
        for (int bi = 0; bi < prob.n_batch; ++bi) {
            const Item<T> item(prob, sol, static_cast<size_t>(bi));
            EqItem<T> eq;
            if constexpr (has_eq)
                eq = EqItem<T>(prob, sol, static_cast<size_t>(bi));
            RiccatiBackwardItem<T, has_eq>(prob, item, eq, w);
            RiccatiForwardItem<T, has_eq>(prob, item, eq);
        }
    }
}

}  // namespace
}  // namespace cpu_detail

// Typical Riccati recursion (no constraints), Cholesky on R'.
template <class T>
void RiccatiCpu(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    cpu_detail::Run<T, false>(prob, sol);
}

// Equality-constrained recursion: LU on [R' D^T; D -eps I].
template <class T>
void RiccatiEqCpu(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    CheckEq(prob, sol);
    cpu_detail::Run<T, true>(prob, sol);
}

#define DIFFSQP_INST(T)                                                       \
    template void RiccatiCpu<T>(const LqrProblem<T>&, const LqrSolution<T>&); \
    template void RiccatiEqCpu<T>(const LqrProblem<T>&, const LqrSolution<T>&);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
