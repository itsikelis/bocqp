#ifndef SRC_EQ_CHECK_H_
#define SRC_EQ_CHECK_H_
#include <stdexcept>

#include "diffsqp/qp.h"
#include "diffsqp/riccati.h"

namespace diffsqp {

// Host-side checks of the equality-constraint fields, run by the *Eq* entry
// points before launching the equality-constrained recursion. `Problem` is
// LqrProblem or QpProblem.
template <class Problem>
void CheckEqProblem(const Problem& prob) {
    if (prob.n_h < 1 || prob.n_h > prob.n_u)
        throw std::invalid_argument("need 1 <= n_h <= n_u");
    if (!prob.C || !prob.D || !prob.d)
        throw std::invalid_argument("equality-constrained solve needs C, D, d");
}

template <class T>
void CheckEq(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    CheckEqProblem(prob);
    if (!sol.Knu || !sol.knu || !sol.nu)
        throw std::invalid_argument(
            "equality-constrained solve needs Knu, knu, nu");
}

template <class T>
void CheckEq(const QpProblem<T>& prob, const QpSolution<T>& sol) {
    CheckEqProblem(prob);
    if (!sol.nu)
        throw std::invalid_argument("equality-constrained solve needs nu");
}

}  // namespace diffsqp

#endif  // SRC_EQ_CHECK_H_
