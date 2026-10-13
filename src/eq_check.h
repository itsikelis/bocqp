#ifndef SRC_EQ_CHECK_H_
#define SRC_EQ_CHECK_H_
#include <stdexcept>

#include "diffsqp/riccati.h"

namespace diffsqp {

// Host-side check of the equality-constraint fields, run by the *Eq* entry
// points before launching the equality-constrained recursion.
template <class T>
void CheckEq(const LqrProblem<T>& prob, const LqrSolution<T>& sol) {
    if (prob.n_h < 1 || prob.n_h > prob.n_u)
        throw std::invalid_argument("need 1 <= n_h <= n_u");
    if (!prob.C || !prob.D || !prob.d || !sol.Knu || !sol.knu || !sol.nu)
        throw std::invalid_argument(
            "equality-constrained solve needs C, D, d, Knu, knu, nu");
}

}  // namespace diffsqp

#endif  // SRC_EQ_CHECK_H_
