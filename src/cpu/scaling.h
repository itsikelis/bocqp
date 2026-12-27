#ifndef SRC_CPU_SCALING_H_
#define SRC_CPU_SCALING_H_
// Ruiz equilibration of one batch item (docs/ruiz_math.tex). `Problem` is
// AdmmProblem or IpmProblem.
#include <algorithm>
#include <cmath>

#include "common/scaling_util.h"

namespace bocqp {
namespace cpu {

// Cost scale (10) for the current scales of the variables.
template <class T, template <class, bool> class Problem>
T CostScale(const Problem<T, false>& prob) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
    const QpScaling<T>& s = prob.scaling;
    T sum = T(0), linear = T(0);
    for (int idx = n_x; idx < (horizon + 1) * n_x; ++idx) {
        sum += CostNormX(prob, idx / n_x, idx % n_x);
        linear = std::max(linear, std::abs(prob.q[idx]) * s.x[idx]);
    }
    for (int idx = 0; idx < horizon * n_u; ++idx) {
        sum += CostNormU(prob, idx / n_u, idx % n_u);
        linear = std::max(linear, std::abs(prob.r[idx]) * s.u[idx]);
    }
    const T n_columns = std::max(T(1), T(horizon) * T(n_x + n_u));
    const T norm = std::max(sum / n_columns, linear);
    return IsScalable(norm) ? T(1) / norm : T(1);
}

// Algorithm 1: writes prob.scaling. Leaves all scales at 1 if n_iter is 0.
// Overwrites the buffers of `norms`.
template <class T, template <class, bool> class Problem>
void Equilibrate(const Problem<T, false>& prob, int n_iter, bool scale_cost,
                 const KktRowNorms<T>& norms) {
    InitScales(prob, 0, 1);
    if (n_iter <= 0) return;
    for (int it = 0; it < n_iter; ++it) {
        ComputeRowNorms(prob, norms, 0, 1);
        UpdateScales(prob, norms, 0, 1);
        if (scale_cost) *prob.scaling.cost = CostScale(prob);
    }
    RoundScales(prob, 0, 1);
}

}  // namespace cpu
}  // namespace bocqp

#endif  // SRC_CPU_SCALING_H_
