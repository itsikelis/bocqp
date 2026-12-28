#ifndef SRC_CPU_SCALING_H_
#define SRC_CPU_SCALING_H_
// Ruiz equilibration of one batch item (docs/ruiz_math.tex). `Problem` is
// AdmmProblem or IpmProblem.
#include "common/scaling_util.h"

namespace bocqp {
namespace cpu {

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
        if (scale_cost)
            *prob.scaling.cost = CostScale(prob, ComputeCostNorms(prob, 0, 1));
    }
    RoundScales(prob, 0, 1);
}

}  // namespace cpu
}  // namespace bocqp

#endif  // SRC_CPU_SCALING_H_
