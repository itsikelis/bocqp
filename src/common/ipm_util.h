#ifndef SRC_COMMON_IPM_UTIL_H_
#define SRC_COMMON_IPM_UTIL_H_
// Scalar parts of the IPM (docs/ipm_riccati_math.tex), for one bound of one
// constraint row with slack s and multiplier ksi. A bound that is not in use
// has s = 1, ksi = 0 and zero residuals. Its weight and steps are then zero, so
// it drops out of every sum and minimum.
#include <cstdint>

#include "bocqp/ipm.h"
#include "common/math_util.h"

namespace bocqp {

// Bits of IpmProblem::sides.
constexpr uint32_t kLowerSide = 1;
constexpr uint32_t kUpperSide = 2;

// 1 / (s + delta ksi). The weight (7) of the bound is ksi times this, and
// Theta r / ksi in (8) and (9) is r times this, which stays finite when the
// multiplier vanishes.
template <class T>
BOCQP_HD T InverseSlack(T s, T ksi, T delta) {
    return T(1) / (s + delta * ksi);
}

// Theta (e + r / ksi), with e the residual of the bound (or its value after the
// step) and r the complementarity residual, both with the sign of the bound.
template <class T>
BOCQP_HD T WeightedResidual(T s, T ksi, T delta, T e, T r) {
    return (ksi * e + r) * InverseSlack(s, ksi, delta);
}

// Smallest of acc and the step length that takes v to zero.
template <class T>
BOCQP_HD T StepToBoundary(T acc, T v, T dv) {
    return dv < T(0) ? Min(acc, -v / dv) : acc;
}

}  // namespace bocqp

#endif  // SRC_COMMON_IPM_UTIL_H_
