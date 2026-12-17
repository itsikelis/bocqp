#ifndef SRC_COMMON_IPM_UTIL_H_
#define SRC_COMMON_IPM_UTIL_H_
// Scalar parts of the IPM shared by the CPU and CUDA backends
// (solver_math.tex, Sec. "Interior Point Method"). Every constraint row has a
// lower and an upper side, each with a multiplier lam and a slack t. A side
// with an infinite bound is inactive: lam = 0, t = 1, and its residuals and
// steps are 0, so it drops out of every sum. The active sides are kept in
// IpmProblem::sides.
#include <cstdint>

#include "bocqp/ipm.h"
#include "common/math_util.h"

namespace bocqp {

// Smallest slack of the initial point (HPIPM's thr0).
constexpr double kIpmInitSlack = 0.1;
// Keep the corrector step only if its gap is at most this multiple of the
// predictor's.
constexpr double kIpmMaxCorrectorGap = 2.0;

// Bits of IpmProblem::sides.
constexpr int8_t kLowerSide = 1;
constexpr int8_t kUpperSide = 2;
constexpr int8_t kNeverMask = 4;  // mask_equal_bounds: was masked before

// mask_equal_bounds: a side is dropped once both products lam * t of the row
// are below kIpmMaskGap. It comes back with kIpmUnmaskValue as multiplier and
// slack, at the latest when the slack of the side kept exceeds kIpmUnmaskSlack.
constexpr double kIpmMaskGap = 1e-4;
constexpr double kIpmUnmaskSlack = 1e-4;
constexpr double kIpmUnmaskValue = 0.1;

// Convergence measures of one iterate (inf-norms, NaN -> inf), the mean
// complementarity gap, and the scales of the relative tolerances.
template <class T>
struct IpmResiduals {
    T stat, eq, ineq, comp, gap;
    T norm_dual, norm_primal;
};

template <class T>
BOCQP_HD bool IsFinite(const IpmResiduals<T>& r) {
    const T inf = T(INFINITY);
    return r.stat < inf && r.eq < inf && r.ineq < inf && r.comp < inf;
}

template <class T>
BOCQP_HD bool IsConverged(const IpmParameters<T>& params,
                          const IpmResiduals<T>& r) {
    return r.stat <= params.tol_stat + params.rel_tol * r.norm_dual &&
           r.eq <= params.tol_eq + params.rel_tol * r.norm_primal &&
           r.ineq <= params.tol_ineq + params.rel_tol * r.norm_primal &&
           r.comp <= params.tol_comp;
}

// lam_min / t_min with the default of the precision.
template <class T>
BOCQP_HD T IpmFloor(T v) {
    if (v > T(0)) return v;
    return sizeof(T) == sizeof(float) ? T(1e-8) : T(1e-16);
}

// tau_min with the default of the precision.
template <class T>
BOCQP_HD T IpmTauMin(const IpmParameters<T>& params) {
    if (params.tau_min > T(0)) return params.tau_min;
    return sizeof(T) == sizeof(float) ? T(0.1) * params.tol_comp : T(1e-16);
}

// Largest step in [0, 1] that keeps v + alpha dv >= 0, for v > 0.
template <class T>
BOCQP_HD T StepToBoundary(T v, T dv) {
    return v + dv < T(0) ? -v / dv : T(1);
}

// Keeps a step that reaches the boundary short of it, by 1 % for short steps
// and by almost nothing for nearly full ones (as HPIPM).
template <class T>
BOCQP_HD T DampStep(T alpha) {
    if (alpha >= T(1)) return alpha;
    return alpha * ((T(1) - alpha) * T(0.99) + alpha * T(0.9999999));
}

// Step of one side from the step of its slack and the right-hand side comp of
// the linearized complementarity t dlam + lam dt = -comp.
template <class T>
BOCQP_HD T MultiplierStep(T lam, T t, T dt, T comp) {
    return -(comp + lam * dt) / t;
}

// mask_equal_bounds for one row with lb == ub. Returns the change in the number
// of active sides. A side dropped earlier comes back when the row moves away
// from its bound (as HPIPM), or is off it by more than tol_ineq although the
// product of the side kept has converged, i.e. the solution wants to leave
// towards the dropped side. Both sides then stay, so that a row cannot drop and
// restore them forever.
template <class T>
BOCQP_HD int UpdateEqualRowMask(const IpmParameters<T>& params, T* lam_l,
                                T* lam_u, T* t_l, T* t_u, int8_t* sides) {
    if (*sides & kNeverMask) return 0;
    if (*sides == (kLowerSide | kUpperSide)) {
        if (!(*lam_l * *t_l < T(kIpmMaskGap) && *lam_u * *t_u < T(kIpmMaskGap)))
            return 0;
        const T net = *lam_l - *lam_u;
        const T floor = IpmFloor(params.lam_min);
        if (net > T(0)) {
            *sides = kLowerSide;
            *lam_l = Max(net, floor);
            *lam_u = T(0);
            *t_u = T(1);
        } else {
            *sides = kUpperSide;
            *lam_u = Max(-net, floor);
            *lam_l = T(0);
            *t_l = T(1);
        }
        return -1;
    }
    const bool lower = *sides == kLowerSide;
    T* lam = lower ? lam_l : lam_u;
    T* lam_off = lower ? lam_u : lam_l;
    const T t = lower ? *t_l : *t_u;
    const bool leaving = t > T(kIpmUnmaskSlack) ||
                         (t > params.tol_ineq && *lam * t <= params.tol_comp);
    if (!leaving) return 0;
    *sides = kLowerSide | kUpperSide | kNeverMask;
    *lam += T(kIpmUnmaskValue);
    *lam_off = T(kIpmUnmaskValue);
    *(lower ? t_u : t_l) = T(kIpmUnmaskValue);
    return 1;
}

}  // namespace bocqp

#endif  // SRC_COMMON_IPM_UTIL_H_
