#ifndef SRC_COMMON_RESIDUALS_H_
#define SRC_COMMON_RESIDUALS_H_
// Residuals of the KKT conditions and the convergence check shared by the ADMM
// and the IPM, on the CPU and in CUDA device code. CalculateResiduals in
// cpu/qp_common.h and cuda/qp_common.cuh evaluates them.
#include "common/math_util.h"

namespace bocqp {

// Residuals of the original QP at one iterate (inf-norms, NaN -> inf), with the
// scales of the relative tolerance:
//   dual      = |H v + q + A^T y|,   scale_dual = max(|H v|, |q|, |A^T y|),
//   prim_eq   = |A x + B u + b - x_next|, |C x + D u + d|, |C_K x_H + d_K|,
//               scale_prim_eq = max(|x|, |u|),
//   prim_ineq = |M x + N u - z|,     scale_prim_ineq = max(|M x + N u|, |z|),
//               z in [lb - n, ub - n] being the slack of the ADMM, or
//               lb - n + s_l and ub - n - s_u in the IPM,
//   gap       = mean of multiplier * slack. 0 in the ADMM, whose projection
//               makes ksi and z complementary.
template <class T>
struct Residuals {
    T dual, prim_eq, prim_ineq, gap;
    T scale_dual, scale_prim_eq, scale_prim_ineq;
};

// The primal-dual point at which the residuals are evaluated, with the layouts
// of the solution fields of AdmmProblem and IpmProblem.
template <class T>
struct KktPoint {
    const T *x, *u, *mu, *nu, *nu_K, *ksi;
};

// The constant terms of the residuals, with the layouts of the problem fields.
template <class T>
struct KktOffsets {
    const T *q, *r, *b, *d, *d_K;
};

// Where to write the residual of every row, with the layouts of KktOffsets; all
// nullptr when only the norms are needed.
template <class T>
struct KktRows {
    T *x, *u, *b, *d, *d_K;
};

template <class T>
BOCQP_HD bool IsFinite(const Residuals<T>& r) {
    const T inf = T(INFINITY);
    return r.dual < inf && r.prim_eq < inf && r.prim_ineq < inf && r.gap < inf;
}

template <class T>
BOCQP_HD bool IsConverged(T abs_tol, T rel_tol, const Residuals<T>& r) {
    return r.dual <= abs_tol + rel_tol * r.scale_dual &&
           r.prim_eq <= abs_tol + rel_tol * r.scale_prim_eq &&
           r.prim_ineq <= abs_tol + rel_tol * r.scale_prim_ineq &&
           r.gap <= abs_tol;
}

}  // namespace bocqp

#endif  // SRC_COMMON_RESIDUALS_H_
