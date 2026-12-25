#ifndef SRC_COMMON_RICCATI_UTIL_H_
#define SRC_COMMON_RICCATI_UTIL_H_
// Tolerances and pivot rules of the square-root Riccati recursion, shared by
// the CPU and CUDA backends.
#include <cstdint>
#include <type_traits>

#include "bocqp/riccati.h"
#include "common/math_util.h"

namespace bocqp {

// Rounding unit of T.
template <class T>
BOCQP_HD T Eps() {
    return std::is_same<T, float>::value ? T(1.1920929e-7)
                                         : T(2.220446049250313e-16);
}

// Whether the last RiccatiFactorize of an item failed, from Riccati::status.
BOCQP_HD inline bool FactorizationFailed(int32_t status) {
    return status ==
               static_cast<int32_t>(RiccatiStatus::kNotPositiveDefinite) ||
           status == static_cast<int32_t>(RiccatiStatus::kDependentConstraints);
}

template <class T>
BOCQP_HD T RankTol(T v) {
    if (v > T(0)) return v;
    return std::is_same<T, float>::value ? T(1e-5) : T(1e-10);
}

// Whether h_0 = 0 holds up to rounding, given the largest entries of h_0 and of
// all the constraint offsets of the horizon. False on NaN.
template <class T>
BOCQP_HD bool IsFeasible(T h0, T scale) {
    return h0 <= Sqrt(Eps<T>()) * Max(T(1), scale);
}

// Pivot rules of a Cholesky factorization that accepts semidefinite matrices.
// Rounding can make such a matrix slightly indefinite, and dividing by a pivot
// that is itself rounding error would let the error grow from column to column.
// So a pivot at rounding level drops its column, and an entry never takes more
// out of the diagonal than is left there. The matrix is only rejected when it
// is indefinite by more than this, relative to its diagonal.
template <class T>
BOCQP_HD T SemidefiniteTol() {
    return std::is_same<T, float>::value ? T(0.05) : T(1e-3);
}

// Diagonal entry of the factor from the pivot d, with diag the diagonal entry
// before the elimination. 0 drops the column, NaN rejects the matrix. Without
// semidefinite, the pivot has to be positive. The threshold is not scaled with
// the size of the matrix: next to the large barrier weights of the IPM, a small
// pivot is still real curvature, and dropping it stalls the iteration in float.
template <class T>
BOCQP_HD T CholPivot(T d, T diag, bool semidefinite) {
    const T a = diag < T(0) ? -diag : diag;
    if (!(d < T(INFINITY))) return T(NAN);  // also if d is NaN
    if (d > (semidefinite ? Eps<T>() * a : T(0))) return Sqrt(d);
    return semidefinite && d >= -SemidefiniteTol<T>() * a ? T(0) : T(NAN);
}

// Entry (i, j) of the factor, j in the semidefinite part, from the updated
// matrix entry v and the diagonal entry l_jj of the factor. left is what
// remains of the diagonal entry i; diag_i, diag_j are those before the
// elimination. NaN rejects the matrix.
template <class T>
BOCQP_HD T SemiCholEntry(T v, T l_jj, T left, T diag_i, T diag_j) {
    const T tol = SemidefiniteTol<T>();
    T e = T(0), excess = T(0);
    if (l_jj > T(0)) {
        e = v / l_jj;
        excess = e * e - left;
        if (excess <= T(0)) return e;
    }
    // A dropped column, or a pivot barely above rounding level, where v / l_jj
    // is mostly rounding error: v has to be small next to sqrt(diag_i diag_j).
    if (!(l_jj > T(0)) || !(excess <= tol * diag_i)) {
        const T a = v < T(0) ? -v : v;
        const T limit =
            Sqrt(tol) * Sqrt(Max(diag_i, T(0))) * Sqrt(Max(diag_j, T(0)));
        if (!(a <= limit)) return T(NAN);
        if (!(l_jj > T(0))) return T(0);
    }
    const T max_entry = Sqrt(Max(left, T(0)));
    return e < T(0) ? -max_entry : max_entry;
}

}  // namespace bocqp

#endif  // SRC_COMMON_RICCATI_UTIL_H_
