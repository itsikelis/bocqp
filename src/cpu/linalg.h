#ifndef SRC_CPU_LINALG_H_
#define SRC_CPU_LINALG_H_
// Small dense linear algebra on row-major arrays through Eigen maps; Eigen
// version of src/cuda/linalg.cuh, with the same names and factor layouts.
#include <algorithm>
#include <cmath>
#include <utility>

#include <Eigen/Dense>

#include "common/riccati_util.h"

namespace bocqp {
namespace cpu {

template <class T>
using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
template <class T>
using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
template <class T>
using ConstMatMap = Eigen::Map<const Mat<T>>;
template <class T>
using MatMap = Eigen::Map<Mat<T>>;
template <class T>
using ConstVecMap = Eigen::Map<const Vec<T>>;
template <class T>
using VecMap = Eigen::Map<Vec<T>>;
// Row-major block with a leading dimension.
template <class T>
using ConstBlockMap = Eigen::Map<const Mat<T>, 0, Eigen::OuterStride<>>;
template <class T>
using BlockMap = Eigen::Map<Mat<T>, 0, Eigen::OuterStride<>>;

namespace la {

// In-place lower Cholesky A = L L^T of the row-major n x n matrix at `a` (only
// the lower triangle is referenced/updated). The first n_strict pivots must be
// positive; the remaining Schur complement only has to be semidefinite (see
// CholPivot). diag [n] is scratch. Returns false if A is rejected; the factor
// is then unusable.
template <class T>
bool SemiCholFactor(T* a, int n, int ld, int n_strict, T* diag) {
    for (int i = 0; i < n; ++i) {
        T* ai = a + static_cast<ptrdiff_t>(i) * ld;
        diag[i] = ai[i];
        T left = ai[i];
        for (int j = 0; j < i; ++j) {
            const T* aj = a + static_cast<ptrdiff_t>(j) * ld;
            const T v =
                ai[j] - ConstVecMap<T>(ai, j).dot(ConstVecMap<T>(aj, j));
            ai[j] = j < n_strict
                        ? v / aj[j]
                        : SemiCholEntry(v, aj[j], left, diag[i], diag[j]);
            left -= ai[j] * ai[j];
        }
        ai[i] = CholPivot(left, diag[i], i >= n_strict);
        if (std::isnan(ai[i])) return false;
    }
    return true;
}

// Householder QR with column pivoting of the transpose of the row-major m x n
// matrix at `a`: A[perm, :] Q = [L1 0; L2 0], with Q orthogonal and L1 lower
// triangular, rho x rho and nonsingular. Overwrites A with [L1; L2] in its
// first rho columns and returns rho, the rank (see Riccati::rank_tol). v [n] is
// scratch.
template <class T>
int PivotedQr(T* a, int m, int n, T rank_tol, T* q, int* perm, T* v) {
    MatMap<T> A(a, m, n), Q(q, n, n);
    Q.setIdentity();
    for (int i = 0; i < m; ++i) perm[i] = i;
    T first = T(0);
    int j = 0;
    for (; j < std::min(m, n); ++j) {
        const int len = n - j;
        int p = j;
        T best = T(-1);
        for (int i = j; i < m; ++i) {
            const T s = A.row(i).tail(len).squaredNorm();
            if (s > best) {
                best = s;
                p = i;
            }
        }
        const T norm = std::sqrt(best);
        if (j == 0) first = norm;
        if (!(norm > rank_tol * std::max(T(1), first))) break;
        if (p != j) {
            A.row(j).swap(A.row(p));
            std::swap(perm[j], perm[p]);
        }
        // H = I - w w^T / (norm |w_0|) maps row j to (beta, 0, ..., 0).
        VecMap<T> w(v, len);
        w = A.row(j).tail(len).transpose();
        const T beta = w[0] > T(0) ? -norm : norm;
        w[0] -= beta;
        const T tau = T(1) / (norm * std::abs(w[0]));
        auto reflect = [&](auto&& row) { row -= (tau * row.dot(w)) * w; };
        for (int i = j + 1; i < m; ++i) {
            VecMap<T> row(a + static_cast<ptrdiff_t>(i) * n + j, len);
            reflect(row);
        }
        for (int i = 0; i < n; ++i) {
            VecMap<T> row(q + static_cast<ptrdiff_t>(i) * n + j, len);
            reflect(row);
        }
        A.row(j).tail(len).setZero();
        A(j, j) = beta;
    }
    return j;
}

}  // namespace la
}  // namespace cpu
}  // namespace bocqp

#endif  // SRC_CPU_LINALG_H_
