#ifndef SRC_CPU_LINALG_H_
#define SRC_CPU_LINALG_H_
// Small dense linear algebra on row-major arrays through Eigen maps; Eigen
// version of src/cuda/linalg.cuh, with the same names and factor layouts.
#include <Eigen/Dense>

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

namespace la {

// In-place lower Cholesky A = L L^T of the row-major n x n matrix at `a`
// (only the lower triangle is referenced/updated), as cuda::la::CholFactor.
template <class T>
void CholFactor(T* a, int n) {
    MatMap<T> A(a, n, n);
    Eigen::LLT<Eigen::Ref<Mat<T>>> llt(A);
}

// X <- (L L^T)^{-1} X using the factor from CholFactor.
template <class T, class Derived>
void CholSolve(const T* l, int n, Eigen::MatrixBase<Derived>& X) {
    ConstMatMap<T> L(l, n, n);
    L.template triangularView<Eigen::Lower>().solveInPlace(X);
    L.transpose().template triangularView<Eigen::Upper>().solveInPlace(X);
}

// In-place LU with partial pivoting, P A = L U (unit-lower L below the
// diagonal, U on and above); piv[j] is the row swapped with row j at step j, as
// cuda::la::LuFactor.
template <class T>
void LuFactor(T* a, int n, int* piv) {
    MatMap<T> A(a, n, n);
    for (int j = 0; j < n; ++j) {
        int p;
        A.col(j).tail(n - j).cwiseAbs().maxCoeff(&p);
        p += j;
        piv[j] = p;
        if (p != j) A.row(j).swap(A.row(p));
        const int m = n - j - 1;
        if (m == 0 || A(j, j) == T(0)) continue;
        A.col(j).tail(m) /= A(j, j);
        A.bottomRightCorner(m, m).noalias() -=
            A.col(j).tail(m) * A.row(j).tail(m);
    }
}

// X <- A^{-1} X using the factor and pivots from LuFactor.
template <class T, class Derived>
void LuSolve(const T* a, const int* piv, int n, Eigen::MatrixBase<Derived>& X) {
    for (int j = 0; j < n; ++j)
        if (piv[j] != j) X.row(j).swap(X.row(piv[j]));
    ConstMatMap<T> A(a, n, n);
    A.template triangularView<Eigen::UnitLower>().solveInPlace(X);
    A.template triangularView<Eigen::Upper>().solveInPlace(X);
}

}  // namespace la
}  // namespace cpu
}  // namespace bocqp

#endif  // SRC_CPU_LINALG_H_
