#ifndef SRC_CPU_RICCATI_SINGLE_H_
#define SRC_CPU_RICCATI_SINGLE_H_
// Per-batch-item Riccati recursion (solver_math.tex, Sec. 3), Eigen version of
// src/cuda/riccati_single.cuh. Each item is processed by a single thread.
//
// The functions take single-item views, prob.AtBatchIdx(i) and
// sol.AtBatchIdx(prob, i).
//
// has_eq = false : typical recursion, Cholesky on R'.
// has_eq = true  : stage equality constraints C dx + D du + d = 0, LU on R_ext
// = [R' D^T; D -eps I].
#include <cstddef>

#include <Eigen/Dense>

#include "diffsqp/riccati.h"
#include "types/riccati_state.h"

namespace diffsqp {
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

// In-place lower Cholesky A = L L^T of the row-major n x n matrix at `a`
// (only the lower triangle is referenced/updated), as cuda_la::CholFactor.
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
    L.template triangularView<Eigen::Lower>().transpose().solveInPlace(X);
}

// In-place LU with partial pivoting, P A = L U (unit-lower L below the
// diagonal, U on and above); piv[j] is the row swapped with row j at step j, as
// cuda_la::LuFactor.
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

// Backward pass: Ku, ku, P, p (and Knu, knu); keeps the stage factors in
// `state` when state.fac != nullptr.
template <class T, bool has_eq>
void RiccatiBackwardSingle(const LqrParameters<T>& params,
                           const LqrProblemSingle<T>& prob,
                           const LqrSolutionSingle<T>& sol,
                           const RiccatiState<T>& state) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_h = has_eq ? prob.n_h : 0;
    const int n_ext = n_u + n_h, n_cols = n_x + 1;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_hx = static_cast<size_t>(n_h) * n_x,
                 sz_hu = static_cast<size_t>(n_h) * n_u,
                 sz_ee = static_cast<size_t>(n_ext) * n_ext;

    MatMap<T> PA(state.PA, n_x, n_x), PB(state.PB, n_x, n_u);
    VecMap<T> lin(state.lin, n_x);
    MatMap<T> W(state.W, n_ext, n_cols), Ws(state.Ws, n_ext, n_cols);

    MatMap<T>(sol.P + (horizon - 1) * sz_xx, n_x, n_x) =
        ConstMatMap<T>(prob.Q + (horizon - 1) * sz_xx, n_x, n_x);
    VecMap<T>(sol.p + (horizon - 1) * n_x, n_x) =
        ConstVecMap<T>(prob.q + (horizon - 1) * n_x, n_x);

    for (int k = (horizon - 1) - 1; k >= 0; --k) {
        ConstMatMap<T> Ak(prob.A + k * sz_xx, n_x, n_x),
            Bk(prob.B + k * sz_xu, n_x, n_u);
        ConstMatMap<T> Pn(sol.P + (k + 1) * sz_xx, n_x, n_x);
        MatMap<T> Pk(sol.P + k * sz_xx, n_x, n_x);
        VecMap<T> pk(sol.p + k * n_x, n_x);
        T* rext_k = state.fac ? state.fac + k * sz_ee : state.Rext;
        int* pv =
            state.fac ? state.piv + static_cast<size_t>(k) * n_ext : state.piv;
        MatMap<T> Rext(rext_k, n_ext, n_ext);

        PA.noalias() = Pn * Ak;
        PB.noalias() = Pn * Bk;
        lin.noalias() = Pn * ConstVecMap<T>(prob.b + k * n_x, n_x);
        lin += ConstVecMap<T>(sol.p + (k + 1) * n_x, n_x);

        Pk = ConstMatMap<T>(prob.Q + k * sz_xx, n_x,
                            n_x);  // Q' accumulates into P_k
        Pk.noalias() += Ak.transpose() * PA;
        pk = ConstVecMap<T>(prob.q + k * n_x, n_x);  // q' accumulates into p_k
        pk.noalias() += Ak.transpose() * lin;

        // R_ext = [R' D^T; D -eps I], W = [S_ext | r_ext] = [S' r'; C d]
        auto Rp = Rext.topLeftCorner(n_u, n_u);
        Rp = ConstMatMap<T>(prob.R + k * sz_uu, n_u, n_u);
        Rp.diagonal().array() += params.gamma;
        Rp.noalias() += Bk.transpose() * PB;
        W.topLeftCorner(n_u, n_x) =
            ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x);
        W.topLeftCorner(n_u, n_x).noalias() += Bk.transpose() * PA;
        W.col(n_x).head(n_u) = ConstVecMap<T>(prob.r + k * n_u, n_u);
        W.col(n_x).head(n_u).noalias() += Bk.transpose() * lin;
        if constexpr (has_eq) {
            ConstMatMap<T> Dk(prob.D + k * sz_hu, n_h, n_u);
            Rext.topRightCorner(n_u, n_h) = Dk.transpose();
            Rext.bottomLeftCorner(n_h, n_u) = Dk;
            Rext.bottomRightCorner(n_h, n_h).setZero();
            Rext.bottomRightCorner(n_h, n_h).diagonal().setConstant(
                -params.eps);
            W.bottomLeftCorner(n_h, n_x) =
                ConstMatMap<T>(prob.C + k * sz_hx, n_h, n_x);
            W.col(n_x).tail(n_h) = ConstVecMap<T>(prob.d + k * n_h, n_h);
        }
        Ws = W;

        // [K_ext | k_ext] = -R_ext^{-1} [S_ext | r_ext]
        if constexpr (has_eq) {
            LuFactor(rext_k, n_ext, pv);
            LuSolve(rext_k, pv, n_ext, W);
        } else {
            CholFactor(rext_k, n_u);
            CholSolve(rext_k, n_u, W);
        }
        W = -W;

        Pk.noalias() += Ws.leftCols(n_x).transpose() * W.leftCols(n_x);
        pk.noalias() += Ws.leftCols(n_x).transpose() * W.col(n_x);

        // Ensure symmetricity of P_k (lost from rounding errors).
        for (int a = 0; a < n_x; ++a)
            for (int c = a + 1; c < n_x; ++c)
                Pk(a, c) = Pk(c, a) = T(0.5) * (Pk(a, c) + Pk(c, a));

        MatMap<T>(sol.Ku + k * sz_ux, n_u, n_x) = W.topLeftCorner(n_u, n_x);
        VecMap<T>(sol.ku + k * n_u, n_u) = W.col(n_x).head(n_u);
        if constexpr (has_eq) {
            MatMap<T>(sol.Knu + k * sz_hx, n_h, n_x) =
                W.bottomLeftCorner(n_h, n_x);
            VecMap<T>(sol.knu + k * n_h, n_h) = W.col(n_x).tail(n_h);
        }
    }
}

// Backward pass for the linear terms only (p, ku, knu), reusing P, Ku, Knu and
// the per-stage factors stored in `state` (state.fac != nullptr) by a previous
// RiccatiBackwardSingle with the same Q, R, S (only q, r changed). Uses
// S_ext^T k_ext = K_ext^T r_ext (from S_ext = -R_ext K_ext, R_ext symmetric).
template <class T, bool has_eq>
void RiccatiLinearBackwardSingle(const LqrProblemSingle<T>& prob,
                                 const LqrSolutionSingle<T>& sol,
                                 const RiccatiState<T>& state) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_h = has_eq ? prob.n_h : 0;
    const int n_ext = n_u + n_h;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_hx = static_cast<size_t>(n_h) * n_x,
                 sz_ee = static_cast<size_t>(n_ext) * n_ext;

    VecMap<T> lin(state.lin, n_x);
    VecMap<T> rext(state.W, n_ext);  // r_ext = [r'; d]
    VecMap<T> kext(state.Ws, n_ext);

    VecMap<T>(sol.p + (horizon - 1) * n_x, n_x) =
        ConstVecMap<T>(prob.q + (horizon - 1) * n_x, n_x);
    for (int k = (horizon - 1) - 1; k >= 0; --k) {
        ConstMatMap<T> Ak(prob.A + k * sz_xx, n_x, n_x),
            Bk(prob.B + k * sz_xu, n_x, n_u);
        VecMap<T> pk(sol.p + k * n_x, n_x);
        const T* fac_k = state.fac + k * sz_ee;

        lin.noalias() = ConstMatMap<T>(sol.P + (k + 1) * sz_xx, n_x, n_x) *
                        ConstVecMap<T>(prob.b + k * n_x, n_x);
        lin += ConstVecMap<T>(sol.p + (k + 1) * n_x, n_x);
        pk = ConstVecMap<T>(prob.q + k * n_x, n_x);
        pk.noalias() += Ak.transpose() * lin;
        rext.head(n_u) = ConstVecMap<T>(prob.r + k * n_u, n_u);
        rext.head(n_u).noalias() += Bk.transpose() * lin;
        if constexpr (has_eq)
            rext.tail(n_h) = ConstVecMap<T>(prob.d + k * n_h, n_h);

        kext = rext;
        if constexpr (has_eq)
            LuSolve(fac_k, state.piv + static_cast<size_t>(k) * n_ext, n_ext,
                    kext);
        else
            CholSolve(fac_k, n_u, kext);
        kext = -kext;

        pk.noalias() +=
            ConstMatMap<T>(sol.Ku + k * sz_ux, n_u, n_x).transpose() *
            rext.head(n_u);
        VecMap<T>(sol.ku + k * n_u, n_u) = kext.head(n_u);
        if constexpr (has_eq) {
            pk.noalias() +=
                ConstMatMap<T>(sol.Knu + k * sz_hx, n_h, n_x).transpose() *
                rext.tail(n_h);
            VecMap<T>(sol.knu + k * n_h, n_h) = kext.tail(n_h);
        }
    }
}

// Forward pass from dx_0 = 0, then mu_k = P_k dx_k + p_k (and nu_k = Knu_k dx_k
// + knu_k).
template <class T, bool has_eq>
void RiccatiForwardSingle(const LqrProblemSingle<T>& prob,
                          const LqrSolutionSingle<T>& sol) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_h = has_eq ? prob.n_h : 0;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_hx = static_cast<size_t>(n_h) * n_x;

    VecMap<T>(sol.dx, n_x).setZero();
    for (int k = 0; k < (horizon - 1); ++k) {
        VecMap<T> dxk(sol.dx + k * n_x, n_x), dxn(sol.dx + (k + 1) * n_x, n_x),
            duk(sol.du + k * n_u, n_u);
        duk = ConstVecMap<T>(sol.ku + k * n_u, n_u);
        duk.noalias() += ConstMatMap<T>(sol.Ku + k * sz_ux, n_u, n_x) * dxk;
        if constexpr (has_eq) {
            VecMap<T> nk(sol.nu + k * n_h, n_h);
            nk = ConstVecMap<T>(sol.knu + k * n_h, n_h);
            nk.noalias() += ConstMatMap<T>(sol.Knu + k * sz_hx, n_h, n_x) * dxk;
        }
        dxn = ConstVecMap<T>(prob.b + k * n_x, n_x);
        dxn.noalias() += ConstMatMap<T>(prob.A + k * sz_xx, n_x, n_x) * dxk;
        dxn.noalias() += ConstMatMap<T>(prob.B + k * sz_xu, n_x, n_u) * duk;
    }
    for (int k = 0; k <= (horizon - 1); ++k) {
        VecMap<T> muk(sol.mu + k * n_x, n_x);
        muk = ConstVecMap<T>(sol.p + k * n_x, n_x);
        muk.noalias() += ConstMatMap<T>(sol.P + k * sz_xx, n_x, n_x) *
                         ConstVecMap<T>(sol.dx + k * n_x, n_x);
    }
}

}  // namespace cpu
}  // namespace diffsqp

#endif  // SRC_CPU_RICCATI_SINGLE_H_
