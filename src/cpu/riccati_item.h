#pragma once
// Per-batch-item Riccati recursion (solver_math.tex, Sec. 3), Eigen version of
// src/cuda/riccati_item.cuh. Each item is processed by a single thread.
//
// EQ = false : typical recursion, Cholesky on R'.
// EQ = true  : stage equality constraints C dx + D du + d = 0, LU on R_ext = [R' D^T; D -eps I].
#include <Eigen/Dense>
#include <cstddef>
#include <vector>

#include "diffsqp/common.hpp"

namespace diffsqp {
namespace cpu_detail {

template <class T>
using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
template <class T> using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
template <class T> using CM = Eigen::Map<const Mat<T>>;
template <class T> using MM = Eigen::Map<Mat<T>>;
template <class T> using CV = Eigen::Map<const Vec<T>>;
template <class T> using MV = Eigen::Map<Vec<T>>;

// Per-item views into the batch-major problem / solution arrays.
template <class T> struct Item {
  const T *A, *B, *b, *Q, *q, *R, *r, *S;
  T *dx, *du, *Ku, *ku, *P, *p, *mu;
  Item(const LqrProblem<T> &prob, const LqrSolution<T> &sol, size_t i) {
    const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
    A = prob.A + i * (horizon - 1) * n_x * n_x;
    B = prob.B + i * (horizon - 1) * n_x * n_u;
    b = prob.b + i * (horizon - 1) * n_x;

    Q = prob.Q + i * horizon * n_x * n_x;
    q = prob.q + i * horizon * n_x;
    R = prob.R + i * (horizon - 1) * n_u * n_u;
    r = prob.r + i * (horizon - 1) * n_u;
    S = prob.S + i * (horizon - 1) * n_u * n_x;

    dx = sol.dx + i * horizon * n_x;
    du = sol.du + i * (horizon - 1) * n_u;

    Ku = sol.Ku + i * (horizon - 1) * n_u * n_x;
    ku = sol.ku + i * (horizon - 1) * n_u;

    P = sol.P + i * horizon * n_x * n_x;
    p = sol.p + i * horizon * n_x;

    mu = sol.mu + i * horizon * n_x;
  }
};

// Per-item views of the equality-constraint data; empty (n_h = 0) for the typical recursion.
template <class T> struct EqItem {
  int n_h = 0;
  T eps = T(0);
  const T *C = nullptr, *D = nullptr, *d = nullptr;
  T *Knu = nullptr, *knu = nullptr, *nu = nullptr;
  EqItem() = default;
  EqItem(const EqLqrProblem<T> &prob, const EqLqrSolution<T> &sol, size_t i) {
    const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
    n_h = prob.n_h;
    eps = prob.eps;
    C = prob.C + i * (horizon - 1) * n_h * n_x;
    D = prob.D + i * (horizon - 1) * n_h * n_u;
    d = prob.d + i * (horizon - 1) * n_h;
    Knu = sol.Knu + i * (horizon - 1) * n_h * n_x;
    knu = sol.knu + i * (horizon - 1) * n_h;
    nu = sol.nu + i * (horizon - 1) * n_h;
  }
};

// Per-thread buffers. llt / lu hold one factorization per stage, so that
// riccati_linear_backward_item can reuse them.
template <class T, bool EQ> struct RiccatiWork {
  Mat<T> PA, PB, Rext, Sext, Kext;
  Vec<T> lin, rext, kext;
  std::vector<Eigen::LLT<Mat<T>>> llt;
  std::vector<Eigen::PartialPivLU<Mat<T>>> lu;
  RiccatiWork(int horizon, int n_x, int n_u, int n_h)
      : PA(n_x, n_x), PB(n_x, n_u), Rext(n_u + n_h, n_u + n_h), Sext(n_u + n_h, n_x),
        Kext(n_u + n_h, n_x), lin(n_x), rext(n_u + n_h), kext(n_u + n_h) {
    if (EQ) lu.resize(horizon > 1 ? horizon - 1 : 0);
    else    llt.resize(horizon > 1 ? horizon - 1 : 0);
  }
};

// Backward pass: Ku, ku, P, p (and Knu, knu); stores the stage factors in `w`.
template <class T, bool EQ>
void riccati_backward_item(const LqrProblem<T> &prob, const Item<T> &item, const EqItem<T> &eq,
                           RiccatiWork<T, EQ> &w) {
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = EQ ? eq.n_h : 0;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u, sz_uu = (size_t)n_u * n_u,
               sz_ux = (size_t)n_u * n_x, sz_hx = (size_t)n_h * n_x, sz_hu = (size_t)n_h * n_u;

  MM<T>(item.P + (horizon - 1) * sz_xx, n_x, n_x) = CM<T>(item.Q + (horizon - 1) * sz_xx, n_x, n_x);
  MV<T>(item.p + (horizon - 1) * n_x, n_x) = CV<T>(item.q + (horizon - 1) * n_x, n_x);

  for (int k = (horizon - 1) - 1; k >= 0; --k) {
    CM<T> Ak(item.A + k * sz_xx, n_x, n_x), Bk(item.B + k * sz_xu, n_x, n_u);
    CM<T> Pn(item.P + (k + 1) * sz_xx, n_x, n_x);
    MM<T> Pk(item.P + k * sz_xx, n_x, n_x);
    MV<T> pk(item.p + k * n_x, n_x);

    w.PA.noalias() = Pn * Ak;
    w.PB.noalias() = Pn * Bk;
    w.lin.noalias() = Pn * CV<T>(item.b + k * n_x, n_x);
    w.lin += CV<T>(item.p + (k + 1) * n_x, n_x);

    Pk = CM<T>(item.Q + k * sz_xx, n_x, n_x);  // Q' accumulates into P_k
    Pk.noalias() += Ak.transpose() * w.PA;
    pk = CV<T>(item.q + k * n_x, n_x);         // q' accumulates into p_k
    pk.noalias() += Ak.transpose() * w.lin;

    // R_ext = [R' D^T; D -eps I], S_ext = [S'; C], r_ext = [r'; d]
    auto Rp = w.Rext.topLeftCorner(n_u, n_u);
    Rp = CM<T>(item.R + k * sz_uu, n_u, n_u);
    Rp.diagonal().array() += prob.gamma;
    Rp.noalias() += Bk.transpose() * w.PB;
    w.Sext.topRows(n_u) = CM<T>(item.S + k * sz_ux, n_u, n_x);
    w.Sext.topRows(n_u).noalias() += Bk.transpose() * w.PA;
    w.rext.head(n_u) = CV<T>(item.r + k * n_u, n_u);
    w.rext.head(n_u).noalias() += Bk.transpose() * w.lin;

    if constexpr (EQ) {
      CM<T> Dk(eq.D + k * sz_hu, n_h, n_u);
      w.Rext.topRightCorner(n_u, n_h) = Dk.transpose();
      w.Rext.bottomLeftCorner(n_h, n_u) = Dk;
      w.Rext.bottomRightCorner(n_h, n_h).setZero();
      w.Rext.bottomRightCorner(n_h, n_h).diagonal().setConstant(-eq.eps);
      w.Sext.bottomRows(n_h) = CM<T>(eq.C + k * sz_hx, n_h, n_x);
      w.rext.tail(n_h) = CV<T>(eq.d + k * n_h, n_h);
      auto &lu = w.lu[k];
      lu.compute(w.Rext);
      w.Kext = -lu.solve(w.Sext);
      w.kext = -lu.solve(w.rext);
    } else {
      auto &llt = w.llt[k];
      llt.compute(w.Rext);
      w.Kext = -llt.solve(w.Sext);
      w.kext = -llt.solve(w.rext);
    }

    Pk.noalias() += w.Sext.transpose() * w.Kext;
    pk.noalias() += w.Sext.transpose() * w.kext;

    MM<T>(item.Ku + k * sz_ux, n_u, n_x) = w.Kext.topRows(n_u);
    MV<T>(item.ku + k * n_u, n_u) = w.kext.head(n_u);
    if constexpr (EQ) {
      MM<T>(eq.Knu + k * sz_hx, n_h, n_x) = w.Kext.bottomRows(n_h);
      MV<T>(eq.knu + k * n_h, n_h) = w.kext.tail(n_h);
    }
  }
}

// Backward pass for the linear terms only (p, ku, knu), reusing P, Ku, Knu and the stage
// factors from a previous riccati_backward_item with the same Q, R, S (only q, r changed).
// Uses S_ext^T k_ext = K_ext^T r_ext (from S_ext = -R_ext K_ext, R_ext symmetric).
template <class T, bool EQ>
void riccati_linear_backward_item(const LqrProblem<T> &prob, const Item<T> &item, const EqItem<T> &eq,
                                  RiccatiWork<T, EQ> &w) {
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = EQ ? eq.n_h : 0;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u, sz_ux = (size_t)n_u * n_x,
               sz_hx = (size_t)n_h * n_x;

  MV<T>(item.p + (horizon - 1) * n_x, n_x) = CV<T>(item.q + (horizon - 1) * n_x, n_x);
  for (int k = (horizon - 1) - 1; k >= 0; --k) {
    CM<T> Ak(item.A + k * sz_xx, n_x, n_x), Bk(item.B + k * sz_xu, n_x, n_u);
    MV<T> pk(item.p + k * n_x, n_x);

    w.lin.noalias() = CM<T>(item.P + (k + 1) * sz_xx, n_x, n_x) * CV<T>(item.b + k * n_x, n_x);
    w.lin += CV<T>(item.p + (k + 1) * n_x, n_x);
    pk = CV<T>(item.q + k * n_x, n_x);
    pk.noalias() += Ak.transpose() * w.lin;
    w.rext.head(n_u) = CV<T>(item.r + k * n_u, n_u);
    w.rext.head(n_u).noalias() += Bk.transpose() * w.lin;
    if constexpr (EQ) {
      w.rext.tail(n_h) = CV<T>(eq.d + k * n_h, n_h);
      w.kext = -w.lu[k].solve(w.rext);
    } else {
      w.kext = -w.llt[k].solve(w.rext);
    }

    pk.noalias() += CM<T>(item.Ku + k * sz_ux, n_u, n_x).transpose() * w.rext.head(n_u);
    MV<T>(item.ku + k * n_u, n_u) = w.kext.head(n_u);
    if constexpr (EQ) {
      pk.noalias() += CM<T>(eq.Knu + k * sz_hx, n_h, n_x).transpose() * w.rext.tail(n_h);
      MV<T>(eq.knu + k * n_h, n_h) = w.kext.tail(n_h);
    }
  }
}

// Forward pass from dx_0 = 0, then mu_k = P_k dx_k + p_k (and nu_k = Knu_k dx_k + knu_k).
template <class T, bool EQ>
void riccati_forward_item(const LqrProblem<T> &prob, const Item<T> &item, const EqItem<T> &eq) {
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = EQ ? eq.n_h : 0;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u, sz_ux = (size_t)n_u * n_x,
               sz_hx = (size_t)n_h * n_x;

  MV<T>(item.dx, n_x).setZero();
  for (int k = 0; k < (horizon - 1); ++k) {
    MV<T> dxk(item.dx + k * n_x, n_x), dxn(item.dx + (k + 1) * n_x, n_x), duk(item.du + k * n_u, n_u);
    duk = CV<T>(item.ku + k * n_u, n_u);
    duk.noalias() += CM<T>(item.Ku + k * sz_ux, n_u, n_x) * dxk;
    if constexpr (EQ) {
      MV<T> nk(eq.nu + k * n_h, n_h);
      nk = CV<T>(eq.knu + k * n_h, n_h);
      nk.noalias() += CM<T>(eq.Knu + k * sz_hx, n_h, n_x) * dxk;
    }
    dxn = CV<T>(item.b + k * n_x, n_x);
    dxn.noalias() += CM<T>(item.A + k * sz_xx, n_x, n_x) * dxk;
    dxn.noalias() += CM<T>(item.B + k * sz_xu, n_x, n_u) * duk;
  }
  for (int k = 0; k <= (horizon - 1); ++k) {
    MV<T> muk(item.mu + k * n_x, n_x);
    muk = CV<T>(item.p + k * n_x, n_x);
    muk.noalias() += CM<T>(item.P + k * sz_xx, n_x, n_x) * CV<T>(item.dx + k * n_x, n_x);
  }
}

}  // namespace cpu_detail
}  // namespace diffsqp
