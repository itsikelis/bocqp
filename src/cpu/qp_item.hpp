#pragma once
// Method-agnostic per-item building blocks for the inequality-constrained QP, Eigen version of
// src/cuda/qp_item.cuh.
#include <algorithm>
#include <cmath>
#include <limits>

#include "diffsqp/qp.hpp"
#include "riccati_item.hpp"

namespace diffsqp {
namespace cpu_detail {

// Per-item views of the inequality data.
template <class T> struct IneqItem {
  int n_c;
  const T *M, *N, *n, *lb, *ub;
  IneqItem(const InequalityConstraints<T> &c, const LqrProblem<T> &prob, size_t i) {
    const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
    n_c = c.n_c;
    M = c.M + i * horizon * n_c * n_x;
    N = c.N + i * (horizon - 1) * n_c * n_u;
    n = c.n + i * horizon * n_c;
    lb = c.lb + i * horizon * n_c;
    ub = c.ub + i * horizon * n_c;
  }
};

// Augmented cost matrices (Q_c, q_c, R_c, r_c, S_c); same shapes as Q, q, R, r, S.
// Holds batch-level pointers, or per-item ones after item().
template <class T> struct AugBuffers {
  T *Qc, *qc, *Rc, *rc, *Sc;
  AugBuffers item(const LqrProblem<T> &prob, size_t i) const {
    const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
    return {Qc + i * horizon * n_x * n_x, qc + i * horizon * n_x, Rc + i * (horizon - 1) * n_u * n_u,
            rc + i * (horizon - 1) * n_u, Sc + i * (horizon - 1) * n_u * n_x};
  }
};

// Copy of `prob` whose cost pointers point at the (batch-level) augmented buffers.
template <class Prob, class T> Prob make_aug_problem(const Prob &prob, const AugBuffers<T> &aug) {
  Prob a = prob;
  a.Q = aug.Qc; a.q = aug.qc; a.R = aug.Rc; a.r = aug.rc; a.S = aug.Sc;
  return a;
}

// Q_c = Q + M^T diag(w) M + sigma I,  R_c = R + N^T diag(w) N + sigma I,  S_c = S + N^T diag(w) M.
template <class T>
void augment_quadratic(const LqrProblem<T> &prob, const Item<T> &nom, const IneqItem<T> &c, const T *w,
                       T sigma, const AugBuffers<T> &aug) {
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_c = c.n_c;
  const size_t sz_xx = (size_t)n_x * n_x, sz_uu = (size_t)n_u * n_u, sz_ux = (size_t)n_u * n_x,
               sz_cx = (size_t)n_c * n_x, sz_cu = (size_t)n_c * n_u;
  for (int k = 0; k < horizon; ++k) {
    CM<T> Mk(c.M + k * sz_cx, n_c, n_x);
    auto Wk = CV<T>(w + k * n_c, n_c).asDiagonal();
    MM<T> Qc(aug.Qc + k * sz_xx, n_x, n_x);
    Qc = CM<T>(nom.Q + k * sz_xx, n_x, n_x);
    Qc.diagonal().array() += sigma;
    Qc.noalias() += Mk.transpose() * (Wk * Mk);
    if (k == horizon - 1) break;
    CM<T> Nk(c.N + k * sz_cu, n_c, n_u);
    MM<T> Rc(aug.Rc + k * sz_uu, n_u, n_u), Sc(aug.Sc + k * sz_ux, n_u, n_x);
    Rc = CM<T>(nom.R + k * sz_uu, n_u, n_u);
    Rc.diagonal().array() += sigma;
    Rc.noalias() += Nk.transpose() * (Wk * Nk);
    Sc = CM<T>(nom.S + k * sz_ux, n_u, n_x);
    Sc.noalias() += Nk.transpose() * (Wk * Mk);
  }
}

// q_c = q + M^T g - sigma dx_ref,  r_c = r + N^T g - sigma du_ref,  g per row [horizon, n_c].
template <class T>
void augment_linear(const LqrProblem<T> &prob, const Item<T> &nom, const IneqItem<T> &c, const T *g, T sigma,
                    const T *dx_ref, const T *du_ref, const AugBuffers<T> &aug) {
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_c = c.n_c;
  const size_t sz_cx = (size_t)n_c * n_x, sz_cu = (size_t)n_c * n_u;
  for (int k = 0; k < horizon; ++k) {
    CV<T> gk(g + k * n_c, n_c);
    MV<T> qc(aug.qc + k * n_x, n_x);
    qc = CV<T>(nom.q + k * n_x, n_x) - sigma * CV<T>(dx_ref + k * n_x, n_x);
    qc.noalias() += CM<T>(c.M + k * sz_cx, n_c, n_x).transpose() * gk;
    if (k == horizon - 1) break;
    MV<T> rc(aug.rc + k * n_u, n_u);
    rc = CV<T>(nom.r + k * n_u, n_u) - sigma * CV<T>(du_ref + k * n_u, n_u);
    rc.noalias() += CM<T>(c.N + k * sz_cu, n_c, n_u).transpose() * gk;
  }
}

// out_k = M_k dx_k + N_k du_k (no offset n; terminal stage: M only), out [horizon, n_c].
template <class T>
void constraint_eval(const LqrProblem<T> &prob, const IneqItem<T> &c, const T *dx, const T *du, T *out) {
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_c = c.n_c;
  const size_t sz_cx = (size_t)n_c * n_x, sz_cu = (size_t)n_c * n_u;
  for (int k = 0; k < horizon; ++k) {
    MV<T> o(out + k * n_c, n_c);
    o.noalias() = CM<T>(c.M + k * sz_cx, n_c, n_x) * CV<T>(dx + k * n_x, n_x);
    if (k < horizon - 1) o.noalias() += CM<T>(c.N + k * sz_cu, n_c, n_u) * CV<T>(du + k * n_u, n_u);
  }
}

template <class T> struct Stationarity {
  T res;  // || H x + q + A^T y ||_inf
  T norm; // max(||H x||, ||q||, ||A^T y||)_inf (OSQP-style normalizer)
};

// Stationarity of the original QP at (dx, du, mu, nu, xi); see src/cuda/qp_item.cuh.
template <class T, bool EQ>
Stationarity<T> qp_stationarity(const LqrProblem<T> &prob, const Item<T> &nom, const EqItem<T> &eq,
                                const IneqItem<T> &c, const T *dx, const T *du, const T *mu, const T *nu,
                                const T *xi) {
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_c = c.n_c, n_h = EQ ? eq.n_h : 0;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u, sz_uu = (size_t)n_u * n_u,
               sz_ux = (size_t)n_u * n_x, sz_cx = (size_t)n_c * n_x, sz_cu = (size_t)n_c * n_u,
               sz_hx = (size_t)n_h * n_x, sz_hu = (size_t)n_h * n_u;
  Stationarity<T> out{T(0), T(0)};
  Vec<T> hx(n_x), ay(n_x), hu(n_u), au(n_u);
  auto acc = [&](const Vec<T> &h, const T *lin, const Vec<T> &a) {
    for (int j = 0; j < h.size(); ++j) {
      const T res = std::abs(h[j] + lin[j] + a[j]);
      out.res = std::max(out.res, std::isnan(res) ? std::numeric_limits<T>::infinity() : res);
      out.norm = std::max(out.norm, std::max(std::abs(h[j]), std::max(std::abs(lin[j]), std::abs(a[j]))));
    }
  };
  for (int k = 1; k < horizon; ++k) {
    const bool last = k == horizon - 1;
    CV<T> dxk(dx + k * n_x, n_x), xk(xi + k * n_c, n_c);
    hx.noalias() = CM<T>(nom.Q + k * sz_xx, n_x, n_x) * dxk;
    ay = -CV<T>(mu + k * n_x, n_x);
    ay.noalias() += CM<T>(c.M + k * sz_cx, n_c, n_x).transpose() * xk;
    if (!last) {
      hx.noalias() += CM<T>(nom.S + k * sz_ux, n_u, n_x).transpose() * CV<T>(du + k * n_u, n_u);
      ay.noalias() += CM<T>(nom.A + k * sz_xx, n_x, n_x).transpose() * CV<T>(mu + (k + 1) * n_x, n_x);
      if constexpr (EQ) ay.noalias() += CM<T>(eq.C + k * sz_hx, n_h, n_x).transpose() * CV<T>(nu + k * n_h, n_h);
    }
    acc(hx, nom.q + k * n_x, ay);
  }
  for (int k = 0; k < horizon - 1; ++k) {
    CV<T> duk(du + k * n_u, n_u);
    hu.noalias() = CM<T>(nom.R + k * sz_uu, n_u, n_u) * duk;
    hu += prob.gamma * duk;
    hu.noalias() += CM<T>(nom.S + k * sz_ux, n_u, n_x) * CV<T>(dx + k * n_x, n_x);
    au.noalias() = CM<T>(nom.B + k * sz_xu, n_x, n_u).transpose() * CV<T>(mu + (k + 1) * n_x, n_x);
    au.noalias() += CM<T>(c.N + k * sz_cu, n_c, n_u).transpose() * CV<T>(xi + k * n_c, n_c);
    if constexpr (EQ) au.noalias() += CM<T>(eq.D + k * sz_hu, n_h, n_u).transpose() * CV<T>(nu + k * n_h, n_h);
    acc(hu, nom.r + k * n_u, au);
  }
  return out;
}

} // namespace cpu_detail
} // namespace diffsqp
