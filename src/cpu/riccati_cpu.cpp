#include <Eigen/Dense>
#include <cstddef>

#include "diffsqp/riccati.hpp"

namespace diffsqp {
namespace {

template <class T>
using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
template <class T> using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
template <class T> using CM = Eigen::Map<const Mat<T>>;
template <class T> using MM = Eigen::Map<Mat<T>>;
template <class T> using CV = Eigen::Map<const Vec<T>>;
template <class T> using MV = Eigen::Map<Vec<T>>;

// Per-batch-item views shared by both kernels.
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

} // namespace

// ---------------------------------------------------------------------------
// Typical Riccati recursion (no constraints), Cholesky on R'.
// ---------------------------------------------------------------------------
template <class T>
void riccati_cpu(const LqrProblem<T> &prob, const LqrSolution<T> &sol) {
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u,
               sz_uu = (size_t)n_u * n_u, sz_ux = (size_t)n_u * n_x;

#pragma omp parallel
  {
    Mat<T> PA(n_x, n_x), PB(n_x, n_u), Rp(n_u, n_u), Sp(n_u, n_x), Ku(n_u, n_x);
    Vec<T> lin(n_x), rp(n_u), ku(n_u);
    Eigen::LLT<Mat<T>> llt;

#pragma omp for schedule(static)
    for (int bi = 0; bi < prob.n_batch; ++bi) {
      const Item<T> item(prob, sol, (size_t)bi);

      // ---- Backward pass ----
      MM<T>(item.P + (horizon - 1) * sz_xx, n_x, n_x) =
          CM<T>(item.Q + (horizon - 1) * sz_xx, n_x, n_x);
      MV<T>(item.p + (horizon - 1) * n_x, n_x) =
          CV<T>(item.q + (horizon - 1) * n_x, n_x);

      for (int k = (horizon - 1) - 1; k >= 0; --k) {
        CM<T> Ak(item.A + k * sz_xx, n_x, n_x),
            Bk(item.B + k * sz_xu, n_x, n_u);
        CM<T> Pn(item.P + (k + 1) * sz_xx, n_x, n_x);
        MM<T> Pk(item.P + k * sz_xx, n_x, n_x);
        MV<T> pk(item.p + k * n_x, n_x);

        PA.noalias() = Pn * Ak;
        PB.noalias() = Pn * Bk;
        lin.noalias() = Pn * CV<T>(item.b + k * n_x, n_x);
        lin += CV<T>(item.p + (k + 1) * n_x, n_x);

        Pk = CM<T>(item.Q + k * sz_xx, n_x, n_x); // Q' accumulates into P_k
        Pk.noalias() += Ak.transpose() * PA;
        pk = CV<T>(item.q + k * n_x, n_x); // q' accumulates into p_k
        pk.noalias() += Ak.transpose() * lin;

        Rp = CM<T>(item.R + k * sz_uu, n_u, n_u);
        Rp.diagonal().array() += prob.gamma;
        Rp.noalias() += Bk.transpose() * PB;
        Sp = CM<T>(item.S + k * sz_ux, n_u, n_x);
        Sp.noalias() += Bk.transpose() * PA;
        rp = CV<T>(item.r + k * n_u, n_u);
        rp.noalias() += Bk.transpose() * lin;

        llt.compute(Rp);
        Ku = -llt.solve(Sp);
        ku = -llt.solve(rp);

        Pk.noalias() += Sp.transpose() * Ku;
        pk.noalias() += Sp.transpose() * ku;
        MM<T>(item.Ku + k * sz_ux, n_u, n_x) = Ku;
        MV<T>(item.ku + k * n_u, n_u) = ku;
      }

      // ---- Forward pass ----
      MV<T>(item.dx, n_x).setZero();
      for (int k = 0; k < (horizon - 1); ++k) {
        MV<T> dxk(item.dx + k * n_x, n_x), dxn(item.dx + (k + 1) * n_x, n_x),
            duk(item.du + k * n_u, n_u);
        duk = CV<T>(item.ku + k * n_u, n_u);
        duk.noalias() += CM<T>(item.Ku + k * sz_ux, n_u, n_x) * dxk;
        dxn = CV<T>(item.b + k * n_x, n_x);
        dxn.noalias() += CM<T>(item.A + k * sz_xx, n_x, n_x) * dxk;
        dxn.noalias() += CM<T>(item.B + k * sz_xu, n_x, n_u) * duk;
      }
      for (int k = 0; k <= (horizon - 1); ++k) {
        MV<T> muk(item.mu + k * n_x, n_x);
        muk = CV<T>(item.p + k * n_x, n_x);
        muk.noalias() +=
            CM<T>(item.P + k * sz_xx, n_x, n_x) * CV<T>(item.dx + k * n_x, n_x);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Equality-constrained recursion: LU on [R' D^T; D -eps I].
// ---------------------------------------------------------------------------
template <class T>
void riccati_eq_cpu(const EqLqrProblem<T> &prob, const EqLqrSolution<T> &sol) {
  const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u, n_h = prob.n_h, n_ext = n_u + n_h;
  const size_t sz_xx = (size_t)n_x * n_x, sz_xu = (size_t)n_x * n_u,
               sz_uu = (size_t)n_u * n_u, sz_ux = (size_t)n_u * n_x;
  const size_t sz_hx = (size_t)n_h * n_x, sz_hu = (size_t)n_h * n_u;

#pragma omp parallel
  {
    Mat<T> PA(n_x, n_x), PB(n_x, n_u), Rext(n_ext, n_ext), Sext(n_ext, n_x),
        Kext(n_ext, n_x);
    Vec<T> lin(n_x), rext(n_ext), kext(n_ext);
    Eigen::PartialPivLU<Mat<T>> lu;

#pragma omp for schedule(static)
    for (int bi = 0; bi < prob.n_batch; ++bi) {
      const size_t i = (size_t)bi;
      const Item<T> item(prob, sol, i);
      const T *C = prob.C + i * (horizon - 1) * sz_hx;
      const T *D = prob.D + i * (horizon - 1) * sz_hu;
      const T *d = prob.d + i * (horizon - 1) * n_h;
      T *Knu = sol.Knu + i * (horizon - 1) * sz_hx;
      T *knu = sol.knu + i * (horizon - 1) * n_h;
      T *nu_mult = sol.nu + i * (horizon - 1) * n_h;

      // ---- Backward pass ----
      MM<T>(item.P + (horizon - 1) * sz_xx, n_x, n_x) =
          CM<T>(item.Q + (horizon - 1) * sz_xx, n_x, n_x);
      MV<T>(item.p + (horizon - 1) * n_x, n_x) =
          CV<T>(item.q + (horizon - 1) * n_x, n_x);

      for (int k = (horizon - 1) - 1; k >= 0; --k) {
        CM<T> Ak(item.A + k * sz_xx, n_x, n_x),
            Bk(item.B + k * sz_xu, n_x, n_u), Dk(D + k * sz_hu, n_h, n_u);
        CM<T> Pn(item.P + (k + 1) * sz_xx, n_x, n_x);
        MM<T> Pk(item.P + k * sz_xx, n_x, n_x);
        MV<T> pk(item.p + k * n_x, n_x);

        PA.noalias() = Pn * Ak;
        PB.noalias() = Pn * Bk;
        lin.noalias() = Pn * CV<T>(item.b + k * n_x, n_x);
        lin += CV<T>(item.p + (k + 1) * n_x, n_x);

        Pk = CM<T>(item.Q + k * sz_xx, n_x, n_x);
        Pk.noalias() += Ak.transpose() * PA;
        pk = CV<T>(item.q + k * n_x, n_x);
        pk.noalias() += Ak.transpose() * lin;

        // R_ext = [R' D^T; D -eps I], S_ext = [S'; C], r_ext = [r'; d]
        Rext.topLeftCorner(n_u, n_u) = CM<T>(item.R + k * sz_uu, n_u, n_u);
        Rext.topLeftCorner(n_u, n_u).diagonal().array() += prob.gamma;
        Rext.topLeftCorner(n_u, n_u).noalias() += Bk.transpose() * PB;
        Rext.topRightCorner(n_u, n_h) = Dk.transpose();
        Rext.bottomLeftCorner(n_h, n_u) = Dk;
        Rext.bottomRightCorner(n_h, n_h).setZero();
        Rext.bottomRightCorner(n_h, n_h).diagonal().setConstant(-prob.eps);
        Sext.topRows(n_u) = CM<T>(item.S + k * sz_ux, n_u, n_x);
        Sext.topRows(n_u).noalias() += Bk.transpose() * PA;
        Sext.bottomRows(n_h) = CM<T>(C + k * sz_hx, n_h, n_x);
        rext.head(n_u) = CV<T>(item.r + k * n_u, n_u);
        rext.head(n_u).noalias() += Bk.transpose() * lin;
        rext.tail(n_h) = CV<T>(d + k * n_h, n_h);

        lu.compute(Rext);
        Kext = -lu.solve(Sext);
        kext = -lu.solve(rext);

        Pk.noalias() += Sext.transpose() * Kext;
        pk.noalias() += Sext.transpose() * kext;

        MM<T>(item.Ku + k * sz_ux, n_u, n_x) = Kext.topRows(n_u);
        MV<T>(item.ku + k * n_u, n_u) = kext.head(n_u);
        MM<T>(Knu + k * sz_hx, n_h, n_x) = Kext.bottomRows(n_h);
        MV<T>(knu + k * n_h, n_h) = kext.tail(n_h);
      }

      // ---- Forward pass ----
      MV<T>(item.dx, n_x).setZero();
      for (int k = 0; k < (horizon - 1); ++k) {
        MV<T> dxk(item.dx + k * n_x, n_x), dxn(item.dx + (k + 1) * n_x, n_x),
            duk(item.du + k * n_u, n_u);
        MV<T> nk(nu_mult + k * n_h, n_h);
        duk = CV<T>(item.ku + k * n_u, n_u);
        duk.noalias() += CM<T>(item.Ku + k * sz_ux, n_u, n_x) * dxk;
        nk = CV<T>(knu + k * n_h, n_h);
        nk.noalias() += CM<T>(Knu + k * sz_hx, n_h, n_x) * dxk;
        dxn = CV<T>(item.b + k * n_x, n_x);
        dxn.noalias() += CM<T>(item.A + k * sz_xx, n_x, n_x) * dxk;
        dxn.noalias() += CM<T>(item.B + k * sz_xu, n_x, n_u) * duk;
      }
      for (int k = 0; k <= (horizon - 1); ++k) {
        MV<T> muk(item.mu + k * n_x, n_x);
        muk = CV<T>(item.p + k * n_x, n_x);
        muk.noalias() +=
            CM<T>(item.P + k * sz_xx, n_x, n_x) * CV<T>(item.dx + k * n_x, n_x);
      }
    }
  }
}

#define DIFFSQP_INST(T)                                                        \
  template void riccati_cpu<T>(const LqrProblem<T> &, const LqrSolution<T> &); \
  template void riccati_eq_cpu<T>(const EqLqrProblem<T> &,                     \
                                  const EqLqrSolution<T> &);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

} // namespace diffsqp
