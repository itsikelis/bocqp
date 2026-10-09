#include <Eigen/Dense>
#include <cstddef>

#include "diffsqp/riccati.hpp"

namespace diffsqp {
namespace {

template <class T> using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
template <class T> using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
template <class T> using CM = Eigen::Map<const Mat<T>>;
template <class T> using MM = Eigen::Map<Mat<T>>;
template <class T> using CV = Eigen::Map<const Vec<T>>;
template <class T> using MV = Eigen::Map<Vec<T>>;

// Per-batch-item views shared by both kernels.
template <class T>
struct Item {
  const T *A, *Bm, *b, *Q, *q, *R, *r, *S;
  T *dx, *du, *Ku, *ku, *P, *p, *mu;
  Item(const LqrProblem<T>& pb, const LqrSolution<T>& s, size_t i) {
    const size_t H = pb.H, nx = pb.nx, nu = pb.nu;
    A = pb.A + i * H * nx * nx;       Bm = pb.Bm + i * H * nx * nu;   b = pb.b + i * H * nx;
    Q = pb.Q + i * (H + 1) * nx * nx; q = pb.q + i * (H + 1) * nx;
    R = pb.R + i * H * nu * nu;       r = pb.r + i * H * nu;          S = pb.S + i * H * nu * nx;
    dx = s.dx + i * (H + 1) * nx;     du = s.du + i * H * nu;
    Ku = s.Ku + i * H * nu * nx;      ku = s.ku + i * H * nu;
    P = s.P + i * (H + 1) * nx * nx;  p = s.p + i * (H + 1) * nx;     mu = s.mu + i * (H + 1) * nx;
  }
};

}  // namespace

// ---------------------------------------------------------------------------
// Typical Riccati recursion (no constraints), Cholesky on R'.
// ---------------------------------------------------------------------------
template <class T>
void riccati_cpu(const LqrProblem<T>& pb, const LqrSolution<T>& s) {
  const int H = pb.H, nx = pb.nx, nu = pb.nu;
  const size_t xx = (size_t)nx * nx, xu = (size_t)nx * nu, uu = (size_t)nu * nu, ux = (size_t)nu * nx;

#pragma omp parallel
  {
    Mat<T> PA(nx, nx), PB(nx, nu), Rp(nu, nu), Sp(nu, nx), Ku(nu, nx);
    Vec<T> l(nx), rp(nu), ku(nu);
    Eigen::LLT<Mat<T>> llt;

#pragma omp for schedule(static)
    for (int bi = 0; bi < pb.B; ++bi) {
      const Item<T> it(pb, s, (size_t)bi);

      // ---- Backward pass ----
      MM<T>(it.P + H * xx, nx, nx) = CM<T>(it.Q + H * xx, nx, nx);
      MV<T>(it.p + H * nx, nx) = CV<T>(it.q + H * nx, nx);

      for (int k = H - 1; k >= 0; --k) {
        CM<T> Ak(it.A + k * xx, nx, nx), Bk(it.Bm + k * xu, nx, nu);
        CM<T> Pn(it.P + (k + 1) * xx, nx, nx);
        MM<T> Pk(it.P + k * xx, nx, nx);
        MV<T> pk(it.p + k * nx, nx);

        PA.noalias() = Pn * Ak;
        PB.noalias() = Pn * Bk;
        l.noalias() = Pn * CV<T>(it.b + k * nx, nx);
        l += CV<T>(it.p + (k + 1) * nx, nx);

        Pk = CM<T>(it.Q + k * xx, nx, nx);              // Q' accumulates into P_k
        Pk.noalias() += Ak.transpose() * PA;
        pk = CV<T>(it.q + k * nx, nx);                  // q' accumulates into p_k
        pk.noalias() += Ak.transpose() * l;

        Rp = CM<T>(it.R + k * uu, nu, nu);
        Rp.diagonal().array() += pb.gamma;
        Rp.noalias() += Bk.transpose() * PB;
        Sp = CM<T>(it.S + k * ux, nu, nx);
        Sp.noalias() += Bk.transpose() * PA;
        rp = CV<T>(it.r + k * nu, nu);
        rp.noalias() += Bk.transpose() * l;

        llt.compute(Rp);
        Ku = -llt.solve(Sp);
        ku = -llt.solve(rp);

        Pk.noalias() += Sp.transpose() * Ku;
        pk.noalias() += Sp.transpose() * ku;
        MM<T>(it.Ku + k * ux, nu, nx) = Ku;
        MV<T>(it.ku + k * nu, nu) = ku;
      }

      // ---- Forward pass ----
      MV<T>(it.dx, nx).setZero();
      for (int k = 0; k < H; ++k) {
        MV<T> dxk(it.dx + k * nx, nx), dxn(it.dx + (k + 1) * nx, nx), duk(it.du + k * nu, nu);
        duk = CV<T>(it.ku + k * nu, nu);
        duk.noalias() += CM<T>(it.Ku + k * ux, nu, nx) * dxk;
        dxn = CV<T>(it.b + k * nx, nx);
        dxn.noalias() += CM<T>(it.A + k * xx, nx, nx) * dxk;
        dxn.noalias() += CM<T>(it.Bm + k * xu, nx, nu) * duk;
      }
      for (int k = 0; k <= H; ++k) {
        MV<T> muk(it.mu + k * nx, nx);
        muk = CV<T>(it.p + k * nx, nx);
        muk.noalias() += CM<T>(it.P + k * xx, nx, nx) * CV<T>(it.dx + k * nx, nx);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Equality-constrained recursion: LU on [R' D^T; D -eps I].
// ---------------------------------------------------------------------------
template <class T>
void riccati_eq_cpu(const EqLqrProblem<T>& pb, const EqLqrSolution<T>& s) {
  const int H = pb.H, nx = pb.nx, nu = pb.nu, nc = pb.nc, m = nu + nc;
  const size_t xx = (size_t)nx * nx, xu = (size_t)nx * nu, uu = (size_t)nu * nu, ux = (size_t)nu * nx;
  const size_t cx = (size_t)nc * nx, cu = (size_t)nc * nu;

#pragma omp parallel
  {
    Mat<T> PA(nx, nx), PB(nx, nu), Rext(m, m), Sext(m, nx), Kext(m, nx);
    Vec<T> l(nx), rext(m), kext(m);
    Eigen::PartialPivLU<Mat<T>> lu;

#pragma omp for schedule(static)
    for (int bi = 0; bi < pb.B; ++bi) {
      const size_t i = (size_t)bi;
      const Item<T> it(pb, s, i);
      const T* C = pb.C + i * H * cx;
      const T* D = pb.D + i * H * cu;
      const T* d = pb.d + i * H * nc;
      T* Knu = s.Knu + i * H * cx;
      T* knu = s.knu + i * H * nc;
      T* nuv = s.nu + i * H * nc;

      // ---- Backward pass ----
      MM<T>(it.P + H * xx, nx, nx) = CM<T>(it.Q + H * xx, nx, nx);
      MV<T>(it.p + H * nx, nx) = CV<T>(it.q + H * nx, nx);

      for (int k = H - 1; k >= 0; --k) {
        CM<T> Ak(it.A + k * xx, nx, nx), Bk(it.Bm + k * xu, nx, nu), Dk(D + k * cu, nc, nu);
        CM<T> Pn(it.P + (k + 1) * xx, nx, nx);
        MM<T> Pk(it.P + k * xx, nx, nx);
        MV<T> pk(it.p + k * nx, nx);

        PA.noalias() = Pn * Ak;
        PB.noalias() = Pn * Bk;
        l.noalias() = Pn * CV<T>(it.b + k * nx, nx);
        l += CV<T>(it.p + (k + 1) * nx, nx);

        Pk = CM<T>(it.Q + k * xx, nx, nx);
        Pk.noalias() += Ak.transpose() * PA;
        pk = CV<T>(it.q + k * nx, nx);
        pk.noalias() += Ak.transpose() * l;

        // R_ext = [R' D^T; D -eps I], S_ext = [S'; C], r_ext = [r'; d]
        Rext.topLeftCorner(nu, nu) = CM<T>(it.R + k * uu, nu, nu);
        Rext.topLeftCorner(nu, nu).diagonal().array() += pb.gamma;
        Rext.topLeftCorner(nu, nu).noalias() += Bk.transpose() * PB;
        Rext.topRightCorner(nu, nc) = Dk.transpose();
        Rext.bottomLeftCorner(nc, nu) = Dk;
        Rext.bottomRightCorner(nc, nc).setZero();
        Rext.bottomRightCorner(nc, nc).diagonal().setConstant(-pb.eps);
        Sext.topRows(nu) = CM<T>(it.S + k * ux, nu, nx);
        Sext.topRows(nu).noalias() += Bk.transpose() * PA;
        Sext.bottomRows(nc) = CM<T>(C + k * cx, nc, nx);
        rext.head(nu) = CV<T>(it.r + k * nu, nu);
        rext.head(nu).noalias() += Bk.transpose() * l;
        rext.tail(nc) = CV<T>(d + k * nc, nc);

        lu.compute(Rext);
        Kext = -lu.solve(Sext);
        kext = -lu.solve(rext);

        Pk.noalias() += Sext.transpose() * Kext;
        pk.noalias() += Sext.transpose() * kext;

        MM<T>(it.Ku + k * ux, nu, nx) = Kext.topRows(nu);
        MV<T>(it.ku + k * nu, nu) = kext.head(nu);
        MM<T>(Knu + k * cx, nc, nx) = Kext.bottomRows(nc);
        MV<T>(knu + k * nc, nc) = kext.tail(nc);
      }

      // ---- Forward pass ----
      MV<T>(it.dx, nx).setZero();
      for (int k = 0; k < H; ++k) {
        MV<T> dxk(it.dx + k * nx, nx), dxn(it.dx + (k + 1) * nx, nx), duk(it.du + k * nu, nu);
        MV<T> nk(nuv + k * nc, nc);
        duk = CV<T>(it.ku + k * nu, nu);
        duk.noalias() += CM<T>(it.Ku + k * ux, nu, nx) * dxk;
        nk = CV<T>(knu + k * nc, nc);
        nk.noalias() += CM<T>(Knu + k * cx, nc, nx) * dxk;
        dxn = CV<T>(it.b + k * nx, nx);
        dxn.noalias() += CM<T>(it.A + k * xx, nx, nx) * dxk;
        dxn.noalias() += CM<T>(it.Bm + k * xu, nx, nu) * duk;
      }
      for (int k = 0; k <= H; ++k) {
        MV<T> muk(it.mu + k * nx, nx);
        muk = CV<T>(it.p + k * nx, nx);
        muk.noalias() += CM<T>(it.P + k * xx, nx, nx) * CV<T>(it.dx + k * nx, nx);
      }
    }
  }
}

#define DIFFSQP_INST(T)                                                           \
  template void riccati_cpu<T>(const LqrProblem<T>&, const LqrSolution<T>&);      \
  template void riccati_eq_cpu<T>(const EqLqrProblem<T>&, const EqLqrSolution<T>&);
DIFFSQP_INST(float)
DIFFSQP_INST(double)
#undef DIFFSQP_INST

}  // namespace diffsqp
