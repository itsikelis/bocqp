// KKT conditions of the solution stored in an AdmmProblem item (dx, du and the
// multipliers mu, nu, ksi), recomputed in double from the problem data, with
// the Lagrangian of solver_math.tex:
//
//   L = sum_k cost_k + mu_{k+1}^T (A_k dx_k + B_k du_k + b_k - dx_{k+1})
//       + nu_k^T (C_k dx_k + D_k du_k + d_k)
//       + ksi_k^T (M_k dx_k + N_k du_k + n_k)
//
// dx_0 is fixed to 0, so there is no stationarity row for it. Host pointers.
#ifndef TESTS_KKT_H_
#define TESTS_KKT_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "bsqp/admm.h"

namespace bsqp {
namespace test {

// All values are inf-norms over the item.
struct Kkt {
    double dynamics;      // |dx_0|, |A dx_k + B du_k + b_k - dx_{k+1}|
    double equality;      // |C dx + D du + d|
    double bounds;        // violation of lb <= M dx + N du + n <= ub
    double stationarity;  // |grad_dx L|, |grad_du L|
    double dual_sign;     // |ksi| on rows whose bound on that side is infinite
    double complementarity;  // |ksi| times the distance to its bound
    // Scales for the relative tolerances.
    double primal_scale;  // |dx|, |du|, |M dx + N du + n| on bounded rows
    double dual_scale;    // largest term of the stationarity rows
    double ksi_max;       // |ksi|
};

namespace internal {

inline void AbsMax(double* acc, double v) {
    *acc = std::max(*acc, std::isnan(v) ? INFINITY : std::abs(v));
}

// out[rows] += a[rows, cols] x[cols], row-major.
template <class T, class U>
void AddMatVec(const T* a, size_t rows, size_t cols, const U* x, double* out) {
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            out[i] += static_cast<double>(a[i * cols + j]) * x[j];
}

// out[cols] += a[rows, cols]^T x[rows], row-major.
template <class T>
void AddMatTVec(const T* a, size_t rows, size_t cols, const T* x, double* out) {
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            out[j] += static_cast<double>(a[i * cols + j]) * x[i];
}

}  // namespace internal

template <class T>
Kkt ComputeKkt(const AdmmProblemItem<T>& p) {
    using internal::AbsMax;
    using internal::AddMatTVec;
    using internal::AddMatVec;
    const size_t H = p.horizon, nx = p.n_x, nu = p.n_u, nh = p.n_h, nc = p.n_c;

    Kkt out{};
    for (size_t j = 0; j < (H + 1) * nx; ++j)
        AbsMax(&out.primal_scale, p.dx[j]);
    for (size_t j = 0; j < H * nu; ++j) AbsMax(&out.primal_scale, p.du[j]);
    for (size_t j = 0; j < (H + 1) * nc; ++j) AbsMax(&out.ksi_max, p.ksi[j]);

    // Primal feasibility.
    std::vector<double> e(std::max({nx, nh, nc}));
    for (size_t j = 0; j < nx; ++j) AbsMax(&out.dynamics, p.dx[j]);
    for (size_t k = 0; k < H; ++k) {
        for (size_t j = 0; j < nx; ++j)
            e[j] =
                static_cast<double>(p.b[k * nx + j]) - p.dx[(k + 1) * nx + j];
        AddMatVec(p.A + k * nx * nx, nx, nx, p.dx + k * nx, e.data());
        AddMatVec(p.B + k * nx * nu, nx, nu, p.du + k * nu, e.data());
        for (size_t j = 0; j < nx; ++j) AbsMax(&out.dynamics, e[j]);
        if (nh == 0) continue;
        for (size_t j = 0; j < nh; ++j) e[j] = p.d[k * nh + j];
        AddMatVec(p.C + k * nh * nx, nh, nx, p.dx + k * nx, e.data());
        AddMatVec(p.D + k * nh * nu, nh, nu, p.du + k * nu, e.data());
        for (size_t j = 0; j < nh; ++j) AbsMax(&out.equality, e[j]);
    }
    for (size_t k = 0; k <= H && nc > 0; ++k) {
        for (size_t j = 0; j < nc; ++j) e[j] = p.n[k * nc + j];
        AddMatVec(p.M + k * nc * nx, nc, nx, p.dx + k * nx, e.data());
        if (k < H)
            AddMatVec(p.N + k * nc * nu, nc, nu, p.du + k * nu, e.data());
        for (size_t j = 0; j < nc; ++j) {
            const size_t row = k * nc + j;
            const double w = e[j], y = p.ksi[row], lb = p.lb[row],
                         ub = p.ub[row];
            const bool lb_finite = std::isfinite(lb),
                       ub_finite = std::isfinite(ub);
            if (lb_finite || ub_finite) AbsMax(&out.primal_scale, w);
            if (lb_finite) AbsMax(&out.bounds, std::max(lb - w, 0.0));
            if (ub_finite) AbsMax(&out.bounds, std::max(w - ub, 0.0));
            // ksi > 0 pushes on ub, ksi < 0 on lb.
            if (y > 0.0) {
                if (ub_finite)
                    AbsMax(&out.complementarity, y * std::max(ub - w, 0.0));
                else
                    AbsMax(&out.dual_sign, y);
            } else if (y < 0.0) {
                if (lb_finite)
                    AbsMax(&out.complementarity, y * std::max(w - lb, 0.0));
                else
                    AbsMax(&out.dual_sign, y);
            }
        }
    }

    // Stationarity: each row is hess + lin + mult; dual_scale is the largest of
    // the three terms (the OSQP-style normalizer).
    std::vector<double> hess(std::max(nx, nu)), mult(std::max(nx, nu));
    auto accumulate = [&](size_t len, const T* lin) {
        for (size_t j = 0; j < len; ++j) {
            AbsMax(&out.stationarity, hess[j] + lin[j] + mult[j]);
            AbsMax(&out.dual_scale, hess[j]);
            AbsMax(&out.dual_scale, lin[j]);
            AbsMax(&out.dual_scale, mult[j]);
        }
    };
    for (size_t k = 1; k <= H; ++k) {
        // Q dx + S^T du + q - mu_k + A^T mu_{k+1} + C^T nu + M^T ksi
        std::fill_n(hess.begin(), nx, 0.0);
        AddMatVec(p.Q + k * nx * nx, nx, nx, p.dx + k * nx, hess.data());
        for (size_t j = 0; j < nx; ++j) mult[j] = -p.mu[k * nx + j];
        AddMatTVec(p.M + k * nc * nx, nc, nx, p.ksi + k * nc, mult.data());
        if (k < H) {
            AddMatTVec(p.S + k * nu * nx, nu, nx, p.du + k * nu, hess.data());
            AddMatTVec(p.A + k * nx * nx, nx, nx, p.mu + (k + 1) * nx,
                       mult.data());
            AddMatTVec(p.C + k * nh * nx, nh, nx, p.nu + k * nh, mult.data());
        }
        accumulate(nx, p.q + k * nx);
    }
    for (size_t k = 0; k < H; ++k) {
        // R du + S dx + r + B^T mu_{k+1} + D^T nu + N^T ksi
        std::fill_n(hess.begin(), nu, 0.0);
        std::fill_n(mult.begin(), nu, 0.0);
        AddMatVec(p.R + k * nu * nu, nu, nu, p.du + k * nu, hess.data());
        AddMatVec(p.S + k * nu * nx, nu, nx, p.dx + k * nx, hess.data());
        AddMatTVec(p.B + k * nx * nu, nx, nu, p.mu + (k + 1) * nx, mult.data());
        AddMatTVec(p.D + k * nh * nu, nh, nu, p.nu + k * nh, mult.data());
        AddMatTVec(p.N + k * nc * nu, nc, nu, p.ksi + k * nc, mult.data());
        accumulate(nu, p.r + k * nu);
    }
    return out;
}

// Slack on the solver tolerance: Admm stops on its own residual definitions
// (solver_math.tex), which ComputeKkt measures slightly differently.
constexpr double kKktSlack = 10.0;

// Every KKT condition of the item that fails at the Admm tolerance `tol`
// (abs_tol = rel_tol), one per line; empty if all hold. Primal conditions are
// relative to primal_scale, stationarity to dual_scale, complementarity also to
// |ksi|. Dynamics and equalities are not exact: Admm relaxes dx, du against
// the previous iterate, starting from the warm start, which need not satisfy
// them, so their violation decays like |1 - alpha|^iters. The dual signs hold
// up to rounding: on a side with an infinite bound the z projection does not
// clip, so the ksi update cancels to zero.
template <class T>
std::string KktViolations(const AdmmProblemItem<T>& p, double tol) {
    const Kkt k = ComputeKkt(p);
    const double primal = kKktSlack * tol * (1.0 + k.primal_scale),
                 dual = kKktSlack * tol * (1.0 + k.dual_scale),
                 ksi_scale = std::max(1.0, k.ksi_max);
    std::ostringstream err;
    auto check = [&](const char* name, double value, double limit) {
        if (!(value <= limit))
            err << "\n  " << name << " = " << value << " > " << limit;
    };
    check("dynamics", k.dynamics, primal);
    check("equality", k.equality, primal);
    check("bounds", k.bounds, primal);
    check("stationarity", k.stationarity, dual);
    check("dual_sign", k.dual_sign,
          1e3 * std::numeric_limits<T>::epsilon() * ksi_scale);
    check("complementarity", k.complementarity, primal * ksi_scale);
    return err.str();
}

}  // namespace test
}  // namespace bsqp

#endif  // TESTS_KKT_H_
