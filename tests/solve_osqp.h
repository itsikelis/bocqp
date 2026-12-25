// Reference solution of an AdmmProblem or IpmProblem with OSQP, one sparse QP
// per batch item.
//
// Variables z = [x_0, u_0, x_1, u_1, ..., x_{H-1}, u_{H-1}, x_H] and
//   min  sum_k 1/2 x_k^T Q_k x_k + u_k^T S_k x_k + 1/2 u_k^T R_k u_k
//              + q_k^T x_k + r_k^T u_k  (terminal: Q_H, q_H)
//   s.t. x_0 = 0
//        A_k x_k + B_k u_k - x_{k+1} = -b_k
//        C_k x_k + D_k u_k = -d_k,  C_K x_H = -d_K
//        lb_k - n_k <= M_k x_k + N_k u_k <= ub_k - n_k  (terminal: M_H)
#ifndef TESTS_SOLVE_OSQP_H_
#define TESTS_SOLVE_OSQP_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <osqp.h>

#include "bocqp/admm.h"

namespace bocqp {
namespace test {

// OSQP solution in the AdmmProblem layouts, batch-major.
struct OsqpSolution {
    std::vector<double> x;    // [n_batch, horizon+1, n_x]
    std::vector<double> u;    // [n_batch, horizon, n_u]
    std::vector<int> status;  // [n_batch] OSQP status_val (OSQP_SOLVED = 1)
};

namespace internal {

// Sparse matrix built entry by entry, then converted to CSC for OSQP.
struct Triplets {
    void Add(size_t row, size_t col, double value) {
        rows.push_back(static_cast<OSQPInt>(row));
        cols.push_back(static_cast<OSQPInt>(col));
        values.push_back(value);
    }
    // Adds the row-major [rows, cols] block a at (row0, col0), scaled.
    template <class T>
    void AddBlock(size_t row0, size_t col0, const T* a, size_t rows,
                  size_t cols, double scale = 1.0) {
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < cols; ++j)
                Add(row0 + i, col0 + j, scale * a[i * cols + j]);
    }
    void ToCsc(size_t n_cols, std::vector<OSQPInt>* p, std::vector<OSQPInt>* i,
               std::vector<OSQPFloat>* x) const {
        std::vector<size_t> order(values.size());
        std::iota(order.begin(), order.end(), size_t(0));
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return cols[a] != cols[b] ? cols[a] < cols[b] : rows[a] < rows[b];
        });
        p->assign(n_cols + 1, 0);
        i->clear();
        x->clear();
        for (size_t e : order) {
            ++(*p)[cols[e] + 1];
            i->push_back(rows[e]);
            x->push_back(values[e]);
        }
        for (size_t c = 0; c < n_cols; ++c) (*p)[c + 1] += (*p)[c];
    }

    std::vector<OSQPInt> rows, cols;
    std::vector<OSQPFloat> values;
};

inline OSQPFloat ClampInf(double v) {
    return std::max(std::min(v, static_cast<double>(OSQP_INFTY)),
                    -static_cast<double>(OSQP_INFTY));
}

}  // namespace internal

// Solves every item of prob (host pointers, e.g. from MakeRandomAdmmCpu) to
// eps_abs = eps_rel = eps, optionally polishing the result (which makes it
// accurate well beyond eps).
template <class T, template <class, bool> class Problem>
OsqpSolution SolveOsqp(const Problem<T, true>& prob, double eps = 1e-9,
                       bool polishing = true) {
    const size_t H = prob.horizon, nx = prob.n_x, nu = prob.n_u, nh = prob.n_h,
                 nc = prob.n_c, nxu = nx + nu, nh_K = prob.n_h_K;
    const size_t n = H * nxu + nx;  // variables
    const size_t m =
        (H + 1) * nx + H * nh + nh_K + (H + 1) * nc;  // constraints
    auto col_x = [&](size_t k) { return k * nxu; };
    auto col_u = [&](size_t k) { return k * nxu + nx; };

    OsqpSolution out;
    out.x.resize(prob.n_batch * (H + 1) * nx);
    out.u.resize(prob.n_batch * H * nu);
    out.status.resize(prob.n_batch);

    OSQPSettings* settings = OSQPSettings_new();
    osqp_set_default_settings(settings);
    settings->verbose = 0;
    settings->eps_abs = eps;
    settings->eps_rel = eps;
    settings->max_iter = 100000;
    settings->polishing = polishing ? 1 : 0;

    for (size_t item = 0; item < prob.n_batch; ++item) {
        const Problem<T, false> p = prob.Item(item);

        // Cost: upper triangle of the stage blocks [[Q, S^T], [S, R]].
        internal::Triplets P;
        std::vector<OSQPFloat> q(n);
        for (size_t k = 0; k <= H; ++k) {
            const T* Qk = p.Q + k * nx * nx;
            for (size_t a = 0; a < nx; ++a) {
                q[col_x(k) + a] = p.q[k * nx + a];
                for (size_t c = a; c < nx; ++c)
                    P.Add(col_x(k) + a, col_x(k) + c, Qk[a * nx + c]);
            }
            if (k == H) break;
            const T* Sk = p.S + k * nu * nx;
            const T* Rk = p.R + k * nu * nu;
            for (size_t a = 0; a < nu; ++a) {
                q[col_u(k) + a] = p.r[k * nu + a];
                for (size_t c = 0; c < nx; ++c)  // S^T in the upper block
                    P.Add(col_x(k) + c, col_u(k) + a, Sk[a * nx + c]);
                for (size_t c = a; c < nu; ++c)
                    P.Add(col_u(k) + a, col_u(k) + c, Rk[a * nu + c]);
            }
        }

        // Constraints: x_0 = 0, dynamics, stage equalities, inequalities.
        internal::Triplets A;
        std::vector<OSQPFloat> lo(m), up(m);
        size_t row = 0;
        for (size_t j = 0; j < nx; ++j, ++row) {
            A.Add(row, col_x(0) + j, 1.0);
            lo[row] = up[row] = 0.0;
        }
        for (size_t k = 0; k < H; ++k) {
            A.AddBlock(row, col_x(k), p.A + k * nx * nx, nx, nx);
            A.AddBlock(row, col_u(k), p.B + k * nx * nu, nx, nu);
            for (size_t j = 0; j < nx; ++j) {
                A.Add(row + j, col_x(k + 1) + j, -1.0);
                lo[row + j] = up[row + j] =
                    -static_cast<double>(p.b[k * nx + j]);
            }
            row += nx;
            if (nh == 0) continue;
            A.AddBlock(row, col_x(k), p.C + k * nh * nx, nh, nx);
            A.AddBlock(row, col_u(k), p.D + k * nh * nu, nh, nu);
            for (size_t j = 0; j < nh; ++j)
                lo[row + j] = up[row + j] =
                    -static_cast<double>(p.d[k * nh + j]);
            row += nh;
        }
        A.AddBlock(row, col_x(H), p.C_K, nh_K, nx);
        for (size_t j = 0; j < nh_K; ++j)
            lo[row + j] = up[row + j] = -static_cast<double>(p.d_K[j]);
        row += nh_K;
        for (size_t k = 0; k <= H && nc > 0; ++k) {
            A.AddBlock(row, col_x(k), p.M + k * nc * nx, nc, nx);
            if (k < H) A.AddBlock(row, col_u(k), p.N + k * nc * nu, nc, nu);
            for (size_t j = 0; j < nc; ++j) {
                const size_t idx = k * nc + j;
                lo[row + j] = internal::ClampInf(
                    static_cast<double>(p.lb[idx]) - p.n[idx]);
                up[row + j] = internal::ClampInf(
                    static_cast<double>(p.ub[idx]) - p.n[idx]);
            }
            row += nc;
        }

        std::vector<OSQPInt> Pp, Pi, Ap, Ai;
        std::vector<OSQPFloat> Px, Ax;
        P.ToCsc(n, &Pp, &Pi, &Px);
        A.ToCsc(n, &Ap, &Ai, &Ax);
        OSQPCscMatrix* Pcsc =
            OSQPCscMatrix_new(n, n, static_cast<OSQPInt>(Px.size()), Px.data(),
                              Pi.data(), Pp.data());
        OSQPCscMatrix* Acsc =
            OSQPCscMatrix_new(m, n, static_cast<OSQPInt>(Ax.size()), Ax.data(),
                              Ai.data(), Ap.data());

        OSQPSolver* solver = nullptr;
        const OSQPInt err = osqp_setup(&solver, Pcsc, q.data(), Acsc, lo.data(),
                                       up.data(), m, n, settings);
        if (err == 0) osqp_solve(solver);
        if (err == 0 && solver->info->status_val == OSQP_SOLVED) {
            const OSQPFloat* z = solver->solution->x;
            for (size_t k = 0; k <= H; ++k)
                std::copy_n(z + col_x(k), nx,
                            &out.x[(item * (H + 1) + k) * nx]);
            for (size_t k = 0; k < H; ++k)
                std::copy_n(z + col_u(k), nu, &out.u[(item * H + k) * nu]);
        }
        out.status[item] =
            err == 0 ? static_cast<int>(solver->info->status_val) : -1;
        osqp_cleanup(solver);
        OSQPCscMatrix_free(Pcsc);
        OSQPCscMatrix_free(Acsc);
    }
    OSQPSettings_free(settings);
    return out;
}

// Largest |a - b| over n entries, relative to max(1, |b|).
template <class T>
double MaxRelDiff(const T* a, const double* b, size_t n) {
    double diff = 0.0, scale = 1.0;
    for (size_t j = 0; j < n; ++j) {
        const double d = std::abs(static_cast<double>(a[j]) - b[j]);
        diff = std::max(diff, std::isnan(d) ? INFINITY : d);
        scale = std::max(scale, std::abs(b[j]));
    }
    return diff / scale;
}

}  // namespace test
}  // namespace bocqp

#endif  // TESTS_SOLVE_OSQP_H_
