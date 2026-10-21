// Batch of double integrators with input and velocity limits, solved by ADMM
// on the CPU (OpenMP over the batch items).
//
//   state x = [position, velocity], control u = acceleration
//   min  sum_k x_k^T Q x_k + u_k^T R u_k
//   s.t. x_{k+1} = A x_k + B u_k,  |u_k| <= u_max,  |v_k| <= v_max
//
// Build (one command) and run from the repository root:
//   g++ -std=c++17 -O2 -fopenmp -Iinclude -Isrc $(pkg-config --cflags eigen3)
//       examples/di_admm_cpu.cc src/cpu/admm_cpu.cc
//       src/cpu/riccati_cpu.cc -o build/di_admm_cpu
//   ./build/di_admm_cpu
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "bsqp/admm.h"

int main() {
    // n_batch double integrators that differ only in their initial position,
    // spread over [-2, 2]. Every array is row-major [n_batch, stage, ...].
    constexpr size_t n_batch = 64, horizon = 59, n_x = 2, n_u = 1, n_c = 2;
    constexpr double dt = 0.1, u_max = 1.0, v_max = 0.5;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> x0(n_batch * n_x, 0.0);
    for (size_t i = 0; i < n_batch; ++i)
        x0[i * n_x + 0] = -2.0 + 4.0 * i / (n_batch - 1);

    // Dynamics and cost.
    std::vector<double> A(n_batch * horizon * n_x * n_x),
        B(n_batch * horizon * n_x * n_u), b(n_batch * horizon * n_x, 0.0);
    std::vector<double> Q(n_batch * (horizon + 1) * n_x * n_x, 0.0),
        q(n_batch * (horizon + 1) * n_x, 0.0);
    std::vector<double> R(n_batch * horizon * n_u * n_u),
        r(n_batch * horizon * n_u, 0.0);
    std::vector<double> S(n_batch * horizon * n_u * n_x, 0.0);
    // Inequalities lb <= M dx + N du + n <= ub, n_c = 2 rows per stage:
    //   row 0: |u_k| <= u_max (N picks u; unbounded at the terminal stage,
    //          which has no control)
    //   row 1: |v_k| <= v_max (M picks the velocity)
    std::vector<double> M(n_batch * (horizon + 1) * n_c * n_x, 0.0),
        N(n_batch * horizon * n_c * n_u, 0.0);
    std::vector<double> n(n_batch * (horizon + 1) * n_c, 0.0),
        lb(n_batch * (horizon + 1) * n_c), ub(n_batch * (horizon + 1) * n_c);
    for (size_t i = 0; i < n_batch; ++i) {
        for (size_t k = 0; k < horizon; ++k) {
            const size_t ik = i * horizon + k;
            A[ik * 4 + 0] = 1.0;
            A[ik * 4 + 1] = dt;
            A[ik * 4 + 2] = 0.0;
            A[ik * 4 + 3] = 1.0;
            B[ik * 2 + 0] = 0.5 * dt * dt;
            B[ik * 2 + 1] = dt;
            R[ik] = 0.1;
            N[(ik * n_c + 0) * n_u + 0] = 1.0;
        }
        for (size_t k = 0; k <= horizon; ++k) {
            const size_t ik = i * (horizon + 1) + k;
            const double w =
                k == horizon ? 10.0 : 1.0;  // heavier terminal cost
            Q[ik * 4 + 0] = 10.0 * w;
            Q[ik * 4 + 3] = 1.0 * w;
            M[(ik * n_c + 1) * n_x + 1] = 1.0;
            const double u_bound = k < horizon ? u_max : inf;
            lb[ik * n_c + 0] = -u_bound;
            ub[ik * n_c + 0] = u_bound;
            lb[ik * n_c + 1] = -v_max;
            ub[ik * n_c + 1] = v_max;
        }
        // dx_0 is fixed to 0, so the initial state enters through b_0:
        // dx_1 = A x0 + B du_0.
        const double* A0 = &A[i * horizon * n_x * n_x];
        const double* x0i = &x0[i * n_x];
        b[i * horizon * n_x + 0] = A0[0] * x0i[0] + A0[1] * x0i[1];
        b[i * horizon * n_x + 1] = A0[2] * x0i[0] + A0[3] * x0i[1];
    }

    bsqp::AdmmProblem<double> prob{};
    prob.n_batch = n_batch;
    prob.horizon = horizon;
    prob.n_x = n_x;
    prob.n_u = n_u;
    prob.A = A.data();
    prob.B = B.data();
    prob.b = b.data();
    prob.Q = Q.data();
    prob.q = q.data();
    prob.R = R.data();
    prob.r = r.data();
    prob.S = S.data();
    prob.n_c = n_c;
    prob.M = M.data();
    prob.N = N.data();
    prob.n = n.data();
    prob.lb = lb.data();
    prob.ub = ub.data();

    // Default parameters with tighter tolerances.
    bsqp::AdmmParameters<double> params{};
    params.eps_abs = 1e-6;
    params.eps_rel = 1e-6;

    // dx, du, mu, ineq_mult and z are read on entry as the warm start (zeros
    // = cold start); rho_bar <= 0 means "start from params.rho0".
    std::vector<double> dx(n_batch * (horizon + 1) * n_x, 0.0);
    std::vector<double> du(n_batch * horizon * n_u, 0.0);
    std::vector<double> mu(n_batch * (horizon + 1) * n_x, 0.0);
    std::vector<double> ineq_mult(n_batch * (horizon + 1) * n_c, 0.0);
    std::vector<double> z(n_batch * (horizon + 1) * n_c, 0.0);
    std::vector<double> rho(n_batch * (horizon + 1) * n_c);
    std::vector<double> r_prim(n_batch), r_dual(n_batch);
    std::vector<double> rho_bar(n_batch, 0.0);
    std::vector<int8_t> active(n_batch * (horizon + 1) * n_c);
    std::vector<int32_t> iters(n_batch), status(n_batch);

    bsqp::AdmmSolution<double> sol{};
    sol.dx = dx.data();
    sol.du = du.data();
    sol.mu = mu.data();
    sol.ineq_mult = ineq_mult.data();
    sol.active = active.data();
    sol.iters = iters.data();
    sol.status = status.data();
    sol.r_prim = r_prim.data();
    sol.r_dual = r_dual.data();
    sol.z = z.data();
    sol.rho = rho.data();
    sol.rho_bar = rho_bar.data();

    // The batch items are split over the OpenMP threads.
    const auto t0 = std::chrono::steady_clock::now();
    bsqp::AdmmCpu(params, prob, sol);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    int n_solved = 0, max_iters = 0;
    double max_u = 0.0, max_v = 0.0;
    std::printf("%6s %9s %9s %9s %6s\n", "item", "x0", "pos_end", "vel_end",
                "iters");
    for (size_t i = 0; i < n_batch; ++i) {
        n_solved += status[i] == static_cast<int32_t>(bsqp::QpStatus::kSolved);
        max_iters = std::max(max_iters, iters[i]);
        for (size_t k = 0; k < horizon; ++k)
            max_u = std::fmax(max_u, std::fabs(du[i * horizon + k]));
        for (size_t k = 1; k <= horizon; ++k)
            max_v = std::fmax(max_v,
                              std::fabs(dx[(i * (horizon + 1) + k) * n_x + 1]));
        const double* end = &dx[(i * (horizon + 1) + horizon) * n_x];
        if (i % 16 == 0 || i == n_batch - 1)
            std::printf("%6zu %9.4f %9.4f %9.4f %6d\n", i, x0[i * n_x], end[0],
                        end[1], iters[i]);
    }
    std::printf("solved %d/%zu in %.1f ms, max iterations %d\n", n_solved,
                n_batch, ms, max_iters);
    std::printf("max |u| = %.4f (limit %.1f), max |v| = %.4f (limit %.1f)\n",
                max_u, u_max, max_v, v_max);
    return n_solved == static_cast<int>(n_batch) ? 0 : 1;
}
