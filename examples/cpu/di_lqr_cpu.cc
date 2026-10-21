// Batch of double integrators without inequality constraints, solved by the
// Riccati recursion on the CPU (OpenMP over the batch items).
//
//   state x = [position, velocity], control u = acceleration
//   min  sum_k x_k^T Q x_k + u_k^T R u_k
//   s.t. x_{k+1} = A x_k + B u_k
//
// Build (one command) and run from the repository root:
//   g++ -std=c++17 -O2 -fopenmp -Iinclude -Isrc $(pkg-config --cflags eigen3)
//       examples/di_lqr_cpu.cc src/cpu/riccati_cpu.cc -o build/di_lqr_cpu
//   ./build/di_lqr_cpu
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include "bsqp/riccati.h"

int main() {
    // n_batch double integrators that differ only in their initial position,
    // spread over [-2, 2]. Every array is row-major [n_batch, stage, ...].
    constexpr size_t n_batch = 64, horizon = 59, n_x = 2, n_u = 1;
    constexpr double dt = 0.1;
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
        }
        for (size_t k = 0; k <= horizon; ++k) {
            const size_t ik = i * (horizon + 1) + k;
            const double w =
                k == horizon ? 10.0 : 1.0;  // heavier terminal cost
            Q[ik * 4 + 0] = 10.0 * w;
            Q[ik * 4 + 3] = 1.0 * w;
        }
        // dx_0 is fixed to 0, so the initial state enters through b_0:
        // dx_1 = A x0 + B du_0.
        const double* A0 = &A[i * horizon * n_x * n_x];
        const double* x0i = &x0[i * n_x];
        b[i * horizon * n_x + 0] = A0[0] * x0i[0] + A0[1] * x0i[1];
        b[i * horizon * n_x + 1] = A0[2] * x0i[0] + A0[3] * x0i[1];
    }

    bsqp::LqrProblem<double> prob{};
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

    // Default parameters: no regularization (R is positive definite).
    const bsqp::LqrParameters<double> params{};

    // The recursion writes every output; nothing is read on entry.
    std::vector<double> dx(n_batch * (horizon + 1) * n_x);
    std::vector<double> du(n_batch * horizon * n_u);
    std::vector<double> Ku(n_batch * horizon * n_u * n_x);
    std::vector<double> ku(n_batch * horizon * n_u);
    std::vector<double> P(n_batch * (horizon + 1) * n_x * n_x);
    std::vector<double> p(n_batch * (horizon + 1) * n_x);
    std::vector<double> mu(n_batch * (horizon + 1) * n_x);

    bsqp::LqrSolution<double> sol{};
    sol.dx = dx.data();
    sol.du = du.data();
    sol.Ku = Ku.data();
    sol.ku = ku.data();
    sol.P = P.data();
    sol.p = p.data();
    sol.mu = mu.data();

    // The batch items are split over the OpenMP threads.
    const auto t0 = std::chrono::steady_clock::now();
    bsqp::RiccatiCpu(params, prob, sol);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    // Largest violation of dx_{k+1} = A dx_k + B du_k + b_k over the batch.
    double max_u = 0.0, max_v = 0.0, max_dyn = 0.0;
    std::printf("%6s %9s %9s %9s\n", "item", "x0", "pos_end", "vel_end");
    for (size_t i = 0; i < n_batch; ++i) {
        for (size_t k = 0; k < horizon; ++k) {
            const size_t ik = i * horizon + k;
            const double* x = &dx[(i * (horizon + 1) + k) * n_x];
            const double* x_next = x + n_x;
            const double* Ak = &A[ik * n_x * n_x];
            const double* Bk = &B[ik * n_x * n_u];
            for (size_t j = 0; j < n_x; ++j) {
                const double pred = Ak[j * n_x + 0] * x[0] +
                                    Ak[j * n_x + 1] * x[1] + Bk[j] * du[ik] +
                                    b[ik * n_x + j];
                max_dyn = std::fmax(max_dyn, std::fabs(x_next[j] - pred));
            }
            max_u = std::fmax(max_u, std::fabs(du[ik]));
        }
        for (size_t k = 1; k <= horizon; ++k)
            max_v = std::fmax(max_v,
                              std::fabs(dx[(i * (horizon + 1) + k) * n_x + 1]));
        const double* end = &dx[(i * (horizon + 1) + horizon) * n_x];
        if (i % 16 == 0 || i == n_batch - 1)
            std::printf("%6zu %9.4f %9.4f %9.4f\n", i, x0[i * n_x], end[0],
                        end[1]);
    }
    std::printf("solved %zu items in %.3f ms\n", n_batch, ms);
    std::printf(
        "max |u| = %.4f, max |v| = %.4f, max dynamics residual = %.2e\n", max_u,
        max_v, max_dyn);
    return std::isfinite(max_dyn) && max_dyn < 1e-9 ? 0 : 1;
}
