// Seeded random batches of inequality-constrained LQR problems for the tests.
//
// Every item is convex (positive definite joint cost Hessian), has stable
// dynamics, and is feasible by construction: the stage equalities and the
// inequality bounds are built around an anchor trajectory that satisfies the
// dynamics. The cost is random, so the optimum is not the anchor and some
// bounds are active at the solution. The problems are well scaled; with
// `units` > 1 they are written in badly chosen units instead.
#ifndef TESTS_RANDOM_PROBLEM_H_
#define TESTS_RANDOM_PROBLEM_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bocqp/admm.h"
#include "bocqp/ipm.h"

namespace bocqp {
namespace test {

struct ProblemDims {
    size_t n_batch;
    size_t horizon;
    size_t n_x;
    size_t n_u;
    size_t n_h;
    size_t n_c;
    size_t n_h_K = 0;      // terminal equalities C_K x + d_K = 0
    size_t n_h_state = 0;  // state-only rows (D = 0), the last ones of the n_h

    std::string ToString() const {
        return "n_batch=" + std::to_string(n_batch) +
               " horizon=" + std::to_string(horizon) +
               " n_x=" + std::to_string(n_x) + " n_u=" + std::to_string(n_u) +
               " n_h=" + std::to_string(n_h) + " n_c=" + std::to_string(n_c) +
               " n_h_K=" + std::to_string(n_h_K) +
               " n_h_state=" + std::to_string(n_h_state);
    }
};

namespace internal {

// Seeded normal and uniform draws.
struct Rng {
    explicit Rng(uint64_t seed) : gen(seed) {}
    double Normal() { return normal(gen); }
    double Uniform(double lo, double hi) {
        return lo + (hi - lo) * uniform(gen);
    }
    void Fill(std::vector<double>* v, double scale = 1.0) {
        for (double& x : *v) x = scale * Normal();
    }

    std::mt19937_64 gen;
    std::normal_distribution<double> normal{0.0, 1.0};
    std::uniform_real_distribution<double> uniform{0.0, 1.0};
};

// Spectral norm of the row-major [n, n] matrix a, by power iteration on a^T a.
inline double SpectralNorm(const double* a, size_t n) {
    std::vector<double> v(n, 1.0), w(n), u(n);
    double sigma = 0.0;
    for (int it = 0; it < 100; ++it) {
        for (size_t i = 0; i < n; ++i) {  // w = a v
            w[i] = 0.0;
            for (size_t j = 0; j < n; ++j) w[i] += a[i * n + j] * v[j];
        }
        double norm = 0.0;
        for (size_t j = 0; j < n; ++j) {  // u = a^T w
            u[j] = 0.0;
            for (size_t i = 0; i < n; ++i) u[j] += a[i * n + j] * w[i];
            norm += u[j] * u[j];
        }
        norm = std::sqrt(norm);
        if (norm == 0.0) return 0.0;
        for (size_t j = 0; j < n; ++j) v[j] = u[j] / norm;
        sigma = std::sqrt(norm);
    }
    return sigma;
}

// Row-major [n, n] matrix L L^T / n + 0.1 I with L standard normal: positive
// definite, with eigenvalues roughly in [0.1, 4.1].
inline std::vector<double> RandomSpd(Rng* rng, size_t n) {
    std::vector<double> L(n * n), H(n * n, 0.0);
    rng->Fill(&L);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            for (size_t l = 0; l < n; ++l)
                H[i * n + j] += L[i * n + l] * L[j * n + l];
            H[i * n + j] /= static_cast<double>(n);
        }
    for (size_t i = 0; i < n; ++i) H[i * n + i] += 0.1;
    return H;
}

// out[rows] = (accumulate ? out : 0) + a[rows, cols] x[cols], row-major.
inline void MatVec(const double* a, size_t rows, size_t cols, const double* x,
                   double* out, bool accumulate) {
    for (size_t i = 0; i < rows; ++i) {
        double s = accumulate ? out[i] : 0.0;
        for (size_t j = 0; j < cols; ++j) s += a[i * cols + j] * x[j];
        out[i] = s;
    }
}

// Problem arrays of a random batch, in double, with the AdmmProblem layouts.
struct RandomData {
    std::vector<double> A, B, b, Q, q, R, r, S, C, D, d, C_K, d_K, M, N, n, lb,
        ub;
};

inline RandomData RandomBatch(const ProblemDims& dims, uint64_t seed) {
    const double inf = std::numeric_limits<double>::infinity();
    const size_t nb = dims.n_batch, H = dims.horizon, nx = dims.n_x,
                 nu = dims.n_u, nh = dims.n_h, nc = dims.n_c;
    Rng rng(seed);
    RandomData p;
    p.A.resize(nb * H * nx * nx);
    p.B.resize(nb * H * nx * nu);
    p.b.resize(nb * H * nx);
    p.Q.assign(nb * (H + 1) * nx * nx, 0.0);
    p.q.resize(nb * (H + 1) * nx);
    p.R.resize(nb * H * nu * nu);
    p.r.resize(nb * H * nu);
    p.S.resize(nb * H * nu * nx);
    p.C.resize(nb * H * nh * nx);
    p.D.resize(nb * H * nh * nu);
    p.d.assign(nb * H * nh, 0.0);
    p.M.resize(nb * (H + 1) * nc * nx);
    p.N.resize(nb * H * nc * nu);
    p.n.resize(nb * (H + 1) * nc);
    p.lb.resize(nb * (H + 1) * nc);
    p.ub.resize(nb * (H + 1) * nc);

    // Dynamics: A with spectral norm in [0.6, 0.95], so the rollouts stay
    // bounded over long horizons.
    rng.Fill(&p.A);
    for (size_t ik = 0; ik < nb * H; ++ik) {
        double* Ak = &p.A[ik * nx * nx];
        const double norm = SpectralNorm(Ak, nx);
        const double scale = rng.Uniform(0.6, 0.95) / std::max(norm, 1e-12);
        for (size_t j = 0; j < nx * nx; ++j) Ak[j] *= scale;
    }
    rng.Fill(&p.B);
    rng.Fill(&p.b, 0.5);

    // Cost: [[Q, S^T], [S, R]] positive definite at the control stages, Q
    // positive definite at the terminal stage.
    const size_t nxu = nx + nu;
    for (size_t i = 0; i < nb; ++i) {
        for (size_t k = 0; k <= H; ++k) {
            double* Qk = &p.Q[(i * (H + 1) + k) * nx * nx];
            if (k == H) {
                const std::vector<double> Hm = RandomSpd(&rng, nx);
                std::copy(Hm.begin(), Hm.end(), Qk);
                continue;
            }
            const std::vector<double> Hm = RandomSpd(&rng, nxu);
            const size_t ik = i * H + k;
            for (size_t a = 0; a < nx; ++a)
                for (size_t c = 0; c < nx; ++c)
                    Qk[a * nx + c] = Hm[a * nxu + c];
            for (size_t a = 0; a < nu; ++a) {
                for (size_t c = 0; c < nx; ++c)
                    p.S[(ik * nu + a) * nx + c] = Hm[(nx + a) * nxu + c];
                for (size_t c = 0; c < nu; ++c)
                    p.R[(ik * nu + a) * nu + c] = Hm[(nx + a) * nxu + nx + c];
            }
        }
    }
    rng.Fill(&p.q);
    rng.Fill(&p.r);

    // The stage equalities fix u given x (D u = -C x - d). With n_h close
    // to n_u the closed loop A - B D^-1 C is forced; with random blocks it is
    // unstable and the rollout blows up over the horizon. So every equality
    // row j acts mostly on control j (unit entry plus small noise) and only
    // weakly on the state.
    rng.Fill(&p.C);
    rng.Fill(&p.D);
    const double weak = 0.1 / std::sqrt(static_cast<double>(nx));
    for (size_t row = 0; row < nb * H * nh; ++row) {
        for (size_t c = 0; c < nx; ++c) p.C[row * nx + c] *= weak;
        for (size_t c = 0; c < nu; ++c) p.D[row * nu + c] *= 0.2;
        if (row % nh < nh - dims.n_h_state) p.D[row * nu + row % nh] += 1.0;
    }
    rng.Fill(&p.M);
    rng.Fill(&p.N);
    rng.Fill(&p.n, 0.1);

    // State-only row j acts mostly on state j, on which control n_u - 1 - j of
    // the previous stage acts strongly, so that the row can be met with
    // moderate controls. The terminal rows are random.
    for (size_t ik = 0; ik < nb * H; ++ik)
        for (size_t j = 0; j < std::min(dims.n_h_state, nu); ++j)
            p.B[(ik * nx + j) * nu + nu - 1 - j] += 3.0;
    for (size_t row = 0; row < nb * H * nh; ++row) {
        const size_t n_mixed = nh - dims.n_h_state;
        if (row % nh < n_mixed) continue;
        for (size_t c = 0; c < nu; ++c) p.D[row * nu + c] = 0.0;
        for (size_t c = 0; c < nx; ++c) p.C[row * nx + c] *= 2.0;
        p.C[row * nx + row % nh - n_mixed] += 1.0;
    }
    p.C_K.resize(nb * dims.n_h_K * nx);
    p.d_K.assign(nb * dims.n_h_K, 0.0);
    rng.Fill(&p.C_K);

    // Anchor: random controls rolled out from x_0 = 0 (the solver fixes x_0).
    // d makes the anchor satisfy the stage equalities, and the bounds are a
    // random box around its row values v = M x + N u + n, with some rows
    // one-sided.
    std::vector<double> x((H + 1) * nx), u(H * nu), v(nc);
    for (size_t i = 0; i < nb; ++i) {
        std::fill(x.begin(), x.end(), 0.0);
        for (double& ui : u) ui = 0.5 * rng.Normal();
        for (size_t k = 0; k < H; ++k) {
            const size_t ik = i * H + k;
            double* next = &x[(k + 1) * nx];
            std::copy_n(&p.b[ik * nx], nx, next);
            MatVec(&p.A[ik * nx * nx], nx, nx, &x[k * nx], next, true);
            MatVec(&p.B[ik * nx * nu], nx, nu, &u[k * nu], next, true);
            if (nh > 0) {
                double* dk = &p.d[ik * nh];
                MatVec(&p.C[ik * nh * nx], nh, nx, &x[k * nx], dk, false);
                MatVec(&p.D[ik * nh * nu], nh, nu, &u[k * nu], dk, true);
                for (size_t j = 0; j < nh; ++j) dk[j] = -dk[j];
            }
        }
        if (dims.n_h_K > 0) {
            double* d_end = &p.d_K[i * dims.n_h_K];
            MatVec(&p.C_K[i * dims.n_h_K * nx], dims.n_h_K, nx, &x[H * nx],
                   d_end, false);
            for (size_t j = 0; j < dims.n_h_K; ++j) d_end[j] = -d_end[j];
        }
        for (size_t k = 0; k <= H && nc > 0; ++k) {
            const size_t ik = i * (H + 1) + k;
            std::copy_n(&p.n[ik * nc], nc, v.data());
            MatVec(&p.M[ik * nc * nx], nc, nx, &x[k * nx], v.data(), true);
            if (k < H)
                MatVec(&p.N[(i * H + k) * nc * nu], nc, nu, &u[k * nu],
                       v.data(), true);
            for (size_t j = 0; j < nc; ++j) {
                double lo = v[j] - rng.Uniform(0.05, 0.55);
                double hi = v[j] + rng.Uniform(0.05, 0.55);
                const double side = rng.Uniform(0.0, 1.0);
                if (side < 0.15)
                    lo = -inf;
                else if (side < 0.3)
                    hi = inf;
                p.lb[ik * nc + j] = lo;
                p.ub[ik * nc + j] = hi;
            }
        }
    }
    return p;
}

// Rewrites the batch in other units: every state, control, equality row and
// inequality row, and the cost, is multiplied by its own factor in [1 / units,
// units], the same for all stages and items.
inline void ChangeUnits(const ProblemDims& dims, double units, uint64_t seed,
                        RandomData* p) {
    Rng rng(seed);
    const double range = std::log(units);
    auto draw = [&](size_t n) {
        std::vector<double> f(n);
        for (double& v : f) v = std::exp(rng.Uniform(-range, range));
        return f;
    };
    auto inverse = [](std::vector<double> f) {
        for (double& v : f) v = 1.0 / v;
        return f;
    };
    // a[.., rows, cols] <- f diag(row) a diag(col)
    auto matrix = [](std::vector<double>* a, double f,
                     const std::vector<double>& row,
                     const std::vector<double>& col) {
        for (size_t idx = 0; idx < a->size(); ++idx)
            (*a)[idx] *=
                f * row[idx / col.size() % row.size()] * col[idx % col.size()];
    };
    const std::vector<double> one(1, 1.0),
        x = draw(dims.n_x), u = draw(dims.n_u), h = draw(dims.n_h),
        h_K = draw(dims.n_h_K), c = draw(dims.n_c), x_inv = inverse(x),
        u_inv = inverse(u);
    const double cost = draw(1)[0];
    matrix(&p->A, 1.0, x, x_inv);
    matrix(&p->B, 1.0, x, u_inv);
    matrix(&p->b, 1.0, one, x);
    matrix(&p->Q, cost, x_inv, x_inv);
    matrix(&p->q, cost, one, x_inv);
    matrix(&p->R, cost, u_inv, u_inv);
    matrix(&p->r, cost, one, u_inv);
    matrix(&p->S, cost, u_inv, x_inv);
    matrix(&p->C, 1.0, h, x_inv);
    matrix(&p->D, 1.0, h, u_inv);
    matrix(&p->d, 1.0, one, h);
    matrix(&p->C_K, 1.0, h_K, x_inv);
    matrix(&p->d_K, 1.0, one, h_K);
    matrix(&p->M, 1.0, c, x_inv);
    matrix(&p->N, 1.0, c, u_inv);
    matrix(&p->n, 1.0, one, c);
    matrix(&p->lb, 1.0, one, c);
    matrix(&p->ub, 1.0, one, c);
}

// The batch of MakeRandom*.
inline RandomData MakeData(const ProblemDims& dims, uint64_t seed,
                           double units) {
    RandomData data = RandomBatch(dims, seed);
    if (units > 1.0) ChangeUnits(dims, units, seed, &data);
    return data;
}

// Calls f(field, data) for every problem array of prob and the matching array
// of data.
template <class Problem, class F>
void ForEachProblemArray(const Problem& prob, const RandomData& data, F&& f) {
    f(prob.A, data.A);
    f(prob.B, data.B);
    f(prob.b, data.b);
    f(prob.Q, data.Q);
    f(prob.q, data.q);
    f(prob.R, data.R);
    f(prob.r, data.r);
    f(prob.S, data.S);
    f(prob.C, data.C);
    f(prob.D, data.D);
    f(prob.d, data.d);
    f(prob.C_K, data.C_K);
    f(prob.d_K, data.d_K);
    f(prob.M, data.M);
    f(prob.N, data.N);
    f(prob.n, data.n);
    f(prob.lb, data.lb);
    f(prob.ub, data.ub);
}

}  // namespace internal

// MakeAdmmCpu with the problem fields filled with a random batch (drawn in
// double, then rounded to T, so the float and double batches of a seed are
// the same problem up to rounding). The solver state is a cold start. With
// units > 1, the problem is in bad units (see ChangeUnits). Release with
// FreeAdmmCpu.
template <class T>
AdmmProblemBatched<T> MakeRandomAdmmCpu(const ProblemDims& d, uint64_t seed = 0,
                                        double units = 1.0) {
    const internal::RandomData data = internal::MakeData(d, seed, units);
    AdmmProblemBatched<T> prob = MakeAdmmCpu<T>(d.n_batch, d.horizon, d.n_x,
                                                d.n_u, d.n_c, d.n_h, d.n_h_K);
    internal::ForEachProblemArray(prob, data,
                                  [](T* dst, const std::vector<double>& src) {
                                      std::copy(src.begin(), src.end(), dst);
                                  });
    return prob;
}

// As MakeRandomAdmmCpu, for the IPM: the same seed gives the same batch.
// Release with FreeIpmCpu.
template <class T>
IpmProblemBatched<T> MakeRandomIpmCpu(const ProblemDims& d, uint64_t seed = 0,
                                      double units = 1.0) {
    const internal::RandomData data = internal::MakeData(d, seed, units);
    IpmProblemBatched<T> prob = MakeIpmCpu<T>(d.n_batch, d.horizon, d.n_x,
                                              d.n_u, d.n_c, d.n_h, d.n_h_K);
    internal::ForEachProblemArray(prob, data,
                                  [](T* dst, const std::vector<double>& src) {
                                      std::copy(src.begin(), src.end(), dst);
                                  });
    return prob;
}

#ifdef BOCQP_HAVE_CUDA

// As MakeRandomAdmmCpu, in device memory: the same seed gives the same batch.
// Release with FreeAdmmCuda.
template <class T>
AdmmProblemBatched<T> MakeRandomAdmmCuda(const ProblemDims& d,
                                         uint64_t seed = 0,
                                         double units = 1.0) {
    const internal::RandomData data = internal::MakeData(d, seed, units);
    AdmmProblemBatched<T> prob = MakeAdmmCuda<T>(d.n_batch, d.horizon, d.n_x,
                                                 d.n_u, d.n_c, d.n_h, d.n_h_K);
    internal::ForEachProblemArray(
        prob, data, [](T* dst, const std::vector<double>& src) {
            if (src.empty()) return;
            const std::vector<T> host(src.begin(), src.end());
            const cudaError_t e =
                cudaMemcpy(dst, host.data(), host.size() * sizeof(T),
                           cudaMemcpyHostToDevice);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("cudaMemcpy: ") +
                                         cudaGetErrorString(e));
        });
    return prob;
}

#endif  // BOCQP_HAVE_CUDA

}  // namespace test
}  // namespace bocqp

#endif  // TESTS_RANDOM_PROBLEM_H_
