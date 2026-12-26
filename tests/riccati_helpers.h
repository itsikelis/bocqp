// Shared by the CPU and CUDA tests of the Riccati recursion: random LQR batches
// and the KKT conditions of their solutions, on host pointers.
#ifndef TESTS_RICCATI_HELPERS_H_
#define TESTS_RICCATI_HELPERS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

#include "bocqp/riccati.h"
#include "tests/kkt.h"
#include "tests/random_problem.h"

namespace bocqp {
namespace test {

// {n_batch, horizon, n_x, n_u, n_h, 0, n_h_K, n_h_state}
static const std::vector<ProblemDims> kRiccatiCases = {
    {8, 20, 6, 3, 0, 0},        // no equalities
    {8, 1, 1, 1, 0, 0},         // smallest problem
    {8, 20, 3, 5, 0, 0},        // more controls than states
    {8, 20, 6, 3, 1, 0},        // stage equalities
    {8, 10, 4, 3, 3, 0},        // which fix all the controls
    {8, 20, 6, 3, 2, 0, 0, 1},  // one of them on the state only
    {8, 20, 6, 3, 1, 0, 0, 1},  // state only
    {8, 20, 6, 3, 1, 0, 2, 0},  // stage and terminal
    {8, 20, 6, 3, 2, 0, 2, 1},  // all kinds
    {8, 20, 6, 3, 0, 0, 2, 0},  // terminal only: C and D are nullptr
    {8, 20, 6, 3, 0, 0, 6, 0},  // terminal state fixed
    {8, 1, 3, 2, 1, 0, 1, 0},   // one stage
    {8, 1, 3, 2, 3, 0, 0, 2},   // n_h > n_u (possible at k = 0, x_0 = 0)
    {4, 50, 12, 4, 2, 0, 3, 0},
};

// Tolerance on the KKT residuals, relative to their largest term.
template <class T>
constexpr double RiccatiTol() {
    return sizeof(T) == sizeof(float) ? 1e-3 : 1e-10;
}

// Host problem with random data; the same seed gives the same batch.
template <class T>
RiccatiBatch<T> MakeRandomRiccati(const ProblemDims& d, uint64_t seed) {
    const internal::RandomData data = internal::RandomBatch(d, seed);
    RiccatiBatch<T> r =
        MakeRiccatiCpu<T>(d.n_batch, d.horizon, d.n_x, d.n_u, d.n_h, d.n_h_K);
    auto copy = [](const std::vector<double>& src, T* dst) {
        std::copy(src.begin(), src.end(), dst);
    };
    copy(data.A, r.A);
    copy(data.B, r.B);
    copy(data.b, r.b);
    copy(data.Q, r.Q);
    copy(data.q, r.q);
    copy(data.R, r.R);
    copy(data.r, r.r);
    copy(data.S, r.S);
    copy(data.C, r.C);
    copy(data.D, r.D);
    copy(data.d, r.d);
    copy(data.C_K, r.C_K);
    copy(data.d_K, r.d_K);
    return r;
}

// Zero state cost, and rank one at the terminal stage: the cost-to-go is only
// semidefinite.
template <class T>
void MakeCostSemidefinite(const RiccatiBatch<T>& r) {
    const size_t N = r.n_batch, H = r.horizon, sz_xx = r.n_x * r.n_x;
    std::fill_n(r.Q, N * (H + 1) * sz_xx, T(0));
    std::fill_n(r.S, N * H * r.n_u * r.n_x, T(0));
    for (size_t i = 0; i < N; ++i)
        std::fill_n(r.Item(i).Q + H * sz_xx, sz_xx, T(1));
}

// Largest violation of the KKT conditions of the item, each relative to the
// scale of the primal or of the stationarity terms. Includes gamma.
template <class T>
double RiccatiKktError(const RiccatiItem<T>& r) {
    using internal::AbsMax;
    using internal::AddMatTVec;
    using internal::AddMatVec;
    const size_t H = r.horizon, nx = r.n_x, nu = r.n_u, nh = r.n_h,
                 nh_K = r.n_h_K;
    double primal = 0.0, primal_scale = 1.0, dual = 0.0, dual_scale = 1.0;
    for (size_t j = 0; j < (H + 1) * nx; ++j) AbsMax(&primal_scale, r.x[j]);
    for (size_t j = 0; j < H * nu; ++j) AbsMax(&primal_scale, r.u[j]);
    for (size_t j = 0; j < (H + 1) * nx; ++j) AbsMax(&dual_scale, r.mu[j]);
    for (size_t j = 0; j < H * nh; ++j) AbsMax(&dual_scale, r.nu[j]);
    for (size_t j = 0; j < nh_K; ++j) AbsMax(&dual_scale, r.nu_K[j]);

    for (size_t j = 0; j < nx; ++j) AbsMax(&primal, r.x[j]);  // x_0 = 0
    for (size_t k = 0; k <= H; ++k) {
        const T *x = r.x + k * nx, *mu = r.mu + k * nx;
        std::vector<double> gx(r.q + k * nx, r.q + (k + 1) * nx);
        AddMatVec(r.Q + k * nx * nx, nx, nx, x, gx.data());
        for (size_t j = 0; j < nx; ++j) gx[j] -= mu[j];
        if (k == H) {
            AddMatTVec(r.C_K, nh_K, nx, r.nu_K, gx.data());
            for (double g : gx) AbsMax(&dual, g);
            std::vector<double> e(r.d_K, r.d_K + nh_K);
            AddMatVec(r.C_K, nh_K, nx, x, e.data());
            for (double v : e) AbsMax(&primal, v);
            break;
        }
        const T *u = r.u + k * nu, *mu_next = mu + nx;
        const T *A = r.A + k * nx * nx, *B = r.B + k * nx * nu,
                *S = r.S + k * nu * nx;
        std::vector<double> gu(r.r + k * nu, r.r + (k + 1) * nu),
            dyn(r.b + k * nx, r.b + (k + 1) * nx);
        AddMatTVec(S, nu, nx, u, gx.data());
        AddMatTVec(A, nx, nx, mu_next, gx.data());
        AddMatVec(r.R + k * nu * nu, nu, nu, u, gu.data());
        for (size_t j = 0; j < nu; ++j)
            gu[j] += static_cast<double>(r.gamma) * u[j];
        AddMatVec(S, nu, nx, x, gu.data());
        AddMatTVec(B, nx, nu, mu_next, gu.data());
        AddMatVec(A, nx, nx, x, dyn.data());
        AddMatVec(B, nx, nu, u, dyn.data());
        for (size_t j = 0; j < nx; ++j) AbsMax(&primal, dyn[j] - x[nx + j]);
        if (nh > 0) {
            const T *C = r.C + k * nh * nx, *D = r.D + k * nh * nu;
            AddMatTVec(C, nh, nx, r.nu + k * nh, gx.data());
            AddMatTVec(D, nh, nu, r.nu + k * nh, gu.data());
            std::vector<double> e(r.d + k * nh, r.d + (k + 1) * nh);
            AddMatVec(C, nh, nx, x, e.data());
            AddMatVec(D, nh, nu, u, e.data());
            for (double v : e) AbsMax(&primal, v);
        }
        // x_0 is fixed: no stationarity row for it.
        for (double g : gx)
            if (k > 0) AbsMax(&dual, g);
        for (double g : gu) AbsMax(&dual, g);
    }
    return std::max(primal / primal_scale, dual / dual_scale);
}

// Every item must be solved and meet the KKT conditions.
template <class T>
void CheckRiccati(const RiccatiBatch<T>& r) {
    for (size_t i = 0; i < r.n_batch; ++i) {
        INFO("item " << i);
        CHECK(r.status[i] == static_cast<int32_t>(RiccatiStatus::kSuccess));
        CHECK_LE(RiccatiKktError(r.Item(i)), RiccatiTol<T>());
    }
}

// Only item 1 has the given status, and the others are solved.
template <class T>
void CheckOnlyItemOneFails(const RiccatiBatch<T>& r, RiccatiStatus expected) {
    for (size_t i = 0; i < r.n_batch; ++i) {
        INFO("item " << i);
        if (i == 1) {
            CHECK(r.status[i] == static_cast<int32_t>(expected));
            continue;
        }
        CHECK(r.status[i] == static_cast<int32_t>(RiccatiStatus::kSuccess));
        CHECK_LE(RiccatiKktError(r.Item(i)), RiccatiTol<T>());
    }
}

// Problems on which item 1 must fail with `expected`.
template <class T>
struct FailureCase {
    const char* name;
    RiccatiStatus expected;
    ProblemDims dims;
    void (*spoil)(const RiccatiItem<T>& item);
};

template <class T>
std::vector<FailureCase<T>> FailureCases() {
    const auto indefinite_r = [](const RiccatiItem<T>& p) {
        for (size_t j = 0; j < p.n_u; ++j) p.R[j * p.n_u + j] = T(-1e6);
    };
    const auto indefinite_q = [](const RiccatiItem<T>& p) {
        p.Q[p.horizon * p.n_x * p.n_x] = T(-1);
    };
    const auto nan_a = [](const RiccatiItem<T>& p) { p.A[0] = T(NAN); };
    // x_K is fixed, but nothing acts on it at the last stage.
    const auto dependent = [](const RiccatiItem<T>& p) {
        const size_t k = p.horizon - 1;
        std::fill_n(p.B + k * p.n_x * p.n_u, p.n_x * p.n_u, T(0));
        std::fill_n(p.D + k * p.n_h * p.n_u, p.n_h * p.n_u, T(0));
    };
    // One control cannot reach a given x_1 in R^3 from x_0 = 0.
    const auto infeasible = [](const RiccatiItem<T>& p) { p.d_K[0] += T(1); };
    using St = RiccatiStatus;
    return {
        {"indefinite R",
         St::kNotPositiveDefinite,
         {4, 5, 4, 2, 0, 0},
         indefinite_r},
        {"indefinite R, equalities",
         St::kNotPositiveDefinite,
         {4, 5, 4, 2, 1, 0, 1},
         indefinite_r},
        {"indefinite terminal Q",
         St::kNotPositiveDefinite,
         {4, 5, 4, 2, 0, 0},
         indefinite_q},
        {"NaN", St::kNotPositiveDefinite, {4, 5, 4, 2, 0, 0}, nan_a},
        {"dependent constraints",
         St::kDependentConstraints,
         {4, 5, 4, 2, 1, 0, 4},
         dependent},
        {"infeasible", St::kInfeasible, {4, 1, 3, 1, 0, 0, 3}, infeasible},
    };
}

}  // namespace test
}  // namespace bocqp

#endif  // TESTS_RICCATI_HELPERS_H_
