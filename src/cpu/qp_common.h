#ifndef SRC_CPU_QP_COMMON_H_
#define SRC_CPU_QP_COMMON_H_
// Parts of the inequality-constrained LQR shared by the ADMM and the IPM: the
// cost augmented with weighted constraint rows, the constraint values and the
// stationarity residual. `Problem` is AdmmProblem or IpmProblem, which use the
// same names for the fields read here.
#include <algorithm>
#include <cmath>
#include <cstddef>

#include "common/math_util.h"
#include "common/stationarity.h"
#include "cpu/linalg.h"

namespace bocqp {
namespace cpu {

// out += L^T diag(w) Rt, with L [n_c, n_l], Rt [n_c, n_r] and out [n_l, n_r]
// row-major, as one rank-1 update per row c: out += (w_c L_c)^T Rt_c. There is
// no intermediate diag(w) Rt (Eigen would put it in a heap temporary), and the
// inner loop is contiguous in Rt and out, so it vectorizes; zero entries of
// w_c L_c (sparse constraint rows) are skipped.
template <class T>
void AddWeightedGram(const T* L, const T* w, const T* Rt, int n_c, int n_l,
                     int n_r, T* out) {
    for (int c = 0; c < n_c; ++c) {
        const T* Lc = L + c * n_l;
        const T* Rtc = Rt + c * n_r;
        for (int i = 0; i < n_l; ++i) {
            const T a = w[c] * Lc[i];
            if (a == T(0)) continue;
            T* out_i = out + i * n_r;
            for (int j = 0; j < n_r; ++j) out_i[j] += a * Rtc[j];
        }
    }
}

// Q_c = Q + M^T diag(w) M + shift I
// R_c = R + N^T diag(w) N + shift I,
// S_c = S + N^T diag(w) M,
// with one weight per constraint row, w [horizon+1, n_c].
template <class T, template <class, bool> class Problem>
void AugmentQuadratic(const Problem<T, false>& prob, const T* w, T shift) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_uu = static_cast<size_t>(n_u) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x;
    const size_t sz_cu = static_cast<size_t>(n_c) * n_u;

    for (int k = 0; k <= horizon; ++k) {
        const T* Mk = prob.M + k * sz_cx;
        const T* wk = w + k * n_c;
        MatMap<T> Qc(prob.Qc + k * sz_xx, n_x, n_x);
        Qc = ConstMatMap<T>(prob.Q + k * sz_xx, n_x, n_x);
        Qc.diagonal().array() += shift;
        AddWeightedGram(Mk, wk, Mk, n_c, n_x, n_x, Qc.data());
        if (k == horizon) break;
        const T* Nk = prob.N + k * sz_cu;
        MatMap<T> Rc(prob.Rc + k * sz_uu, n_u, n_u),
            Sc(prob.Sc + k * sz_ux, n_u, n_x);
        Rc = ConstMatMap<T>(prob.R + k * sz_uu, n_u, n_u);
        Rc.diagonal().array() += shift;
        AddWeightedGram(Nk, wk, Nk, n_c, n_u, n_u, Rc.data());
        Sc = ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x);
        AddWeightedGram(Nk, wk, Mk, n_c, n_u, n_x, Sc.data());
    }
}

// out_k = M_k x_k + N_k u_k, without the offset n (terminal stage: M only).
// x [horizon+1, n_x], u [horizon, n_u], out [horizon+1, n_c].
template <class T, template <class, bool> class Problem>
void ConstraintEval(const Problem<T, false>& prob, const T* x, const T* u,
                    T* out) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x;
    const size_t sz_cu = static_cast<size_t>(n_c) * n_u;

    for (int k = 0; k <= horizon; ++k) {
        VecMap<T> o(out + k * n_c, n_c);
        o.noalias() = ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x) *
                      ConstVecMap<T>(x + k * n_x, n_x);
        if (k < horizon)
            o.noalias() += ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u) *
                           ConstVecMap<T>(u + k * n_u, n_u);
    }
}

// Stationarity of the original QP at the (x, u, mu, nu, ksi) of `prob`;
// see src/cuda/qp_common.cuh.
template <class T, template <class, bool> class Problem>
Stationarity<T> CalculateStationarity(const Problem<T, false>& prob, T gamma,
                                      T* res_x = nullptr, T* res_u = nullptr) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;
    const int n_h = prob.n_h;

    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_uu = static_cast<size_t>(n_u) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x;
    const size_t sz_cu = static_cast<size_t>(n_c) * n_u;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;
    const size_t sz_hu = static_cast<size_t>(n_h) * n_u;

    const T* x = prob.x;
    const T* u = prob.u;
    const T* mu = prob.mu;
    const T* nu = prob.nu;
    const T* ksi = prob.ksi;

    Stationarity<T> out{T(0), T(0)};
    // Per-stage terms of H x + q + A^T y, in the problem's buffers.
    VecMap<T> hx(prob.stat_hess_x, n_x), ay(prob.stat_mult_x, n_x);
    VecMap<T> hu(prob.stat_hess_u, n_u), au(prob.stat_mult_u, n_u);
    auto acc = [&](const VecMap<T>& h, const T* lin, const VecMap<T>& a) {
        for (int j = 0; j < h.size(); ++j) {
            out.res =
                std::max(out.res, NanToInf(std::abs(h[j] + lin[j] + a[j])));
            out.norm = std::max(
                out.norm, std::max(std::abs(h[j]),
                                   std::max(std::abs(lin[j]), std::abs(a[j]))));
        }
    };
    for (int k = res_x != nullptr ? 0 : 1; k <= horizon; ++k) {
        const bool last = k == horizon;
        ConstVecMap<T> xk(x + k * n_x, n_x), ksik(ksi + k * n_c, n_c);
        hx.noalias() = ConstMatMap<T>(prob.Q + k * sz_xx, n_x, n_x) * xk;
        ay = -ConstVecMap<T>(mu + k * n_x, n_x);
        ay.noalias() +=
            ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x).transpose() * ksik;
        if (last)
            ay.noalias() +=
                ConstMatMap<T>(prob.C_K, prob.n_h_K, n_x).transpose() *
                ConstVecMap<T>(prob.nu_K, prob.n_h_K);
        if (!last) {
            hx.noalias() +=
                ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x).transpose() *
                ConstVecMap<T>(u + k * n_u, n_u);
            ay.noalias() +=
                ConstMatMap<T>(prob.A + k * sz_xx, n_x, n_x).transpose() *
                ConstVecMap<T>(mu + (k + 1) * n_x, n_x);
            if (n_h > 0)
                ay.noalias() +=
                    ConstMatMap<T>(prob.C + k * sz_hx, n_h, n_x).transpose() *
                    ConstVecMap<T>(nu + k * n_h, n_h);
        }
        if (k > 0) acc(hx, prob.q + k * n_x, ay);
        if (res_x != nullptr)
            VecMap<T>(res_x + k * n_x, n_x) =
                hx + ConstVecMap<T>(prob.q + k * n_x, n_x) + ay;
    }
    for (int k = 0; k < horizon; ++k) {
        ConstVecMap<T> uk(u + k * n_u, n_u);
        hu.noalias() = ConstMatMap<T>(prob.R + k * sz_uu, n_u, n_u) * uk;
        hu += gamma * uk;
        hu.noalias() += ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x) *
                        ConstVecMap<T>(x + k * n_x, n_x);
        au.noalias() =
            ConstMatMap<T>(prob.B + k * sz_xu, n_x, n_u).transpose() *
            ConstVecMap<T>(mu + (k + 1) * n_x, n_x);
        au.noalias() +=
            ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u).transpose() *
            ConstVecMap<T>(ksi + k * n_c, n_c);
        if (n_h > 0)
            au.noalias() +=
                ConstMatMap<T>(prob.D + k * sz_hu, n_h, n_u).transpose() *
                ConstVecMap<T>(nu + k * n_h, n_h);
        acc(hu, prob.r + k * n_u, au);
        if (res_u != nullptr)
            VecMap<T>(res_u + k * n_u, n_u) =
                hu + ConstVecMap<T>(prob.r + k * n_u, n_u) + au;
    }
    return out;
}

}  // namespace cpu
}  // namespace bocqp

#endif  // SRC_CPU_QP_COMMON_H_
