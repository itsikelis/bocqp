#ifndef SRC_CPU_QP_COMMON_H_
#define SRC_CPU_QP_COMMON_H_
// Parts of the inequality-constrained LQR shared by the ADMM and the IPM.
// `Problem` is AdmmProblem or IpmProblem, which use the same names for the
// fields read here.
#include <algorithm>
#include <cmath>
#include <cstddef>

#include "common/math_util.h"
#include "common/residuals.h"
#include "cpu/linalg.h"

namespace bocqp {
namespace cpu {

// Largest |v[idx]| and acc (NaN -> inf).
template <class T>
T AbsMax(T acc, const T* v, int len) {
    for (int idx = 0; idx < len; ++idx)
        acc = std::max(acc, NanToInf(std::abs(v[idx])));
    return acc;
}

// The same with |v[idx]| w[idx].
template <class T>
T AbsMax(T acc, const T* v, const T* w, int len) {
    for (int idx = 0; idx < len; ++idx)
        acc = std::max(acc, NanToInf(std::abs(v[idx]) * w[idx]));
    return acc;
}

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

// Residuals of the stationarity (dual), the dynamics and the equalities at the
// point v with the constant terms c (primal), and their scales; see
// src/cuda/qp_common.cuh for the stationarity rows. The caller adds those of
// the inequalities (prim_ineq, scale_prim_ineq, gap; 0 here) from w = M x + N u
// [horizon+1, n_c], which is written last and may alias v.ksi. The rows are
// also written to `out` when it is given, including the stationarity in x_0,
// which is left out of the norms. The norms and scales are those of the
// original problem (docs/ruiz_math.tex, (12)), the rows in `out` those of the
// scaled one. Of `prob`, only the matrices, the dimensions, the scaling and the
// stat_* scratch are used.
template <class T, template <class, bool> class Problem>
Residuals<T> CalculateResiduals(const Problem<T, false>& prob,
                                const KktPoint<T>& v, const KktOffsets<T>& c,
                                T* w, const KktRows<T>& out = {}) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;
    const int n_h = prob.n_h;
    const int n_h_K = prob.n_h_K;

    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_uu = static_cast<size_t>(n_u) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x;
    const size_t sz_cu = static_cast<size_t>(n_c) * n_u;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;
    const size_t sz_hu = static_cast<size_t>(n_h) * n_u;

    const QpScaling<T>& s = prob.scaling;
    const T cost = *s.cost;

    Residuals<T> res{};

    // Stationarity: per-stage terms of H v + lin + A^T y, in the problem's
    // buffers.
    VecMap<T> hx(prob.stat_hess_x, n_x), ay(prob.stat_mult_x, n_x);
    VecMap<T> hu(prob.stat_hess_u, n_u), au(prob.stat_mult_u, n_u);
    auto acc = [&](const VecMap<T>& h, const T* lin, const VecMap<T>& a,
                   const T* scale) {
        for (int j = 0; j < h.size(); ++j) {
            const T f = T(1) / (cost * scale[j]);
            res.dual = std::max(res.dual,
                                NanToInf(std::abs(h[j] + lin[j] + a[j]) * f));
            res.scale_dual = std::max(
                res.scale_dual,
                f * std::max(std::abs(h[j]),
                             std::max(std::abs(lin[j]), std::abs(a[j]))));
        }
    };
    for (int k = out.x != nullptr ? 0 : 1; k <= horizon; ++k) {
        const bool last = k == horizon;
        ConstVecMap<T> xk(v.x + k * n_x, n_x), ksik(v.ksi + k * n_c, n_c);
        hx.noalias() = ConstMatMap<T>(prob.Q + k * sz_xx, n_x, n_x) * xk;
        ay = -ConstVecMap<T>(v.mu + k * n_x, n_x);
        ay.noalias() +=
            ConstMatMap<T>(prob.M + k * sz_cx, n_c, n_x).transpose() * ksik;
        if (last) {
            ay.noalias() += ConstMatMap<T>(prob.C_K, n_h_K, n_x).transpose() *
                            ConstVecMap<T>(v.nu_K, n_h_K);
        } else {
            hx.noalias() +=
                ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x).transpose() *
                ConstVecMap<T>(v.u + k * n_u, n_u);
            ay.noalias() +=
                ConstMatMap<T>(prob.A + k * sz_xx, n_x, n_x).transpose() *
                ConstVecMap<T>(v.mu + (k + 1) * n_x, n_x);
            if (n_h > 0)
                ay.noalias() +=
                    ConstMatMap<T>(prob.C + k * sz_hx, n_h, n_x).transpose() *
                    ConstVecMap<T>(v.nu + k * n_h, n_h);
        }
        if (k > 0) acc(hx, c.q + k * n_x, ay, s.x + k * n_x);
        if (out.x != nullptr)
            VecMap<T>(out.x + k * n_x, n_x) =
                hx + ConstVecMap<T>(c.q + k * n_x, n_x) + ay;
    }
    for (int k = 0; k < horizon; ++k) {
        hu.noalias() = ConstMatMap<T>(prob.R + k * sz_uu, n_u, n_u) *
                       ConstVecMap<T>(v.u + k * n_u, n_u);
        hu.noalias() += ConstMatMap<T>(prob.S + k * sz_ux, n_u, n_x) *
                        ConstVecMap<T>(v.x + k * n_x, n_x);
        au.noalias() =
            ConstMatMap<T>(prob.B + k * sz_xu, n_x, n_u).transpose() *
            ConstVecMap<T>(v.mu + (k + 1) * n_x, n_x);
        au.noalias() +=
            ConstMatMap<T>(prob.N + k * sz_cu, n_c, n_u).transpose() *
            ConstVecMap<T>(v.ksi + k * n_c, n_c);
        if (n_h > 0)
            au.noalias() +=
                ConstMatMap<T>(prob.D + k * sz_hu, n_h, n_u).transpose() *
                ConstVecMap<T>(v.nu + k * n_h, n_h);
        acc(hu, c.r + k * n_u, au, s.u + k * n_u);
        if (out.u != nullptr)
            VecMap<T>(out.u + k * n_u, n_u) =
                hu + ConstVecMap<T>(c.r + k * n_u, n_u) + au;
    }

    // Dynamics and equalities, one row at a time: no buffer is needed when only
    // the norm is. f takes the row to the original problem.
    auto eq_row = [&](T e, T f, T* out_e) {
        res.prim_eq = std::max(res.prim_eq, NanToInf(std::abs(e) * f));
        if (out_e != nullptr) *out_e = e;
    };
    for (int k = 0; k < horizon; ++k) {
        ConstVecMap<T> xk(v.x + k * n_x, n_x), uk(v.u + k * n_u, n_u);
        ConstMatMap<T> A(prob.A + k * sz_xx, n_x, n_x),
            B(prob.B + k * sz_xu, n_x, n_u);
        for (int j = 0; j < n_x; ++j) {
            const int row = k * n_x + j;
            eq_row(
                c.b[row] - v.x[row + n_x] + A.row(j).dot(xk) + B.row(j).dot(uk),
                s.x[row + n_x], out.b != nullptr ? out.b + row : nullptr);
        }
        if (n_h == 0) continue;
        ConstMatMap<T> C(prob.C + k * sz_hx, n_h, n_x),
            D(prob.D + k * sz_hu, n_h, n_u);
        for (int j = 0; j < n_h; ++j) {
            const int row = k * n_h + j;
            eq_row(c.d[row] + C.row(j).dot(xk) + D.row(j).dot(uk),
                   T(1) / s.h[row], out.d != nullptr ? out.d + row : nullptr);
        }
    }
    ConstMatMap<T> C_K(prob.C_K, n_h_K, n_x);
    ConstVecMap<T> x_end(v.x + horizon * n_x, n_x);
    for (int j = 0; j < n_h_K; ++j)
        eq_row(c.d_K[j] + C_K.row(j).dot(x_end), T(1) / s.h_K[j],
               out.d_K != nullptr ? out.d_K + j : nullptr);
    res.scale_prim_eq = AbsMax(AbsMax(T(0), v.x, s.x, (horizon + 1) * n_x), v.u,
                               s.u, horizon * n_u);

    ConstraintEval(prob, v.x, v.u, w);
    return res;
}

}  // namespace cpu
}  // namespace bocqp

#endif  // SRC_CPU_QP_COMMON_H_
