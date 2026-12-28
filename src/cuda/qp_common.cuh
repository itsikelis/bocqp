#ifndef SRC_CUDA_QP_COMMON_CUH_
#define SRC_CUDA_QP_COMMON_CUH_
// Parts of the inequality-constrained LQR shared by the ADMM and the IPM.
// `Problem` is AdmmProblem or IpmProblem, which use the same names for the
// fields read here.
// Block-cooperative: every thread of the block calls them with identical
// arguments, and the arrays they write are visible to the whole block on
// return.
#include <cstddef>

#include "common/math_util.h"
#include "common/residuals.h"
#include "cuda/linalg.cuh"

namespace bocqp {
namespace cuda {

// Q_c = Q + M^T diag(w) M + shift I
// R_c = R + N^T diag(w) N + shift I,
// S_c = S + N^T diag(w) M,
// with one weight per constraint row, w [horizon+1, n_c]. Q and R are
// symmetric. All stages in parallel. Constraint rows are often sparse (bounds,
// contact forces) and the threads of a warp mostly share a, so the zeros are
// worth skipping.
template <class T, template <class, bool> class Problem>
__device__ void AugmentQuadratic(const Problem<T, false>& prob, const T* w,
                                 T shift) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 tri_x = static_cast<size_t>(n_x) * (n_x + 1) / 2,
                 tri_u = static_cast<size_t>(n_u) * (n_u + 1) / 2,
                 sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (size_t idx = threadIdx.x; idx < (horizon + 1) * tri_x;
         idx += blockDim.x) {
        const size_t k = idx / tri_x;
        int a, b;
        la::LowerIndex(idx % tri_x, n_x, &a, &b);
        const T* Mk = prob.M + k * sz_cx;
        const T* wk = w + k * n_c;
        const T* Qk = prob.Q + k * sz_xx;
        T* Qck = prob.Qc + k * sz_xx;
        T s = Qk[a * n_x + b] + (a == b ? shift : T(0));
        s += la::SparseDot(n_c, wk, Mk + a, n_x, Mk + b, n_x);
        Qck[a * n_x + b] = s;
        Qck[b * n_x + a] = s;
    }
    for (size_t idx = threadIdx.x; idx < horizon * tri_u; idx += blockDim.x) {
        const size_t k = idx / tri_u;
        int a, b;
        la::LowerIndex(idx % tri_u, n_u, &a, &b);
        const T* Nk = prob.N + k * sz_cu;
        const T* wk = w + k * n_c;
        const T* Rk = prob.R + k * sz_uu;
        T* Rck = prob.Rc + k * sz_uu;
        T s = Rk[a * n_u + b] + (a == b ? shift : T(0));
        s += la::SparseDot(n_c, wk, Nk + a, n_u, Nk + b, n_u);
        Rck[a * n_u + b] = s;
        Rck[b * n_u + a] = s;
    }
    for (size_t idx = threadIdx.x; idx < horizon * sz_ux; idx += blockDim.x) {
        const size_t k = idx / sz_ux;
        const int a = (idx % sz_ux) / n_x, b = idx % n_x;
        const T* Mk = prob.M + k * sz_cx;
        const T* Nk = prob.N + k * sz_cu;
        const T* wk = w + k * n_c;
        T s = prob.S[idx];
        s += la::SparseDot(n_c, wk, Nk + a, n_u, Mk + b, n_x);
        prob.Sc[idx] = s;
    }
    __syncthreads();
}

// out_k = M_k x_k + N_k u_k, without the offset n (terminal stage: M only).
// x [horizon+1, n_x], u [horizon, n_u], out [horizon+1, n_c].
template <class T, template <class, bool> class Problem>
__device__ void ConstraintEval(const Problem<T, false>& prob, const T* x,
                               const T* u, T* out) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;

    for (int idx = threadIdx.x; idx < (horizon + 1) * n_c; idx += blockDim.x) {
        const int k = idx / n_c;
        const T* Mrow = prob.M + static_cast<size_t>(idx) * n_x;
        T s = T(0);
        for (int a = 0; a < n_x; ++a) s += Mrow[a] * x[k * n_x + a];
        if (k < horizon) {
            const T* Nrow = prob.N + static_cast<size_t>(idx) * n_u;
            for (int a = 0; a < n_u; ++a) s += Nrow[a] * u[k * n_u + a];
        }
        out[idx] = s;
    }
    __syncthreads();
}

// Residuals of the stationarity, the dynamics and the equalities at the point v
// with the constant terms c, and their scales (block-reduced, NaN -> inf). The
// stationarity rows are
//   x (k >= 1): Q x + S^T u + q - mu_k + A^T mu_{k+1} + M^T ksi + C^T nu
//   u:          R u + S x + r + B^T mu_{k+1} + N^T ksi + D^T nu
// (no S, A, C terms but C_K^T nu_K at the terminal stage; x_0 is fixed so its
// rows are left out). The caller adds the residuals of the inequalities
// (prim_ineq, scale_prim_ineq, gap; 0 here) from w = M x + N u [horizon+1,
// n_c], which is written last and may alias v.ksi. With `write`, the rows
// are also written to `out`, including the stationarity in x_0, which is left
// out of the norms. The residuals and scales are those of the original problem
// (docs/ruiz_math.tex, (12)), the rows in `out` those of the scaled one;
// prob.scaling is only read if `scaled`, as this takes measurable time. Of
// `prob`, only the matrices, the dimensions and the scaling are used.
template <bool write = false, class T, template <class, bool> class Problem>
__device__ Residuals<T> CalculateResiduals(const Problem<T, false>& prob,
                                           const KktPoint<T>& v,
                                           const KktOffsets<T>& c, T* w,
                                           bool scaled,
                                           const KktRows<T>& out = {}) {
    const int horizon = prob.horizon;
    const int n_x = prob.n_x;
    const int n_u = prob.n_u;
    const int n_c = prob.n_c;
    const int n_h = prob.n_h;
    const int n_h_K = prob.n_h_K;
    const int n_xu = n_x + n_u;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x;
    const size_t sz_xu = static_cast<size_t>(n_x) * n_u;
    const size_t sz_uu = static_cast<size_t>(n_u) * n_u;
    const size_t sz_ux = static_cast<size_t>(n_u) * n_x;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x;
    const size_t sz_cu = static_cast<size_t>(n_c) * n_u;
    const size_t sz_hx = static_cast<size_t>(n_h) * n_x;
    const size_t sz_hu = static_cast<size_t>(n_h) * n_u;

    const T* x = v.x;
    const T* u = v.u;
    const T* mu = v.mu;
    const T* nu = v.nu;
    const T* ksi = v.ksi;
    const QpScaling<T>& s = prob.scaling;
    const T cost = scaled ? *s.cost : T(1);

    // Stationarity, and the largest |x| and |u|
    T rmax = T(0), nmax = T(0), vmax = T(0);
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_xu; idx += blockDim.x) {
        const int k = idx / n_xu, col = idx % n_xu;
        const bool last = k == horizon;
        T hx = T(0), lin, ay = T(0), scale;
        if (col < n_x) {
            const int a = col;
            scale = scaled ? s.x[k * n_x + a] : T(1);
            vmax = fmax(vmax, NanToInf(fabs(x[k * n_x + a]) * scale));
            if (k == 0 && !write) continue;
            for (int j = 0; j < n_x; ++j)
                hx += prob.Q[k * sz_xx + a * n_x + j] * x[k * n_x + j];
            lin = c.q[k * n_x + a];
            ay = -mu[k * n_x + a];
            for (int j = 0; j < n_c; ++j)
                ay += prob.M[k * sz_cx + j * n_x + a] * ksi[k * n_c + j];
            if (last) {
                for (int j = 0; j < n_h_K; ++j)
                    ay += prob.C_K[j * n_x + a] * v.nu_K[j];
            } else {
                for (int j = 0; j < n_u; ++j)
                    hx += prob.S[k * sz_ux + j * n_x + a] * u[k * n_u + j];
                for (int j = 0; j < n_x; ++j)
                    ay +=
                        prob.A[k * sz_xx + j * n_x + a] * mu[(k + 1) * n_x + j];
                if (n_h > 0) {
                    for (int j = 0; j < n_h; ++j)
                        ay += prob.C[k * sz_hx + j * n_x + a] * nu[k * n_h + j];
                }
            }
        } else {
            if (last) continue;
            const int a = col - n_x;
            scale = scaled ? s.u[k * n_u + a] : T(1);
            vmax = fmax(vmax, NanToInf(fabs(u[k * n_u + a]) * scale));
            for (int j = 0; j < n_u; ++j)
                hx += prob.R[k * sz_uu + a * n_u + j] * u[k * n_u + j];
            for (int j = 0; j < n_x; ++j)
                hx += prob.S[k * sz_ux + a * n_x + j] * x[k * n_x + j];
            lin = c.r[k * n_u + a];
            for (int j = 0; j < n_x; ++j)
                ay += prob.B[k * sz_xu + j * n_u + a] * mu[(k + 1) * n_x + j];
            for (int j = 0; j < n_c; ++j)
                ay += prob.N[k * sz_cu + j * n_u + a] * ksi[k * n_c + j];
            if (n_h > 0) {
                for (int j = 0; j < n_h; ++j)
                    ay += prob.D[k * sz_hu + j * n_u + a] * nu[k * n_h + j];
            }
        }
        const T e = hx + lin + ay;
        if (write) {
            if (col < n_x)
                out.x[k * n_x + col] = e;
            else
                out.u[k * n_u + col - n_x] = e;
            if (k == 0 && col < n_x) continue;
        }
        const T f = scaled ? T(1) / (cost * scale) : T(1);
        rmax = fmax(rmax, NanToInf(fabs(e) * f));
        nmax = fmax(nmax, f * fmax(fabs(hx), fmax(fabs(lin), fabs(ay))));
    }

    // Dynamics and equalities: n_x + n_h rows per stage, then the terminal ones
    const int n_xh = n_x + n_h;
    T emax = T(0);
    for (int idx = threadIdx.x; idx < horizon * n_xh; idx += blockDim.x) {
        const int k = idx / n_xh, row = idx % n_xh;
        const bool dyn = row < n_x;
        const int i = dyn ? k * n_x + row : k * n_h + row - n_x;
        const T* Lx = (dyn ? prob.A : prob.C) + static_cast<size_t>(i) * n_x;
        const T* Lu = (dyn ? prob.B : prob.D) + static_cast<size_t>(i) * n_u;
        T e = dyn ? c.b[i] - x[i + n_x] : c.d[i];
        for (int j = 0; j < n_x; ++j) e += Lx[j] * x[k * n_x + j];
        for (int j = 0; j < n_u; ++j) e += Lu[j] * u[k * n_u + j];
        if (write) (dyn ? out.b : out.d)[i] = e;
        T f = T(1);
        if (scaled) f = dyn ? s.x[i + n_x] : T(1) / s.h[i];
        emax = fmax(emax, NanToInf(fabs(e) * f));
    }
    for (int idx = threadIdx.x; idx < n_h_K; idx += blockDim.x) {
        T e = c.d_K[idx];
        for (int j = 0; j < n_x; ++j)
            e += prob.C_K[idx * n_x + j] * x[horizon * n_x + j];
        if (write) out.d_K[idx] = e;
        const T f = scaled ? T(1) / s.h_K[idx] : T(1);
        emax = fmax(emax, NanToInf(fabs(e) * f));
    }

    Residuals<T> res{};
    res.dual = la::BlockMax(rmax);
    res.scale_dual = la::BlockMax(nmax);
    res.prim_eq = la::BlockMax(emax);
    res.scale_prim_eq = la::BlockMax(vmax);
    // The barriers of BlockMax come after every read of v.ksi.
    ConstraintEval(prob, x, u, w);
    return res;
}

}  // namespace cuda
}  // namespace bocqp

#endif  // SRC_CUDA_QP_COMMON_CUH_
