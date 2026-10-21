#ifndef SRC_CUDA_QP_ITEM_CUH_
#define SRC_CUDA_QP_ITEM_CUH_
// Method-agnostic per-item building blocks for the inequality-constrained QP
// (ADMM now, interior point later). Block-cooperative: all threads call with
// identical arguments; every function ends with __syncthreads().
#include "cuda/riccati_single.cuh"
#include "bsqp/qp.h"

namespace bsqp {
namespace cuda {

// Augmented cost matrices (Q_c, q_c, R_c, r_c, S_c); same shapes as Q, q, R, r,
// S. Holds batch-level pointers, after AtBatchIdx().
template <class T>
struct AugBuffers {
    T *Qc;
    T *qc;
    T *Rc;
    T *rc;
    T *Sc;

    __host__ __device__ AugBuffers AtBatchIdx(const QpProblem<T>& prob,
                                           size_t i) const {
        const size_t horizon = prob.horizon;
        const size_t n_x = prob.n_x;
        const size_t n_u = prob.n_u;

        return {Qc + i * (horizon + 1) * n_x * n_x,
                qc + i * (horizon + 1) * n_x, Rc + i * horizon * n_u * n_u,
                rc + i * horizon * n_u, Sc + i * horizon * n_u * n_x};
    }
};

// Inner LQR of the QP: the dynamics and equalities of `prob` with the
// (batch-level) augmented cost.
template <class T>
__host__ __device__ LqrProblem<T> MakeAugProblem(const QpProblem<T>& prob,
                                                 const AugBuffers<T>& aug) {
    LqrProblem<T> a{};
    a.n_batch = prob.n_batch;
    a.horizon = prob.horizon;
    a.n_x = prob.n_x;
    a.n_u = prob.n_u;
    a.A = prob.A;
    a.B = prob.B;
    a.b = prob.b;
    a.Q = aug.Qc;
    a.q = aug.qc;
    a.R = aug.Rc;
    a.r = aug.rc;
    a.S = aug.Sc;
    a.n_h = prob.n_h;
    a.C = prob.C;
    a.D = prob.D;
    a.d = prob.d;
    return a;
}

// Solution of the inner LQR: dx, du, mu, nu are those of the QP solution, the
// rest (Ku, ku, P, p, Knu, knu) is taken from `buf`.
template <class T>
__host__ __device__ LqrSolution<T> MakeLqrSolution(const QpSolution<T>& sol,
                                                   LqrSolution<T> buf) {
    buf.dx = sol.dx;
    buf.du = sol.du;
    buf.mu = sol.mu;
    buf.nu = sol.nu;
    return buf;
}

// Q_c = Q + M^T diag(w) M + sigma I,  R_c = R + N^T diag(w) N + sigma I,  S_c =
// S + N^T diag(w) M. w is a per-row weight [horizon+1, n_c] (ADMM: rho; IPM:
// lambda / s). All stages in parallel.
template <class T>
__device__ void AugmentQuadratic(const QpProblemSingle<T>& prob, const T* w,
                                 T sigma, const AugBuffers<T>& aug) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (size_t idx = threadIdx.x; idx < (horizon + 1) * sz_xx;
         idx += blockDim.x) {
        const size_t k = idx / sz_xx;
        const int a = (idx % sz_xx) / n_x, b = idx % n_x;
        const T* Mk = prob.M + k * sz_cx;
        const T* wk = w + k * n_c;
        T s = prob.Q[idx] + (a == b ? sigma : T(0));
        for (int j = 0; j < n_c; ++j)
            s += Mk[j * n_x + a] * wk[j] * Mk[j * n_x + b];
        aug.Qc[idx] = s;
    }
    for (size_t idx = threadIdx.x; idx < horizon * sz_uu; idx += blockDim.x) {
        const size_t k = idx / sz_uu;
        const int a = (idx % sz_uu) / n_u, b = idx % n_u;
        const T* Nk = prob.N + k * sz_cu;
        const T* wk = w + k * n_c;
        T s = prob.R[idx] + (a == b ? sigma : T(0));
        for (int j = 0; j < n_c; ++j)
            s += Nk[j * n_u + a] * wk[j] * Nk[j * n_u + b];
        aug.Rc[idx] = s;
    }
    for (size_t idx = threadIdx.x; idx < horizon * sz_ux; idx += blockDim.x) {
        const size_t k = idx / sz_ux;
        const int a = (idx % sz_ux) / n_x, b = idx % n_x;
        const T* Mk = prob.M + k * sz_cx;
        const T* Nk = prob.N + k * sz_cu;
        const T* wk = w + k * n_c;
        T s = prob.S[idx];
        for (int j = 0; j < n_c; ++j)
            s += Nk[j * n_u + a] * wk[j] * Mk[j * n_x + b];
        aug.Sc[idx] = s;
    }
    __syncthreads();
}

// q_c = q + M^T g - sigma dx_ref,  r_c = r + N^T g - sigma du_ref,  g per row
// [horizon+1, n_c].
template <class T>
__device__ void AugmentLinear(const QpProblemSingle<T>& prob, const T* g,
                              T sigma, const T* dx_ref, const T* du_ref,
                              const AugBuffers<T>& aug) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_x; idx += blockDim.x) {
        const int k = idx / n_x, a = idx % n_x;
        const T* Mk = prob.M + k * sz_cx;
        T s = prob.q[idx] - sigma * dx_ref[idx];
        for (int j = 0; j < n_c; ++j) s += Mk[j * n_x + a] * g[k * n_c + j];
        aug.qc[idx] = s;
    }
    for (int idx = threadIdx.x; idx < horizon * n_u; idx += blockDim.x) {
        const int k = idx / n_u, a = idx % n_u;
        const T* Nk = prob.N + k * sz_cu;
        T s = prob.r[idx] - sigma * du_ref[idx];
        for (int j = 0; j < n_c; ++j) s += Nk[j * n_u + a] * g[k * n_c + j];
        aug.rc[idx] = s;
    }
    __syncthreads();
}

// out_k = M_k dx_k + N_k du_k (no offset n; terminal stage: M only), out
// [horizon+1, n_c].
template <class T>
__device__ void ConstraintEval(const QpProblemSingle<T>& prob, const T* dx,
                               const T* du, T* out) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c;
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_c; idx += blockDim.x) {
        const int k = idx / n_c;
        const T* Mrow = prob.M + static_cast<size_t>(idx) * n_x;
        T s = T(0);
        for (int a = 0; a < n_x; ++a) s += Mrow[a] * dx[k * n_x + a];
        if (k < horizon) {
            const T* Nrow = prob.N + static_cast<size_t>(idx) * n_u;
            for (int a = 0; a < n_u; ++a) s += Nrow[a] * du[k * n_u + a];
        }
        out[idx] = s;
    }
    __syncthreads();
}

template <class T>
struct Stationarity {
    T res;   // || H x + q + A^T y ||_inf
    T norm;  // max(||H x||, ||q||, ||A^T y||)_inf (OSQP-style normalizer)
};

// Stationarity of the original QP at the (dx, du) of `sol`, with dynamics
// multipliers mu, equality multipliers nu and inequality multipliers xi =
// ineq_mult (block-reduced, NaN -> inf):
//   x rows (k >= 1): Q dx + S^T du + q - mu_k + A^T mu_{k+1} + M^T xi (+ C^T
//   nu) u rows:          (R + gamma I) du + S dx + r + B^T mu_{k+1} + N^T xi (+
//   D^T nu)
// (no S, A, C terms at the terminal stage; dx_0 is fixed so its rows are
// skipped).
template <class T, bool has_eq>
__device__ Stationarity<T> QpStationarity(const QpParameters<T>& params,
                                          const QpProblemSingle<T>& prob,
                                          const QpSolutionSingle<T>& sol) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = prob.n_c, n_h = has_eq ? prob.n_h : 0;
    const T *dx = sol.dx, *du = sol.du, *mu = sol.mu, *nu = sol.nu,
            *xi = sol.ineq_mult;
    const int n_xu = n_x + n_u;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u,
                 sz_hx = static_cast<size_t>(n_h) * n_x,
                 sz_hu = static_cast<size_t>(n_h) * n_u;
    T rmax = T(0), nmax = T(0);
    for (int idx = threadIdx.x; idx < (horizon + 1) * n_xu; idx += blockDim.x) {
        const int k = idx / n_xu, col = idx % n_xu;
        const bool last = k == horizon;
        T hx = T(0), lin, ay = T(0);
        if (col < n_x) {
            if (k == 0) continue;
            const int a = col;
            for (int j = 0; j < n_x; ++j)
                hx += prob.Q[k * sz_xx + a * n_x + j] * dx[k * n_x + j];
            lin = prob.q[k * n_x + a];
            ay = -mu[k * n_x + a];
            for (int j = 0; j < n_c; ++j)
                ay += prob.M[k * sz_cx + j * n_x + a] * xi[k * n_c + j];
            if (!last) {
                for (int j = 0; j < n_u; ++j)
                    hx += prob.S[k * sz_ux + j * n_x + a] * du[k * n_u + j];
                for (int j = 0; j < n_x; ++j)
                    ay +=
                        prob.A[k * sz_xx + j * n_x + a] * mu[(k + 1) * n_x + j];
                if constexpr (has_eq) {
                    for (int j = 0; j < n_h; ++j)
                        ay += prob.C[k * sz_hx + j * n_x + a] * nu[k * n_h + j];
                }
            }
        } else {
            if (last) continue;
            const int a = col - n_x;
            for (int j = 0; j < n_u; ++j)
                hx += prob.R[k * sz_uu + a * n_u + j] * du[k * n_u + j];
            hx += params.lqr.gamma * du[k * n_u + a];
            for (int j = 0; j < n_x; ++j)
                hx += prob.S[k * sz_ux + a * n_x + j] * dx[k * n_x + j];
            lin = prob.r[k * n_u + a];
            for (int j = 0; j < n_x; ++j)
                ay += prob.B[k * sz_xu + j * n_u + a] * mu[(k + 1) * n_x + j];
            for (int j = 0; j < n_c; ++j)
                ay += prob.N[k * sz_cu + j * n_u + a] * xi[k * n_c + j];
            if constexpr (has_eq) {
                for (int j = 0; j < n_h; ++j)
                    ay += prob.D[k * sz_hu + j * n_u + a] * nu[k * n_h + j];
            }
        }
        const T res = fabs(hx + lin + ay);
        rmax = fmax(rmax, res != res ? T(INFINITY) : res);
        nmax = fmax(nmax, fmax(fabs(hx), fmax(fabs(lin), fabs(ay))));
    }
    return {cuda_la::BlockMax(rmax), cuda_la::BlockMax(nmax)};
}

}  // namespace cuda
}  // namespace bsqp

#endif  // SRC_CUDA_QP_ITEM_CUH_
