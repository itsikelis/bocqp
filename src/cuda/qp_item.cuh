#ifndef SRC_CUDA_QP_ITEM_CUH_
#define SRC_CUDA_QP_ITEM_CUH_
// Method-agnostic per-item building blocks for the inequality-constrained QP
// (ADMM now, interior point later). Block-cooperative: all threads call with
// identical arguments; every function ends with __syncthreads().
#include "cuda/riccati_item.cuh"
#include "diffsqp/qp.h"

namespace diffsqp {
namespace cuda_detail {

// Per-item views of the inequality data.
template <class T>
struct IneqItem {
    int n_c;
    const T *M, *N, *n, *lb, *ub;
    __device__ IneqItem(const InequalityConstraints<T>& c,
                        const LqrProblem<T>& prob, size_t i) {
        const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
        n_c = c.n_c;
        M = c.M + i * horizon * n_c * n_x;
        N = c.N + i * (horizon - 1) * n_c * n_u;
        n = c.n + i * horizon * n_c;
        lb = c.lb + i * horizon * n_c;
        ub = c.ub + i * horizon * n_c;
    }
};

// Augmented cost matrices (Q_c, q_c, R_c, r_c, S_c); same shapes as Q, q, R, r,
// S. Holds batch-level pointers, or per-item ones after item().
template <class T>
struct AugBuffers {
    T *Qc, *qc, *Rc, *rc, *Sc;
    __host__ __device__ AugBuffers ForItem(const LqrProblem<T>& prob,
                                           size_t i) const {
        const size_t horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u;
        return {Qc + i * horizon * n_x * n_x, qc + i * horizon * n_x,
                Rc + i * (horizon - 1) * n_u * n_u,
                rc + i * (horizon - 1) * n_u,
                Sc + i * (horizon - 1) * n_u * n_x};
    }
};

// Copy of `prob` whose cost pointers point at the (batch-level) augmented
// buffers, so the Riccati item functions solve the augmented LQR unchanged.
// Works for LqrProblem and EqLqrProblem.
template <class Prob, class T>
__host__ __device__ Prob MakeAugProblem(const Prob& prob,
                                        const AugBuffers<T>& aug) {
    Prob a = prob;
    a.Q = aug.Qc;
    a.q = aug.qc;
    a.R = aug.Rc;
    a.r = aug.rc;
    a.S = aug.Sc;
    return a;
}

// Q_c = Q + M^T diag(w) M + sigma I,  R_c = R + N^T diag(w) N + sigma I,  S_c =
// S + N^T diag(w) M. w is a per-row weight [horizon, n_c] (ADMM: rho; IPM:
// lambda / s). All stages in parallel.
template <class T>
__device__ void AugmentQuadratic(const LqrProblem<T>& prob, const Item<T>& nom,
                                 const IneqItem<T>& c, const T* w, T sigma,
                                 const AugBuffers<T>& aug) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = c.n_c;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_ux = static_cast<size_t>(n_u) * n_x,
                 sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (size_t idx = threadIdx.x; idx < horizon * sz_xx; idx += blockDim.x) {
        const size_t k = idx / sz_xx;
        const int a = (idx % sz_xx) / n_x, b = idx % n_x;
        const T* Mk = c.M + k * sz_cx;
        const T* wk = w + k * n_c;
        T s = nom.Q[idx] + (a == b ? sigma : T(0));
        for (int j = 0; j < n_c; ++j)
            s += Mk[j * n_x + a] * wk[j] * Mk[j * n_x + b];
        aug.Qc[idx] = s;
    }
    for (size_t idx = threadIdx.x; idx < (horizon - 1) * sz_uu;
         idx += blockDim.x) {
        const size_t k = idx / sz_uu;
        const int a = (idx % sz_uu) / n_u, b = idx % n_u;
        const T* Nk = c.N + k * sz_cu;
        const T* wk = w + k * n_c;
        T s = nom.R[idx] + (a == b ? sigma : T(0));
        for (int j = 0; j < n_c; ++j)
            s += Nk[j * n_u + a] * wk[j] * Nk[j * n_u + b];
        aug.Rc[idx] = s;
    }
    for (size_t idx = threadIdx.x; idx < (horizon - 1) * sz_ux;
         idx += blockDim.x) {
        const size_t k = idx / sz_ux;
        const int a = (idx % sz_ux) / n_x, b = idx % n_x;
        const T* Mk = c.M + k * sz_cx;
        const T* Nk = c.N + k * sz_cu;
        const T* wk = w + k * n_c;
        T s = nom.S[idx];
        for (int j = 0; j < n_c; ++j)
            s += Nk[j * n_u + a] * wk[j] * Mk[j * n_x + b];
        aug.Sc[idx] = s;
    }
    __syncthreads();
}

// q_c = q + M^T g - sigma dx_ref,  r_c = r + N^T g - sigma du_ref,  g per row
// [horizon, n_c].
template <class T>
__device__ void AugmentLinear(const LqrProblem<T>& prob, const Item<T>& nom,
                              const IneqItem<T>& c, const T* g, T sigma,
                              const T* dx_ref, const T* du_ref,
                              const AugBuffers<T>& aug) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = c.n_c;
    const size_t sz_cx = static_cast<size_t>(n_c) * n_x,
                 sz_cu = static_cast<size_t>(n_c) * n_u;
    for (int idx = threadIdx.x; idx < horizon * n_x; idx += blockDim.x) {
        const int k = idx / n_x, a = idx % n_x;
        const T* Mk = c.M + k * sz_cx;
        T s = nom.q[idx] - sigma * dx_ref[idx];
        for (int j = 0; j < n_c; ++j) s += Mk[j * n_x + a] * g[k * n_c + j];
        aug.qc[idx] = s;
    }
    for (int idx = threadIdx.x; idx < (horizon - 1) * n_u; idx += blockDim.x) {
        const int k = idx / n_u, a = idx % n_u;
        const T* Nk = c.N + k * sz_cu;
        T s = nom.r[idx] - sigma * du_ref[idx];
        for (int j = 0; j < n_c; ++j) s += Nk[j * n_u + a] * g[k * n_c + j];
        aug.rc[idx] = s;
    }
    __syncthreads();
}

// out_k = M_k dx_k + N_k du_k (no offset n; terminal stage: M only), out
// [horizon, n_c].
template <class T>
__device__ void ConstraintEval(const LqrProblem<T>& prob, const IneqItem<T>& c,
                               const T* dx, const T* du, T* out) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = c.n_c;
    for (int idx = threadIdx.x; idx < horizon * n_c; idx += blockDim.x) {
        const int k = idx / n_c;
        const T* Mrow = c.M + static_cast<size_t>(idx) * n_x;
        T s = T(0);
        for (int a = 0; a < n_x; ++a) s += Mrow[a] * dx[k * n_x + a];
        if (k < horizon - 1) {
            const T* Nrow = c.N + static_cast<size_t>(idx) * n_u;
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

// Stationarity of the original QP at (dx, du) with dynamics multipliers mu,
// equality multipliers nu and inequality multipliers xi (block-reduced, NaN ->
// inf):
//   x rows (k >= 1): Q dx + S^T du + q - mu_k + A^T mu_{k+1} + M^T xi (+ C^T
//   nu) u rows:          (R + gamma I) du + S dx + r + B^T mu_{k+1} + N^T xi (+
//   D^T nu)
// (no S, A, C terms at the terminal stage; dx_0 is fixed so its rows are
// skipped).
template <class T, bool has_eq>
__device__ Stationarity<T> QpStationarity(const LqrProblem<T>& prob,
                                          const Item<T>& nom,
                                          const EqItem<T>& eq,
                                          const IneqItem<T>& c, const T* dx,
                                          const T* du, const T* mu, const T* nu,
                                          const T* xi) {
    const int horizon = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
              n_c = c.n_c, n_h = has_eq ? eq.n_h : 0;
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
    for (int idx = threadIdx.x; idx < horizon * n_xu; idx += blockDim.x) {
        const int k = idx / n_xu, col = idx % n_xu;
        const bool last = k == horizon - 1;
        T hx = T(0), lin, ay = T(0);
        if (col < n_x) {
            if (k == 0) continue;
            const int a = col;
            for (int j = 0; j < n_x; ++j)
                hx += nom.Q[k * sz_xx + a * n_x + j] * dx[k * n_x + j];
            lin = nom.q[k * n_x + a];
            ay = -mu[k * n_x + a];
            for (int j = 0; j < n_c; ++j)
                ay += c.M[k * sz_cx + j * n_x + a] * xi[k * n_c + j];
            if (!last) {
                for (int j = 0; j < n_u; ++j)
                    hx += nom.S[k * sz_ux + j * n_x + a] * du[k * n_u + j];
                for (int j = 0; j < n_x; ++j)
                    ay +=
                        nom.A[k * sz_xx + j * n_x + a] * mu[(k + 1) * n_x + j];
                if constexpr (has_eq) {
                    for (int j = 0; j < n_h; ++j)
                        ay += eq.C[k * sz_hx + j * n_x + a] * nu[k * n_h + j];
                }
            }
        } else {
            if (last) continue;
            const int a = col - n_x;
            for (int j = 0; j < n_u; ++j)
                hx += nom.R[k * sz_uu + a * n_u + j] * du[k * n_u + j];
            hx += prob.gamma * du[k * n_u + a];
            for (int j = 0; j < n_x; ++j)
                hx += nom.S[k * sz_ux + a * n_x + j] * dx[k * n_x + j];
            lin = nom.r[k * n_u + a];
            for (int j = 0; j < n_x; ++j)
                ay += nom.B[k * sz_xu + j * n_u + a] * mu[(k + 1) * n_x + j];
            for (int j = 0; j < n_c; ++j)
                ay += c.N[k * sz_cu + j * n_u + a] * xi[k * n_c + j];
            if constexpr (has_eq) {
                for (int j = 0; j < n_h; ++j)
                    ay += eq.D[k * sz_hu + j * n_u + a] * nu[k * n_h + j];
            }
        }
        const T res = fabs(hx + lin + ay);
        rmax = fmax(rmax, res != res ? T(INFINITY) : res);
        nmax = fmax(nmax, fmax(fabs(hx), fmax(fabs(lin), fabs(ay))));
    }
    return {cuda_la::BlockMax(rmax), cuda_la::BlockMax(nmax)};
}

}  // namespace cuda_detail
}  // namespace diffsqp

#endif  // SRC_CUDA_QP_ITEM_CUH_
