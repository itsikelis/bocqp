#ifndef SRC_CUDA_RICCATI_SINGLE_CUH_
#define SRC_CUDA_RICCATI_SINGLE_CUH_
// Per-batch-item square-root Riccati recursion as block-cooperative device
// functions: every thread of the block owning the item calls them with
// identical arguments. The functions take a single-item view, r.Item(i). See
// src/cpu/riccati_single.h for the method and the notation.
//
// A barrier costs as much as a small matrix-vector product, so the solve is
// arranged differently from the CPU one: the factorization also stores P, the
// feedback K and the closed-loop matrix Acl = A + B K, which leaves one barrier
// per stage in each recursion,
//   h_k = v2 - W v1  with v = Pi^T [H+ b + h+; d],
//   p_k = c_k + Acl^T (p+ + P+ e),
//   x+  = Acl x + B l + b,
//   [eta+; nu] = Pi [g - W^T eta; eta],
// and everything else runs over all stages at once.
#include "bocqp/riccati.h"
#include "common/math_util.h"
#include "common/riccati_util.h"
#include "cuda/linalg.cuh"

namespace bocqp {
namespace cuda {

namespace internal {

// F_K in the last slot of factors.fac, and P_K.
template <class T>
__device__ bool FactorizeTerminal(const RiccatiItem<T>& r, T* work) {
    const int n_x = r.n_x, n_ux = r.n_u + r.n_x;
    const size_t horizon = r.horizon;
    T* F = r.factors.fac + horizon * n_ux * n_ux;
    const T* Q = r.Q + horizon * n_x * n_x;
    for (int idx = threadIdx.x; idx < n_x * n_x; idx += blockDim.x)
        F[idx / n_x * n_ux + idx % n_x] = Q[idx];
    __syncthreads();
    return la::SemiCholFactor(F, n_x, n_ux, 0,
                              r.factors.P + horizon * n_x * n_x, work);
}

// out = P v + c for the stages 1..horizon, where the arrays v, c and out start;
// c may be null.
template <class T>
__device__ void ApplyCostToGo(const RiccatiItem<T>& r, const T* v, const T* c,
                              T* out) {
    const RiccatiFactors<T>& s = r.factors;
    const int n_x = r.n_x, horizon = r.horizon;
    for (int idx = threadIdx.x; idx < horizon * n_x; idx += blockDim.x) {
        const int k = idx / n_x, a = idx % n_x;
        out[idx] =
            (c ? c[idx] : T(0)) +
            la::Dot(n_x, s.P + ((static_cast<size_t>(k) + 1) * n_x + a) * n_x,
                    1, v + k * n_x, 1);
    }
    __syncthreads();
}

// x <- L^{-1} x (forward), then L^{-T} x (backward), by the calling thread
// alone.
template <bool forward, bool backward, class T>
__device__ void Trsv(const T* L, int n, int ld, T* x) {
    if (forward) {
        for (int i = 0; i < n; ++i)
            x[i] = (x[i] - la::Dot(i, L + i * ld, 1, x, 1)) / L[i * ld + i];
    }
    if (backward) {
        for (int i = n - 1; i >= 0; --i)
            x[i] = (x[i] - la::Dot(n - i - 1, L + (i + 1) * ld + i, ld,
                                   x + i + 1, 1)) /
                   L[i * ld + i];
    }
}

// The feedback K of u = K x + l and Acl = A + B K. Kb = -Lam^-T L^T goes to the
// free block above F in fac. It is K without equalities; with them, K = Ky + Z
// Kb replaces Ky, and W = L2 L1^-1 replaces L2.
template <class T>
__device__ void StoreClosedLoop(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x, horizon = r.horizon;
    const int n_s = n_x + r.n_h;
    const bool eq = r.HasEq();
    for (int idx = tid; idx < horizon * n_x; idx += n_threads) {
        const int k = idx / n_x, c = idx % n_x, nz = n_u - (eq ? s.rho[k] : 0);
        T* N = s.fac + static_cast<size_t>(k) * n_ux * n_ux;
        const T* l = N + (nz + c) * n_ux;
        T* x = N + nz + c;
        for (int i = nz - 1; i >= 0; --i)
            x[i * n_ux] = (-l[i] - la::Dot(nz - i - 1, N + (i + 1) * n_ux + i,
                                           n_ux, x + (i + 1) * n_ux, n_ux)) /
                          N[i * n_ux + i];
    }
    if (eq) {
        for (int idx = tid; idx < horizon * n_s; idx += n_threads) {
            const int k = idx / n_s, i = idx % n_s, rho = s.rho[k];
            if (i < rho || i >= s.m[k + 1] + r.n_h) continue;
            const T* L = s.Ld + static_cast<size_t>(k) * n_s * n_u;
            T* w = s.Ld + (static_cast<size_t>(k) * n_s + i) * n_u;
            for (int j = rho - 1; j >= 0; --j)
                w[j] = (w[j] - la::Dot(rho - j - 1, w + j + 1, 1,
                                       L + (j + 1) * n_u + j, n_u)) /
                       L[j * n_u + j];
        }
        __syncthreads();
        const int sz = n_u * n_x;
        for (int idx = tid; idx < horizon * sz; idx += n_threads) {
            const int k = idx / sz, a = idx % sz / n_x, c = idx % n_x;
            const int rho = s.rho[k], nz = n_u - rho;
            s.Ky[idx] += la::Dot(
                nz, s.Qd + (static_cast<size_t>(k) * n_u + a) * n_u + rho, 1,
                s.fac + static_cast<size_t>(k) * n_ux * n_ux + nz + c, n_ux);
        }
    }
    __syncthreads();
    const int sz = n_x * n_x;
    for (int idx = tid; idx < horizon * sz; idx += n_threads) {
        const int k = idx / sz, a = idx % sz / n_x, c = idx % n_x;
        const T* K =
            eq ? s.Ky + static_cast<size_t>(k) * n_u * n_x + c
               : s.fac + static_cast<size_t>(k) * n_ux * n_ux + n_u + c;
        s.Acl[idx] =
            r.A[idx] +
            la::SparseDot<T>(n_u, nullptr,
                             r.B + (static_cast<size_t>(k) * n_x + a) * n_u, 1,
                             K, eq ? n_x : n_ux);
    }
    __syncthreads();
}

// sum_i a[i inc] (x[i] + y[i]), by the calling thread alone.
template <class T>
__device__ T DotSum(int n, const T* a, int inc, const T* x, const T* y) {
    T s = T(0);
    for (int i = 0; i < n; ++i) s += a[i * inc] * (x[i] + y[i]);
    return s;
}

}  // namespace internal

template <class T>
__device__ RiccatiStatus RiccatiFactorizeItem(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    T* G = s.work;
    T* vec = G + n_x * n_ux;

    if (!internal::FactorizeTerminal(r, vec))
        return RiccatiStatus::kNotPositiveDefinite;
    for (int k = horizon - 1; k >= 0; --k) {
        const T* Fnext =
            s.fac + (k + 1) * sz_nn + (k + 1 < horizon ? n_u * (n_ux + 1) : 0);
        T* N = s.fac + k * sz_nn;
        const T* A = r.A + k * sz_xx;
        const T* B = r.B + k * sz_xu;
        const T* Q = r.Q + k * sz_xx;
        const T* R = r.R + k * sz_uu;
        const T* S = r.S + k * sz_xu;

        // G = F+^T [B A]
        for (int idx = tid; idx < n_x * n_ux; idx += n_threads) {
            const int i = idx / n_ux, c = idx % n_ux;
            const T* Fi = Fnext + i * n_ux + i;
            G[idx] = c < n_u ? la::Dot(n_x - i, Fi, n_ux, B + i * n_u + c, n_u)
                             : la::Dot(n_x - i, Fi, n_ux, A + i * n_x + c - n_u,
                                       n_x);
        }
        __syncthreads();
        // N = [R + gamma I, .; S^T, Q] + G^T G, lower triangle
        for (int idx = tid; idx < n_ux * (n_ux + 1) / 2; idx += n_threads) {
            int a, c;
            la::LowerIndex(idx, n_ux, &a, &c);
            T v;
            if (a < n_u)
                v = R[a * n_u + c] + (a == c ? r.gamma : T(0));
            else if (c < n_u)
                v = S[c * n_x + a - n_u];
            else
                v = Q[(a - n_u) * n_x + c - n_u];
            N[a * n_ux + c] = v + la::Dot(n_x, G + a, n_ux, G + c, n_ux);
        }
        __syncthreads();
        if (!la::SemiCholFactor(N, n_ux, n_ux, n_u, s.P + k * sz_xx, vec))
            return RiccatiStatus::kNotPositiveDefinite;
    }
    internal::StoreClosedLoop(r);
    return RiccatiStatus::kSuccess;
}

template <class T>
__device__ RiccatiStatus RiccatiFactorizeItemEq(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const int n_h = r.n_h, n_h_K = r.n_h_K, n_s = n_x + n_h;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_hx = static_cast<size_t>(n_h) * n_x,
                 sz_hu = static_cast<size_t>(n_h) * n_u,
                 sz_su = static_cast<size_t>(n_s) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    const T rank_tol = RankTol(r.rank_tol);
    // Scratch
    T* G = s.work;
    T* E = G + n_x * n_ux;
    T* W = E + n_x * n_ux;  // [B; R + gamma I; S^T] [Q1 Q2]
    T* WR = W + n_x * n_u;
    T* WS = WR + n_u * n_u;
    T* RQ = WS + n_x * n_u;  // [rho, n_u] Q1^T (R + gamma I) [Q1 Q2]
    T* V = RQ + n_u * n_u;   // [rho, n_x]
    T* Cb = V + n_u * n_x;
    T* vec = Cb + n_s * n_x;  // scratch of the QR and Cholesky

    if (!internal::FactorizeTerminal(r, vec))
        return RiccatiStatus::kNotPositiveDefinite;
    if (tid == 0) s.m[horizon] = n_h_K;
    for (int idx = tid; idx < n_h_K * n_x; idx += n_threads)
        s.Hc[horizon * sz_xx + idx] = r.C_K[idx];
    __syncthreads();

    int nz_next = 0, m_next = n_h_K;
    for (int k = horizon - 1; k >= 0; --k) {
        const T* Fnext = s.fac + (k + 1) * sz_nn + nz_next * (n_ux + 1);
        const T* Hnext = s.Hc + (k + 1) * sz_xx;
        T* N = s.fac + k * sz_nn;
        T* L = s.Ld + k * sz_su;
        T* Q12 = s.Qd + k * sz_uu;
        T* H = s.Hc + k * sz_xx;
        T* Ky = s.Ky + k * sz_xu;
        int* perm = s.perm + static_cast<size_t>(k) * n_s;
        const T* A = r.A + k * sz_xx;
        const T* B = r.B + k * sz_xu;
        const T* Q = r.Q + k * sz_xx;
        const T* R = r.R + k * sz_uu;
        const T* S = r.S + k * sz_xu;
        const T* C = r.C + k * sz_hx;  // not read when n_h = 0
        const T* D = r.D + k * sz_hu;

        // 1. Split the stacked constraints.
        const int n_rows = m_next + n_h;
        for (int idx = tid; idx < n_rows * n_u; idx += n_threads) {
            const int a = idx / n_u, c = idx % n_u;
            L[idx] = a < m_next ? la::Dot(n_x, Hnext + a * n_x, 1, B + c, n_u)
                                : D[(a - m_next) * n_u + c];
        }
        for (int idx = tid; idx < n_x * n_u; idx += n_threads) W[idx] = B[idx];
        for (int idx = tid; idx < n_u * n_u; idx += n_threads)
            WR[idx] = R[idx] + (idx / n_u == idx % n_u ? r.gamma : T(0));
        for (int idx = tid; idx < n_x * n_u; idx += n_threads)
            WS[idx] = S[idx % n_u * n_x + idx / n_u];
        const int rho = la::PivotedQr(L, n_rows, n_u, rank_tol, Q12, perm, W,
                                      2 * n_x + n_u, vec);
        const int m = n_rows - rho, nz = n_u - rho, n = nz + n_x;
        if (tid == 0) {
            s.rho[k] = rho;
            s.m[k] = m;
        }
        if (k > 0 && m > n_x) return RiccatiStatus::kDependentConstraints;

        // Pi^T Cbar, then T Cbar
        for (int idx = tid; idx < n_rows * n_x; idx += n_threads) {
            const int j = perm[idx / n_x], c = idx % n_x;
            Cb[idx] = j < m_next ? la::Dot(n_x, Hnext + j * n_x, 1, A + c, n_x)
                                 : C[(j - m_next) * n_x + c];
        }
        __syncthreads();
        la::TrsmLower(L, rho, n_u, Cb, n_x, n_x);
        // H_0 is not needed.
        for (int idx = tid; k > 0 && idx < m * n_x; idx += n_threads) {
            const int a = rho + idx / n_x, c = idx % n_x;
            H[idx] =
                Cb[a * n_x + c] - la::Dot(rho, L + a * n_u, 1, Cb + c, n_x);
        }

        // 2. Reduced variables: u = Z u_B + Ky x + uy, with Ky = -Q1 Ct and Ct
        // the first rho rows of Cb.
        for (int idx = tid; idx < n_u * n_x; idx += n_threads)
            Ky[idx] =
                -la::Dot(rho, Q12 + idx / n_x * n_u, 1, Cb + idx % n_x, n_x);
        // E = [B Z, A + B Ky]
        for (int idx = tid; idx < n_x * n; idx += n_threads) {
            const int a = idx / n, c = idx % n;
            E[idx] = c < nz ? W[a * n_u + rho + c]
                            : A[a * n_x + c - nz] - la::Dot(rho, W + a * n_u, 1,
                                                            Cb + c - nz, n_x);
        }
        for (int idx = tid; idx < rho * n_u; idx += n_threads)
            RQ[idx] = la::Dot(n_u, Q12 + idx / n_u, n_u, WR + idx % n_u, n_u);
        __syncthreads();
        // V = (S^T Q1)^T - Q1^T (R + gamma I) Q1 Ct
        for (int idx = tid; idx < rho * n_x; idx += n_threads) {
            const int a = idx / n_x, c = idx % n_x;
            V[idx] =
                WS[c * n_u + a] - la::Dot(rho, RQ + a * n_u, 1, Cb + c, n_x);
        }
        // G = F+^T E
        for (int idx = tid; idx < n_x * n; idx += n_threads) {
            const int i = idx / n;
            G[idx] = la::Dot(n_x - i, Fnext + i * n_ux + i, n_ux, E + idx, n);
        }
        __syncthreads();

        // 3. One Cholesky gives Lam, L, P and its factor.
        const T* Z = Q12 + rho;  // leading dimension n_u
        for (int idx = tid; idx < n * (n + 1) / 2; idx += n_threads) {
            int a, c;
            la::LowerIndex(idx, n, &a, &c);
            T v = la::Dot(n_x, G + a, n, G + c, n);
            if (a < nz) {  // Z^T (R + gamma I) Z
                v += la::Dot(n_u, Z + a, n_u, WR + rho + c, n_u);
            } else if (c < nz) {  // (S + (R + gamma I) Ky)^T Z
                const int i = a - nz;
                v += WS[i * n_u + rho + c] -
                     la::Dot(rho, Cb + i, n_x, RQ + rho + c, n_u);
            } else {  // Q + S^T Ky + Ky^T (S + (R + gamma I) Ky)
                const int i = a - nz, j = c - nz;
                v += Q[i * n_x + j] -
                     la::Dot(rho, WS + i * n_u, 1, Cb + j, n_x) -
                     la::Dot(rho, Cb + i, n_x, V + j, n_x);
            }
            N[a * n_ux + c] = v;
        }
        __syncthreads();
        if (!la::SemiCholFactor(N, n, n_ux, nz, s.P + k * sz_xx, vec))
            return RiccatiStatus::kNotPositiveDefinite;
        nz_next = nz;
        m_next = m;
    }
    internal::StoreClosedLoop(r);
    return RiccatiStatus::kSuccess;
}

template <class T>
__device__ RiccatiStatus RiccatiSolveItem(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int H = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    // Backward pass: the terms known upfront, Pb = P+ b and p = q + K^T r, then
    // the recursion.
    for (int idx = tid; idx < (H + 1) * n_x; idx += n_threads) {
        const int k = idx / n_x, a = idx % n_x;
        s.p[idx] = r.q[idx] + (k < H ? la::Dot(n_u, s.fac + k * sz_nn + n_u + a,
                                               n_ux, r.r + k * n_u, 1)
                                     : T(0));
    }
    internal::ApplyCostToGo<T>(r, r.b, nullptr, s.Pb);
    for (int k = H - 1; k >= 0; --k) {
        for (int a = tid; a < n_x; a += n_threads)
            s.p[k * n_x + a] +=
                internal::DotSum(n_x, s.Acl + k * sz_xx + a, n_x,
                                 s.p + (k + 1) * n_x, s.Pb + k * n_x);
        __syncthreads();
    }
    // Feedforward l = -(Lam Lam^T)^-1 (r + B^T (p+ + P+ b))
    for (int idx = tid; idx < H * n_u; idx += n_threads) {
        const int k = idx / n_u, a = idx % n_u;
        s.l[idx] =
            -r.r[idx] - internal::DotSum(n_x, r.B + k * sz_xu + a, n_u,
                                         s.p + (k + 1) * n_x, s.Pb + k * n_x);
    }
    __syncthreads();
    for (int k = tid; k < H; k += n_threads)
        internal::Trsv<true, true>(s.fac + k * sz_nn, n_u, n_ux, s.l + k * n_u);
    __syncthreads();
    // Forward pass
    for (int idx = tid; idx < H * n_x; idx += n_threads) {
        const int k = idx / n_x;
        r.x[n_x + idx] =
            r.b[idx] + la::Dot(n_u, r.B + static_cast<size_t>(idx) * n_u, 1,
                               s.l + k * n_u, 1);
    }
    for (int a = tid; a < n_x; a += n_threads) {
        r.x[a] = T(0);
        r.mu[a] = s.p[a];
    }
    __syncthreads();
    for (int k = 0; k < H; ++k) {
        for (int a = tid; a < n_x; a += n_threads)
            r.x[(k + 1) * n_x + a] +=
                la::Dot(n_x, s.Acl + k * sz_xx + a * n_x, 1, r.x + k * n_x, 1);
        __syncthreads();
    }
    for (int idx = tid; idx < H * n_u; idx += n_threads) {
        const int k = idx / n_u, a = idx % n_u;
        r.u[idx] = s.l[idx] + la::Dot(n_x, s.fac + k * sz_nn + a * n_ux + n_u,
                                      1, r.x + k * n_x, 1);
    }
    internal::ApplyCostToGo(r, r.x + n_x, s.p + n_x, r.mu + n_x);
    return RiccatiStatus::kSuccess;
}

template <class T>
__device__ RiccatiStatus RiccatiSolveItemEq(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int H = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const int n_h = r.n_h, n_s = n_x + n_h;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_su = static_cast<size_t>(n_s) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    T scale = T(0), h0 = T(0);

    // Constraint-to-go vectors h; vs = Pi^T dbar, then dt in its first rows.
    for (int idx = tid; idx < H * n_s; idx += n_threads) {
        const int k = idx / n_s, i = idx % n_s, m_next = s.m[k + 1];
        if (i >= m_next + n_h) continue;
        const int j = s.perm[idx];
        s.vs[idx] = j < m_next ? la::Dot(n_x, s.Hc + (k + 1) * sz_xx + j * n_x,
                                         1, r.b + k * n_x, 1)
                               : r.d[k * n_h + j - m_next];
    }
    for (int a = tid; a < static_cast<int>(r.n_h_K); a += n_threads)
        s.h[H * n_x + a] = r.d_K[a];
    __syncthreads();
    for (int k = H - 1; k >= 0; --k) {
        const int rho = s.rho[k], m = s.m[k], m_next = s.m[k + 1];
        const int* perm = s.perm + static_cast<size_t>(k) * n_s;
        const T* h_next = s.h + (k + 1) * n_x;
        const T* v = s.vs + k * n_s;
        for (int i = tid; i < m; i += n_threads) {
            const T* W = s.Ld + k * sz_su + (rho + i) * n_u;
            T h = v[rho + i];
            if (perm[rho + i] < m_next) h += h_next[perm[rho + i]];
            for (int a = 0; a < rho; ++a)
                h -=
                    W[a] * (v[a] + (perm[a] < m_next ? h_next[perm[a]] : T(0)));
            if (k > 0)
                s.h[k * n_x + i] = h;
            else
                h0 = Max(h0, NanToInf(T(fabs(h))));
        }
        __syncthreads();
    }
    for (int idx = tid; idx < H * n_s; idx += n_threads) {
        const int k = idx / n_s, i = idx % n_s, m_next = s.m[k + 1];
        if (i >= m_next + n_h) continue;
        const int j = s.perm[idx];
        if (j < m_next) s.vs[idx] += s.h[(k + 1) * n_x + j];
        scale = Max(scale, T(fabs(s.vs[idx])));
    }
    __syncthreads();
    const bool feasible = IsFeasible(la::BlockMax(h0), la::BlockMax(scale));
    for (int k = tid; k < H; k += n_threads)
        internal::Trsv<true, false>(s.Ld + k * sz_su, s.rho[k], n_u,
                                    s.vs + k * n_s);
    __syncthreads();
    for (int idx = tid; idx < H * n_u; idx += n_threads) {
        const int k = idx / n_u;
        s.uy[idx] = -la::Dot(s.rho[k], s.Qd + static_cast<size_t>(idx) * n_u, 1,
                             s.vs + k * n_s, 1);
    }
    __syncthreads();

    // Cost-to-go vectors; x_{k+1} holds b + B uy until the forward pass.
    for (int idx = tid; idx < H * n_x; idx += n_threads)
        r.x[n_x + idx] =
            r.b[idx] + la::Dot(n_u, r.B + static_cast<size_t>(idx) * n_u, 1,
                               s.uy + idx / n_x * n_u, 1);
    for (int idx = tid; idx < H * n_u; idx += n_threads)
        s.l[idx] = r.r[idx] + r.gamma * s.uy[idx] +
                   la::Dot(n_u, r.R + static_cast<size_t>(idx) * n_u, 1,
                           s.uy + idx / n_u * n_u, 1);
    __syncthreads();
    for (int idx = tid; idx < (H + 1) * n_x; idx += n_threads) {
        const int k = idx / n_x, a = idx % n_x;
        T v = r.q[idx];
        if (k < H)
            v += la::Dot(n_u, r.S + k * sz_xu + a, n_x, s.uy + k * n_u, 1) +
                 la::Dot(n_u, s.Ky + k * sz_xu + a, n_x, s.l + k * n_u, 1);
        s.p[idx] = v;
    }
    internal::ApplyCostToGo<T>(r, r.x + n_x, nullptr, s.Pb);
    for (int k = H - 1; k >= 0; --k) {
        for (int a = tid; a < n_x; a += n_threads)
            s.p[k * n_x + a] +=
                internal::DotSum(n_x, s.Acl + k * sz_xx + a, n_x,
                                 s.p + (k + 1) * n_x, s.Pb + k * n_x);
        __syncthreads();
    }

    // Feedforward uy + Z u_B in l.
    for (int idx = tid; idx < H * n_u; idx += n_threads) {
        const int k = idx / n_u;
        s.l[idx] += internal::DotSum(n_x, r.B + k * sz_xu + idx % n_u, n_u,
                                     s.p + (k + 1) * n_x, s.Pb + k * n_x);
    }
    __syncthreads();
    for (int idx = tid; idx < H * n_u; idx += n_threads) {
        const int k = idx / n_u, a = idx % n_u, rho = s.rho[k];
        if (a < n_u - rho)
            r.u[idx] = -la::Dot(n_u, s.Qd + k * sz_uu + rho + a, n_u,
                                s.l + k * n_u, 1);
    }
    __syncthreads();
    for (int k = tid; k < H; k += n_threads)
        internal::Trsv<true, true>(s.fac + k * sz_nn, n_u - s.rho[k], n_ux,
                                   r.u + k * n_u);
    __syncthreads();
    for (int idx = tid; idx < H * n_u; idx += n_threads) {
        const int k = idx / n_u, rho = s.rho[k];
        s.l[idx] =
            s.uy[idx] + la::Dot(n_u - rho,
                                s.Qd + static_cast<size_t>(idx) * n_u + rho, 1,
                                r.u + k * n_u, 1);
    }
    __syncthreads();

    // Forward pass.
    for (int idx = tid; idx < H * n_x; idx += n_threads)
        r.x[n_x + idx] =
            r.b[idx] + la::Dot(n_u, r.B + static_cast<size_t>(idx) * n_u, 1,
                               s.l + idx / n_x * n_u, 1);
    for (int a = tid; a < n_x; a += n_threads) {
        r.x[a] = T(0);
        r.mu[a] = s.p[a];
        s.eta[a] = T(0);
    }
    __syncthreads();
    for (int k = 0; k < H; ++k) {
        for (int a = tid; a < n_x; a += n_threads)
            r.x[(k + 1) * n_x + a] +=
                la::Dot(n_x, s.Acl + k * sz_xx + a * n_x, 1, r.x + k * n_x, 1);
        __syncthreads();
    }
    for (int idx = tid; idx < H * n_u; idx += n_threads)
        r.u[idx] =
            s.l[idx] + la::Dot(n_x, s.Ky + static_cast<size_t>(idx) * n_x, 1,
                               r.x + idx / n_u * n_x, 1);
    internal::ApplyCostToGo(r, r.x + n_x, s.p + n_x, r.mu + n_x);

    // Multipliers of the equalities.
    for (int idx = tid; idx < H * n_u; idx += n_threads) {
        const int k = idx / n_u, a = idx % n_u;
        s.l[idx] =
            r.r[idx] + r.gamma * r.u[idx] +
            la::Dot(n_u, r.R + static_cast<size_t>(idx) * n_u, 1, r.u + k * n_u,
                    1) +
            la::Dot(n_x, r.S + static_cast<size_t>(idx) * n_x, 1, r.x + k * n_x,
                    1) +
            la::Dot(n_x, r.B + k * sz_xu + a, n_u, r.mu + (k + 1) * n_x, 1);
    }
    __syncthreads();
    for (int idx = tid; idx < H * n_s; idx += n_threads) {
        const int k = idx / n_s, i = idx % n_s;
        if (i < s.rho[k])
            s.vs[idx] =
                -la::Dot(n_u, s.Qd + k * sz_uu + i, n_u, s.l + k * n_u, 1);
    }
    __syncthreads();
    for (int k = tid; k < H; k += n_threads)
        internal::Trsv<false, true>(s.Ld + k * sz_su, s.rho[k], n_u,
                                    s.vs + k * n_s);
    __syncthreads();
    for (int k = 0; k < H; ++k) {
        const int m_next = s.m[k + 1], n_rows = m_next + n_h, rho = s.rho[k];
        const int m = k > 0 ? s.m[k] : 0;  // eta_0 = 0
        const T* eta = s.eta + k * n_x;
        for (int i = tid; i < n_rows; i += n_threads) {
            const int j = s.perm[static_cast<size_t>(k) * n_s + i];
            const T v = i < rho
                            ? s.vs[k * n_s + i] -
                                  la::Dot(m, s.Ld + k * sz_su + rho * n_u + i,
                                          n_u, eta, 1)
                            : (k > 0 ? eta[i - rho] : T(0));
            if (j < m_next)
                s.eta[(k + 1) * n_x + j] = v;
            else
                r.nu[k * n_h + j - m_next] = v;
        }
        __syncthreads();
    }
    for (int idx = tid; idx < H * n_x; idx += n_threads) {
        const int k = idx / n_x + 1;
        r.mu[n_x + idx] += la::Dot(s.m[k], s.Hc + k * sz_xx + idx % n_x, n_x,
                                   s.eta + k * n_x, 1);
    }
    for (int a = tid; a < static_cast<int>(r.n_h_K); a += n_threads)
        r.nu_K[a] = s.eta[H * n_x + a];
    __syncthreads();
    return feasible ? RiccatiStatus::kSuccess : RiccatiStatus::kInfeasible;
}

template <class T>
__device__ RiccatiStatus RiccatiFactorize(const RiccatiItem<T>& r) {
    return r.HasEq() ? RiccatiFactorizeItemEq(r) : RiccatiFactorizeItem(r);
}

template <class T>
__device__ RiccatiStatus RiccatiSolve(const RiccatiItem<T>& r) {
    return r.HasEq() ? RiccatiSolveItemEq(r) : RiccatiSolveItem(r);
}

}  // namespace cuda
}  // namespace bocqp

#endif  // SRC_CUDA_RICCATI_SINGLE_CUH_
