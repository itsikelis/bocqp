#ifndef SRC_CUDA_RICCATI_SINGLE_CUH_
#define SRC_CUDA_RICCATI_SINGLE_CUH_
// Per-batch-item square-root Riccati recursion as block-cooperative device
// functions: every thread of the block owning the item calls them with
// identical arguments. The functions take a single-item view, r.Item(i). See
// src/cpu/riccati_single.h for the method and the notation.
#include "bocqp/riccati.h"
#include "common/math_util.h"
#include "common/riccati_util.h"
#include "cuda/linalg.cuh"

namespace bocqp {
namespace cuda {

namespace internal {

// out = F F^T v + c, with F [n, n] lower triangular; tmp [n] is scratch.
template <class T>
__device__ void ApplyCostToGo(const T* F, int n, int ld, const T* v, const T* c,
                              T* tmp, T* out) {
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        tmp[i] = la::Dot(n - i, F + i * ld + i, ld, v + i, 1);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = c[i] + la::Dot(i + 1, F + i * ld, 1, tmp, 1);
    __syncthreads();
}

// F_K in the last slot of factors.fac.
template <class T>
__device__ bool FactorizeTerminal(const RiccatiItem<T>& r, T* diag) {
    const int n_x = r.n_x, n_ux = r.n_u + r.n_x;
    T* F = r.factors.fac + r.horizon * n_ux * n_ux;
    const T* Q = r.Q + r.horizon * n_x * n_x;
    for (int idx = threadIdx.x; idx < n_x * n_x; idx += blockDim.x)
        F[idx / n_x * n_ux + idx % n_x] = Q[idx];
    __syncthreads();
    return la::SemiCholFactor(F, n_x, n_ux, 0, diag);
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
    T* diag = G + n_x * n_ux;

    if (!internal::FactorizeTerminal(r, diag))
        return RiccatiStatus::kNotPositiveDefinite;
    for (int k = horizon - 1; k >= 0; --k) {
        const T* F_next =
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
            const T* F_i = F_next + i * n_ux + i;
            G[idx] = c < n_u ? la::Dot(n_x - i, F_i, n_ux, B + i * n_u + c, n_u)
                             : la::Dot(n_x - i, F_i, n_ux,
                                       A + i * n_x + c - n_u, n_x);
        }
        __syncthreads();
        // N = [R + gamma I, .; S^T, Q] + G^T G, lower triangle
        for (int idx = tid; idx < n_ux * n_ux; idx += n_threads) {
            const int a = idx / n_ux, c = idx % n_ux;
            if (c > a) continue;
            T v;
            if (a < n_u)
                v = R[a * n_u + c] + (a == c ? r.gamma : T(0));
            else if (c < n_u)
                v = S[c * n_x + a - n_u];
            else
                v = Q[(a - n_u) * n_x + c - n_u];
            N[idx] = v + la::Dot(n_x, G + a, n_ux, G + c, n_ux);
        }
        __syncthreads();
        if (!la::SemiCholFactor(N, n_ux, n_ux, n_u, diag))
            return RiccatiStatus::kNotPositiveDefinite;
    }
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
    T* RV = E + n_x * n_ux;
    T* Cb = RV + n_u * n_ux;
    T* vec = Cb + n_s * n_x;  // [2 n_ux + 2 n_s]

    if (!internal::FactorizeTerminal(r, vec))
        return RiccatiStatus::kNotPositiveDefinite;
    if (tid == 0) s.m[horizon] = n_h_K;
    for (int idx = tid; idx < n_h_K * n_x; idx += n_threads)
        s.Hc[horizon * sz_xx + idx] = r.C_K[idx];
    __syncthreads();

    int nz_next = 0, m_next = n_h_K;
    for (int k = horizon - 1; k >= 0; --k) {
        const T* F_next = s.fac + (k + 1) * sz_nn + nz_next * (n_ux + 1);
        const T* H_next = s.Hc + (k + 1) * sz_xx;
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
            L[idx] = a < m_next ? la::Dot(n_x, H_next + a * n_x, 1, B + c, n_u)
                                : D[(a - m_next) * n_u + c];
        }
        const int rho =
            la::PivotedQr(L, n_rows, n_u, rank_tol, Q12, perm, vec, vec + n_u);
        const int m = n_rows - rho, nz = n_u - rho, n = nz + n_x;
        if (tid == 0) {
            s.rho[k] = rho;
            s.m[k] = m;
        }
        if (k > 0 && m > n_x) return RiccatiStatus::kDependentConstraints;

        // Pi^T Cbar, then T Cbar
        for (int idx = tid; idx < n_rows * n_x; idx += n_threads) {
            const int j = perm[idx / n_x], c = idx % n_x;
            Cb[idx] = j < m_next ? la::Dot(n_x, H_next + j * n_x, 1, A + c, n_x)
                                 : C[(j - m_next) * n_x + c];
        }
        __syncthreads();
        la::TrsmLower<false>(L, rho, n_u, Cb, n_x, n_x);
        // H_0 is not needed.
        for (int idx = tid; k > 0 && idx < m * n_x; idx += n_threads) {
            const int a = rho + idx / n_x, c = idx % n_x;
            H[idx] =
                Cb[a * n_x + c] - la::Dot(rho, L + a * n_u, 1, Cb + c, n_x);
        }

        // 2. Reduced variables: u = Z u_B + Ky x + uy.
        for (int idx = tid; idx < n_u * n_x; idx += n_threads)
            Ky[idx] =
                -la::Dot(rho, Q12 + idx / n_x * n_u, 1, Cb + idx % n_x, n_x);
        __syncthreads();
        // E = [B Z, A + B Ky], RV = [(R + gamma I) Z, S + (R + gamma I) Ky]
        const T* Z = Q12 + rho;  // leading dimension n_u
        for (int idx = tid; idx < n_x * n; idx += n_threads) {
            const int a = idx / n, c = idx % n;
            E[idx] = c < nz ? la::Dot(n_u, B + a * n_u, 1, Z + c, n_u)
                            : A[a * n_x + c - nz] + la::Dot(n_u, B + a * n_u, 1,
                                                            Ky + c - nz, n_x);
        }
        for (int idx = tid; idx < n_u * n; idx += n_threads) {
            const int a = idx / n, c = idx % n;
            RV[idx] = c < nz
                          ? la::Dot(n_u, R + a * n_u, 1, Z + c, n_u) +
                                r.gamma * Z[a * n_u + c]
                          : S[a * n_x + c - nz] +
                                la::Dot(n_u, R + a * n_u, 1, Ky + c - nz, n_x) +
                                r.gamma * Ky[a * n_x + c - nz];
        }
        __syncthreads();
        // G = F+^T E
        for (int idx = tid; idx < n_x * n; idx += n_threads) {
            const int i = idx / n;
            G[idx] = la::Dot(n_x - i, F_next + i * n_ux + i, n_ux, E + idx, n);
        }
        __syncthreads();

        // 3. One Cholesky gives Lam, L and the factor of P.
        for (int idx = tid; idx < n * n; idx += n_threads) {
            const int a = idx / n, c = idx % n;
            if (c > a) continue;
            T v = la::Dot(n_x, G + a, n, G + c, n);
            if (a < nz) {
                v += la::Dot(n_u, Z + a, n_u, RV + c, n);
            } else if (c < nz) {
                v += la::Dot(n_u, RV + a, n, Z + c, n_u);
            } else {
                const int i = a - nz, j = c - nz;
                v += Q[i * n_x + j] + la::Dot(n_u, S + i, n_x, Ky + j, n_x) +
                     la::Dot(n_u, Ky + i, n_x, RV + c, n);
            }
            N[a * n_ux + c] = v;
        }
        __syncthreads();
        if (!la::SemiCholFactor(N, n, n_ux, nz, vec))
            return RiccatiStatus::kNotPositiveDefinite;
        nz_next = nz;
        m_next = m;
    }
    return RiccatiStatus::kSuccess;
}

template <class T>
__device__ RiccatiStatus RiccatiSolveItem(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    const int f_offset = n_u * (n_ux + 1);  // of F within its slot, k < horizon
    T* tmp = s.work;
    T* w = s.work + n_x;

    // Backward pass on the vectors.
    for (int a = tid; a < n_x; a += n_threads)
        s.p[horizon * n_x + a] = r.q[horizon * n_x + a];
    __syncthreads();
    for (int k = horizon - 1; k >= 0; --k) {
        const T* A = r.A + k * sz_xx;
        const T* B = r.B + k * sz_xu;
        const T* N = s.fac + k * sz_nn;
        T* l = s.l + k * n_u;
        internal::ApplyCostToGo(
            s.fac + (k + 1) * sz_nn + (k + 1 < horizon ? f_offset : 0), n_x,
            n_ux, r.b + k * n_x, s.p + (k + 1) * n_x, tmp, w);
        for (int a = tid; a < n_u; a += n_threads)
            l[a] = r.r[k * n_u + a] + la::Dot(n_x, B + a, n_u, w, 1);
        __syncthreads();
        la::TrsmLower<false>(N, n_u, n_ux, l, 1, 1);
        for (int a = tid; a < n_x; a += n_threads)
            s.p[k * n_x + a] = r.q[k * n_x + a] +
                               la::Dot(n_x, A + a, n_x, w, 1) -
                               la::Dot(n_u, N + (n_u + a) * n_ux, 1, l, 1);
        __syncthreads();
    }

    // Forward pass.
    for (int a = tid; a < n_x; a += n_threads) r.x[a] = T(0);
    __syncthreads();
    for (int k = 0; k < horizon; ++k) {
        const T* N = s.fac + k * sz_nn;
        const T* x = r.x + k * n_x;
        T* u = r.u + k * n_u;
        for (int a = tid; a < n_u; a += n_threads)
            u[a] = -s.l[k * n_u + a] -
                   la::Dot(n_x, N + n_u * n_ux + a, n_ux, x, 1);
        __syncthreads();
        la::TrsmLower<true>(N, n_u, n_ux, u, 1, 1);
        for (int a = tid; a < n_x; a += n_threads)
            r.x[(k + 1) * n_x + a] =
                r.b[k * n_x + a] +
                la::Dot(n_x, r.A + k * sz_xx + a * n_x, 1, x, 1) +
                la::Dot(n_u, r.B + k * sz_xu + a * n_u, 1, u, 1);
        __syncthreads();
    }

    // mu_k = F F^T x_k + p_k, one thread per stage.
    for (int k = tid; k <= horizon; k += n_threads) {
        const T* F = s.fac + k * sz_nn + (k < horizon ? f_offset : 0);
        const T* x = r.x + k * n_x;
        T* mu = r.mu + k * n_x;
        for (int i = 0; i < n_x; ++i)
            mu[i] = la::Dot(n_x - i, F + i * n_ux + i, n_ux, x + i, 1);
        for (int i = n_x - 1; i >= 0; --i)
            mu[i] = s.p[k * n_x + i] + la::Dot(i + 1, F + i * n_ux, 1, mu, 1);
    }
    __syncthreads();
    return RiccatiStatus::kSuccess;
}

template <class T>
__device__ RiccatiStatus RiccatiSolveItemEq(const RiccatiItem<T>& r) {
    const RiccatiFactors<T>& s = r.factors;
    const int tid = threadIdx.x, n_threads = blockDim.x;
    const int horizon = r.horizon, n_x = r.n_x, n_u = r.n_u, n_ux = n_u + n_x;
    const int n_h = r.n_h, n_h_K = r.n_h_K, n_s = n_x + n_h;
    const size_t sz_xx = static_cast<size_t>(n_x) * n_x,
                 sz_xu = static_cast<size_t>(n_x) * n_u,
                 sz_uu = static_cast<size_t>(n_u) * n_u,
                 sz_su = static_cast<size_t>(n_s) * n_u,
                 sz_nn = static_cast<size_t>(n_ux) * n_ux;
    // Scratch
    T* tmp = s.work;
    T* w = tmp + n_x;
    T* e = w + n_x;
    T* rr = e + n_x;   // [n_u]
    T* v = rr + n_u;   // [n_s]
    T* eta = v + n_s;  // [n_s]

    // Backward pass on the vectors.
    for (int a = tid; a < n_x; a += n_threads)
        s.p[horizon * n_x + a] = r.q[horizon * n_x + a];
    for (int a = tid; a < n_h_K; a += n_threads)
        s.h[horizon * n_x + a] = r.d_K[a];
    __syncthreads();
    T scale = T(0), h0 = T(0);  // of this thread's share
    int nz_next = 0;
    for (int k = horizon - 1; k >= 0; --k) {
        const int m_next = s.m[k + 1], n_rows = m_next + n_h, rho = s.rho[k],
                  m = s.m[k], nz = n_u - rho;
        const int* perm = s.perm + static_cast<size_t>(k) * n_s;
        const T* L = s.Ld + k * sz_su;
        const T* Q12 = s.Qd + k * sz_uu;
        const T* Ky = s.Ky + k * sz_xu;
        const T* H_next = s.Hc + (k + 1) * sz_xx;
        const T* N = s.fac + k * sz_nn;
        const T* A = r.A + k * sz_xx;
        const T* B = r.B + k * sz_xu;
        const T* R = r.R + k * sz_uu;
        const T* S = r.S + k * sz_xu;
        const T* b = r.b + k * n_x;
        T* uy = s.uy + k * n_u;
        T* l = s.l + k * n_u;

        // [dt; h] = T dbar
        for (int i = tid; i < n_rows; i += n_threads) {
            const int j = perm[i];
            v[i] = j < m_next ? la::Dot(n_x, H_next + j * n_x, 1, b, 1) +
                                    s.h[(k + 1) * n_x + j]
                              : r.d[k * n_h + j - m_next];
            scale = Max(scale, T(fabs(v[i])));
        }
        __syncthreads();
        la::TrsmLower<false>(L, rho, n_u, v, 1, 1);
        for (int i = tid; i < m; i += n_threads) {
            const T h = v[rho + i] - la::Dot(rho, L + (rho + i) * n_u, 1, v, 1);
            if (k > 0)
                s.h[k * n_x + i] = h;
            else
                h0 = Max(h0, NanToInf(T(fabs(h))));
        }
        for (int a = tid; a < n_u; a += n_threads)
            uy[a] = -la::Dot(rho, Q12 + a * n_u, 1, v, 1);
        __syncthreads();

        // Residual gradients at u = uy, x = 0.
        for (int a = tid; a < n_x; a += n_threads)
            e[a] = b[a] + la::Dot(n_u, B + a * n_u, 1, uy, 1);
        __syncthreads();
        internal::ApplyCostToGo(s.fac + (k + 1) * sz_nn + nz_next * (n_ux + 1),
                                n_x, n_ux, e, s.p + (k + 1) * n_x, tmp, w);
        for (int a = tid; a < n_u; a += n_threads)
            rr[a] = r.r[k * n_u + a] + r.gamma * uy[a] +
                    la::Dot(n_u, R + a * n_u, 1, uy, 1) +
                    la::Dot(n_x, B + a, n_u, w, 1);
        __syncthreads();
        for (int a = tid; a < nz; a += n_threads)
            l[a] = la::Dot(n_u, Q12 + rho + a, n_u, rr, 1);
        __syncthreads();
        la::TrsmLower<false>(N, nz, n_ux, l, 1, 1);
        for (int a = tid; a < n_x; a += n_threads)
            s.p[k * n_x + a] = r.q[k * n_x + a] +
                               la::Dot(n_u, S + a, n_x, uy, 1) +
                               la::Dot(n_x, A + a, n_x, w, 1) +
                               la::Dot(n_u, Ky + a, n_x, rr, 1) -
                               la::Dot(nz, N + (nz + a) * n_ux, 1, l, 1);
        __syncthreads();
        nz_next = nz;
    }
    const bool feasible = IsFeasible(la::BlockMax(h0), la::BlockMax(scale));

    // Forward pass.
    for (int a = tid; a < n_x; a += n_threads) {
        r.x[a] = T(0);
        r.mu[a] = s.p[a];
    }
    for (int i = tid; i < n_s; i += n_threads) eta[i] = T(0);
    __syncthreads();
    for (int k = 0; k < horizon; ++k) {
        const int m_next = s.m[k + 1], n_rows = m_next + n_h, rho = s.rho[k],
                  m = s.m[k], nz = n_u - rho;
        const int nz_after = k + 1 < horizon ? n_u - s.rho[k + 1] : 0;
        const int* perm = s.perm + static_cast<size_t>(k) * n_s;
        const T* L = s.Ld + k * sz_su;
        const T* Q12 = s.Qd + k * sz_uu;
        const T* Ky = s.Ky + k * sz_xu;
        const T* H_next = s.Hc + (k + 1) * sz_xx;
        const T* N = s.fac + k * sz_nn;
        const T* A = r.A + k * sz_xx;
        const T* B = r.B + k * sz_xu;
        const T* R = r.R + k * sz_uu;
        const T* S = r.S + k * sz_xu;
        const T* x = r.x + k * n_x;
        T* x_next = r.x + (k + 1) * n_x;
        T* mu_next = r.mu + (k + 1) * n_x;
        T* u = r.u + k * n_u;

        // u = Ky x + uy + Z u_B,  u_B = -Lam^-T (L x + l)
        for (int a = tid; a < nz; a += n_threads)
            rr[a] =
                -s.l[k * n_u + a] - la::Dot(n_x, N + nz * n_ux + a, n_ux, x, 1);
        __syncthreads();
        la::TrsmLower<true>(N, nz, n_ux, rr, 1, 1);
        for (int a = tid; a < n_u; a += n_threads)
            u[a] = s.uy[k * n_u + a] + la::Dot(n_x, Ky + a * n_x, 1, x, 1) +
                   la::Dot(nz, Q12 + a * n_u + rho, 1, rr, 1);
        __syncthreads();
        for (int a = tid; a < n_x; a += n_threads)
            x_next[a] = r.b[k * n_x + a] + la::Dot(n_x, A + a * n_x, 1, x, 1) +
                        la::Dot(n_u, B + a * n_u, 1, u, 1);
        __syncthreads();
        internal::ApplyCostToGo(s.fac + (k + 1) * sz_nn + nz_after * (n_ux + 1),
                                n_x, n_ux, x_next, s.p + (k + 1) * n_x, tmp,
                                mu_next);

        // xi = [nu_t; eta], then [eta+; nu] = T^T xi
        for (int a = tid; a < n_u; a += n_threads)
            rr[a] = r.r[k * n_u + a] + r.gamma * u[a] +
                    la::Dot(n_u, R + a * n_u, 1, u, 1) +
                    la::Dot(n_x, S + a * n_x, 1, x, 1) +
                    la::Dot(n_x, B + a, n_u, mu_next, 1);
        __syncthreads();
        for (int i = tid; i < n_rows; i += n_threads)
            v[i] = i < rho ? -la::Dot(n_u, Q12 + i, n_u, rr, 1) -
                                 la::Dot(m, L + rho * n_u + i, n_u, eta, 1)
                           : eta[i - rho];
        __syncthreads();
        la::TrsmLower<true>(L, rho, n_u, v, 1, 1);
        for (int i = tid; i < n_rows; i += n_threads) {
            const int j = perm[i];
            if (j < m_next)
                eta[j] = v[i];
            else
                r.nu[k * n_h + j - m_next] = v[i];
        }
        __syncthreads();
        for (int a = tid; a < n_x; a += n_threads)
            mu_next[a] += la::Dot(m_next, H_next + a, n_x, eta, 1);
        __syncthreads();
    }
    for (int a = tid; a < n_h_K; a += n_threads) r.nu_K[a] = eta[a];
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
