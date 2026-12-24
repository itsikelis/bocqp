#ifndef BOCQP_RICCATI_H_
#define BOCQP_RICCATI_H_

#include <cstddef>
#include <cstdint>

#ifdef BOCQP_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

// Marks functions callable from both host and device code; empty when the
// header is compiled without nvcc.
#ifdef __CUDACC__
#define BOCQP_HD __host__ __device__
#else
#define BOCQP_HD
#endif

namespace bocqp {

// All arrays are contiguous, batch-major, row-major.
// horizon is the number of control stages k = 0..horizon-1; the states live on
// k = 0..horizon, and stage k = horizon is the terminal stage (only Q, q are
// used there).

// Result of RiccatiFactorize* and RiccatiSolve*.
enum class RiccatiStatus : int32_t {
    kSuccess = 0,
    // Factorize: the reduced R' is not positive definite, the cost-to-go is
    // indefinite, or the matrices are not finite.
    kNotPositiveDefinite = 1,
    // Factorize: the equality constraints are linearly dependent.
    kDependentConstraints = 2,
    // Solve: no trajectory from x_0 = 0 meets the equality constraints.
    kInfeasible = 3
};

// p + n, keeping a null p null.
template <class U>
BOCQP_HD U* OffsetPtr(U* p, size_t n) {
    return p == nullptr ? nullptr : p + n;
}

// Factors of the square-root Riccati recursion and the vectors of the last
// solve (see src/cpu/riccati_single.h for the notation). Written by
// RiccatiFactorize* and RiccatiSolve*. n_ux = n_u + n_x, n_s = n_x + n_h; rho
// and m vary from stage to stage.
template <class T>
struct RiccatiFactors {
    // [Lam 0; L^T F] in the lower triangle, of size n_u - rho + n_x. The slot
    // of the terminal stage holds F only.
    T* fac;  // [n_batch, horizon+1, n_ux, n_ux]
    T* l;    // [n_batch, horizon, n_u]
    T* p;    // [n_batch, horizon+1, n_x]

    // Only with equality constraints; nullptr otherwise.
    T* Qd = nullptr;      // [n_batch, horizon, n_u, n_u] [Q1 Q2]
    T* Ld = nullptr;      // [n_batch, horizon, n_s, n_u] [L1; L2]
    int* perm = nullptr;  // [n_batch, horizon, n_s]
    int* rho = nullptr;   // [n_batch, horizon] rank of [H+ B; D]
    T* Ky = nullptr;      // [n_batch, horizon, n_u, n_x]
    T* uy = nullptr;      // [n_batch, horizon, n_u]
    // Constraint-to-go Hc x + h = 0 with m rows; unused at k = 0.
    T* Hc = nullptr;   // [n_batch, horizon+1, n_x, n_x]
    T* h = nullptr;    // [n_batch, horizon+1, n_x]
    int* m = nullptr;  // [n_batch, horizon+1]

    T* work;  // [n_batch, WorkSize] scratch

    static BOCQP_HD size_t WorkSize(size_t n_x, size_t n_u, size_t n_h,
                                    bool has_eq) {
        const size_t n_ux = n_u + n_x, n_s = n_x + n_h;
        const size_t plain = n_x * n_ux + 2 * n_ux;
        return has_eq ? plain + n_x * n_ux + n_u * n_ux + n_s * n_x + 2 * n_s
                      : plain;
    }

    // View of batch item i.
    BOCQP_HD RiccatiFactors Item(size_t i, size_t horizon, size_t n_x,
                                 size_t n_u, size_t n_h) const {
        const size_t H = horizon, n_ux = n_u + n_x, n_s = n_x + n_h;
        RiccatiFactors s{};
        s.fac = fac + i * (H + 1) * n_ux * n_ux;
        s.l = l + i * H * n_u;
        s.p = p + i * (H + 1) * n_x;
        s.Qd = OffsetPtr(Qd, i * H * n_u * n_u);
        s.Ld = OffsetPtr(Ld, i * H * n_s * n_u);
        s.perm = OffsetPtr(perm, i * H * n_s);
        s.rho = OffsetPtr(rho, i * H);
        s.Ky = OffsetPtr(Ky, i * H * n_u * n_x);
        s.uy = OffsetPtr(uy, i * H * n_u);
        s.Hc = OffsetPtr(Hc, i * (H + 1) * n_x * n_x);
        s.h = OffsetPtr(h, i * (H + 1) * n_x);
        s.m = OffsetPtr(m, i * (H + 1));
        s.work = work + i * WorkSize(n_x, n_u, n_h, Qd != nullptr);
        return s;
    }
};

// Calls f(field, n) for every array of a batched RiccatiFactors, n being its
// number of elements (0 for the equality fields without has_eq).
template <class T, class F>
void ForEachFactorsArray(RiccatiFactors<T>& s, size_t N, size_t H, size_t nx,
                         size_t nu, size_t nh, bool has_eq, F&& f) {
    const size_t nux = nu + nx, ns = nx + nh, E = has_eq ? N : 0;
    f(s.fac, N * (H + 1) * nux * nux);
    f(s.l, N * H * nu);
    f(s.p, N * (H + 1) * nx);
    f(s.Qd, E * H * nu * nu);
    f(s.Ld, E * H * ns * nu);
    f(s.perm, E * H * ns);
    f(s.rho, E * H);
    f(s.Ky, E * H * nu * nx);
    f(s.uy, E * H * nu);
    f(s.Hc, E * (H + 1) * nx * nx);
    f(s.h, E * (H + 1) * nx);
    f(s.m, E * (H + 1));
    f(s.work, N * RiccatiFactors<T>::WorkSize(nx, nu, nh, has_eq));
}

// ---- LQR from x_0 = 0, optionally with stage and terminal equality
// constraints. A nonzero initial state x is imposed through b_0 = A_0 x.
//
// The recursion needs a positive definite R' (R plus the cost-to-go, on the
// controls the constraints leave free), a positive semidefinite cost-to-go
// (enough: [R S; S^T Q] and the terminal Q positive semidefinite) and linearly
// independent constraints.

template <class T, bool batched = true>
struct Riccati {
    size_t n_batch;
    size_t horizon;
    size_t n_x;
    size_t n_u;
    size_t n_h = 0;    // stage equalities, state-only rows (D = 0) included
    size_t n_h_K = 0;  // terminal equalities

    // Parameters //
    // Tikhonov regularization on R'
    T gamma = T(0);
    // dual regularization of the extended KKT system (in the equality
    // constrained version)
    T eps = T(0);
    // Rows of the constraint matrices below rank_tol x max(1, largest row) are
    // taken as linearly dependent. <= 0 means 1e-10 in double, 1e-5 in float.
    T rank_tol = T(0);

    // Problem //
    // Dynamics
    T* A;  // [n_batch, horizon, n_x, n_x]
    T* B;  // [n_batch, horizon, n_x, n_u]
    T* b;  // [n_batch, horizon, n_x]
    // Cost
    T* Q;  // [n_batch, horizon+1, n_x, n_x]
    T* q;  // [n_batch, horizon+1, n_x]
    T* R;  // [n_batch, horizon, n_u, n_u]
    T* r;  // [n_batch, horizon, n_u]
    T* S;  // [n_batch, horizon, n_u, n_x]
    // Optional stage equalities C x + D u + d = 0; n_h = 0 and nullptrs when
    // absent.
    T* C = nullptr;  // [n_batch, horizon, n_h, n_x]
    T* D = nullptr;  // [n_batch, horizon, n_h, n_u]
    T* d = nullptr;  // [n_batch, horizon, n_h]
    // Optional terminal equalities C_K x + d_K = 0; n_h_K = 0 and nullptrs when
    // absent.
    T* C_K = nullptr;  // [n_batch, n_h_K, n_x]
    T* d_K = nullptr;  // [n_batch, n_h_K]

    // Solution //
    T* x;   // [n_batch, horizon+1, n_x]
    T* u;   // [n_batch, horizon, n_u]
    T* Ku;  // [n_batch, horizon, n_u, n_x]
    T* ku;  // [n_batch, horizon, n_u]
    T* P;   // [n_batch, horizon+1, n_x,n_x]
    T* p;   // [n_batch, horizon+1, n_x]
    T* mu;  // [n_batch, horizon+1, n_x]
    // Only written when n_h > 0 (equality-constrained recursion); nullptr
    // otherwise.
    T* Knu = nullptr;           // [n_batch, horizon, n_h, n_x]
    T* knu = nullptr;           // [n_batch, horizon, n_h]
    T* nu = nullptr;            // [n_batch, horizon, n_h]
    T* nu_K = nullptr;          // [n_batch, n_h_K]
    int32_t* status = nullptr;  // [n_batch] RiccatiStatus

    // State
    T *PA, *PB, *lin;
    T* W;      // [S_ext | r_ext] -> overwritten by [K_ext | k_ext]
    T* Ws;     // copy of [S_ext | r_ext]
    T* fac;    // [n_batch, horizon, n_ext, n_ext] factor of R_ext per stage
    int* piv;  // [n_batch, horizon, n_ext] LU pivots, used when n_h > 0
    RiccatiFactors<T> factors;

    // Whether the equality-constrained recursion is needed.
    BOCQP_HD bool HasEq() const { return C != nullptr || C_K != nullptr; }

    // View of batch item i.
    BOCQP_HD Riccati<T, false> Item(size_t i) const {
        const size_t H = horizon;
        const size_t n_ext = n_u + n_h;

        Riccati<T, false> s{};

        s.n_batch = 1;
        s.horizon = horizon;
        s.n_x = n_x;
        s.n_u = n_u;
        s.gamma = gamma;
        s.eps = eps;
        s.rank_tol = rank_tol;

        // Problem views
        s.A = A + i * H * n_x * n_x;
        s.B = B + i * H * n_x * n_u;
        s.b = b + i * H * n_x;
        s.Q = Q + i * (H + 1) * n_x * n_x;
        s.q = q + i * (H + 1) * n_x;
        s.R = R + i * H * n_u * n_u;
        s.r = r + i * H * n_u;
        s.S = S + i * H * n_u * n_x;
        s.n_h = n_h;
        s.C = OffsetPtr(C, i * H * n_h * n_x);
        s.D = OffsetPtr(D, i * H * n_h * n_u);
        s.d = OffsetPtr(d, i * H * n_h);
        s.n_h_K = n_h_K;
        s.C_K = OffsetPtr(C_K, i * n_h_K * n_x);
        s.d_K = OffsetPtr(d_K, i * n_h_K);

        // Solution views
        s.x = x + i * (H + 1) * n_x;
        s.u = u + i * H * n_u;
        s.Ku = Ku + i * H * n_u * n_x;
        s.ku = ku + i * H * n_u;
        s.P = P + i * (H + 1) * n_x * n_x;
        s.p = p + i * (H + 1) * n_x;
        s.mu = mu + i * (H + 1) * n_x;
        s.Knu = Knu + i * H * n_h * n_x;
        s.knu = knu + i * H * n_h;
        s.nu = OffsetPtr(nu, i * H * n_h);
        s.nu_K = OffsetPtr(nu_K, i * n_h_K);
        s.status = OffsetPtr(status, i);

        // State views
        s.PA = PA + i * n_x * n_x;
        s.PB = PB + i * n_x * n_u;
        s.lin = lin + i * n_x;
        s.W = W + i * n_ext * (n_x + 1);
        s.Ws = Ws + i * n_ext * (n_x + 1);
        s.fac = fac + i * H * n_ext * n_ext;
        s.piv = piv + i * H * n_ext;
        s.factors = factors.Item(i, H, n_x, n_u, n_h);

        return s;
    }
};

template <class T>
using RiccatiBatch = Riccati<T, true>;
template <class T>
using RiccatiItem = Riccati<T, false>;

// Calls f(field, n) for every array of a batched Riccati object, n being its
// number of elements (0 for the equality fields when n_h == 0). The factories
// use it to allocate and free all fields alike.
template <class T, class F>
void ForEachRiccatiArray(RiccatiBatch<T>& r, F&& f) {
    const size_t N = r.n_batch, H = r.horizon, nx = r.n_x, nu = r.n_u,
                 nh = r.n_h, ne = r.n_u + r.n_h;
    // Problem
    f(r.A, N * H * nx * nx);
    f(r.B, N * H * nx * nu);
    f(r.b, N * H * nx);
    f(r.Q, N * (H + 1) * nx * nx);
    f(r.q, N * (H + 1) * nx);
    f(r.R, N * H * nu * nu);
    f(r.r, N * H * nu);
    f(r.S, N * H * nu * nx);
    f(r.C, N * H * nh * nx);
    f(r.D, N * H * nh * nu);
    f(r.d, N * H * nh);
    f(r.C_K, N * r.n_h_K * nx);
    f(r.d_K, N * r.n_h_K);
    // Solution
    f(r.x, N * (H + 1) * nx);
    f(r.u, N * H * nu);
    f(r.Ku, N * H * nu * nx);
    f(r.ku, N * H * nu);
    f(r.P, N * (H + 1) * nx * nx);
    f(r.p, N * (H + 1) * nx);
    f(r.mu, N * (H + 1) * nx);
    f(r.Knu, N * H * nh * nx);
    f(r.knu, N * H * nh);
    f(r.nu, N * H * nh);
    f(r.nu_K, N * r.n_h_K);
    f(r.status, N);
    // State
    f(r.PA, N * nx * nx);
    f(r.PB, N * nx * nu);
    f(r.lin, N * nx);
    f(r.W, N * ne * (nx + 1));
    f(r.Ws, N * ne * (nx + 1));
    f(r.fac, N * H * ne * ne);
    f(r.piv, N * H * ne);
    ForEachFactorsArray(r.factors, N, H, nx, nu, nh, nh > 0 || r.n_h_K > 0, f);
}

template <class T>
void RiccatiBackwardBatch(const RiccatiBatch<T>& r);
template <class T>
void RiccatiForwardBatch(const RiccatiBatch<T>& r);
// Recomputes only the linear terms (p, ku, knu) after q, r, b or d changed,
// reusing P, Ku, Knu and the stage factors of a previous RiccatiBackwardBatch
// on the same Q, R, S, A, B, C, D, gamma, eps.
template <class T>
void RiccatiBackwardLinearBatch(const RiccatiBatch<T>& r);

// Factorizes the matrices of the problem (A, B, Q, R, S, C, D, C_K, gamma);
// reads no vectors. Uses the equality-constrained recursion if C or C_K is
// given. Writes status.
template <class T>
void RiccatiFactorizeBatch(const RiccatiBatch<T>& r);
// Solves for x, u, mu (and nu, nu_K) with the vectors b, q, r, d, d_K and the
// factors of the last RiccatiFactorizeBatch, which can serve any number of
// solves. Items whose factorization failed are skipped. Writes status.
template <class T>
void RiccatiSolveBatch(const RiccatiBatch<T>& r);

// Allocates (zero-initialized) every array of a Riccati object in host memory;
// the user then fills the problem fields. n_h > 0 adds the stage equality
// fields, n_h_K > 0 the terminal ones. Throws std::invalid_argument if n_h >
// n_x + n_u or n_h_K > n_x. Release with FreeRiccatiCpu, once.
template <class T>
RiccatiBatch<T> MakeRiccatiCpu(size_t n_batch, size_t horizon, size_t n_x,
                               size_t n_u, size_t n_h = 0, size_t n_h_K = 0);
// Frees the arrays of an object from MakeRiccatiCpu and sets them to nullptr.
template <class T>
void FreeRiccatiCpu(RiccatiBatch<T>& r);

namespace cpu {

// Returns false if a stage factorization failed.
template <class T>
bool RiccatiBackwardItem(const RiccatiItem<T>& r);
template <class T>
void RiccatiForwardItem(const RiccatiItem<T>& r);
template <class T>
void RiccatiBackwardLinearItem(const RiccatiItem<T>& r);

// With equality constraints or without, depending on r.HasEq().
template <class T>
RiccatiStatus RiccatiFactorize(const RiccatiItem<T>& r);
template <class T>
RiccatiStatus RiccatiSolve(const RiccatiItem<T>& r);

}  // namespace cpu

#ifdef BOCQP_HAVE_CUDA

template <class T>
void RiccatiBackwardBatch(const RiccatiBatch<T>& r, cudaStream_t stream);
template <class T>
void RiccatiForwardBatch(const RiccatiBatch<T>& r, cudaStream_t stream);
template <class T>
void RiccatiBackwardLinearBatch(const RiccatiBatch<T>& r, cudaStream_t stream);
template <class T>
void RiccatiFactorizeBatch(const RiccatiBatch<T>& r, cudaStream_t stream);
template <class T>
void RiccatiSolveBatch(const RiccatiBatch<T>& r, cudaStream_t stream);

// As MakeRiccatiCpu / FreeRiccatiCpu, in device memory: the problem fields are
// filled with cudaMemcpy.
template <class T>
RiccatiBatch<T> MakeRiccatiCuda(size_t n_batch, size_t horizon, size_t n_x,
                                size_t n_u, size_t n_h = 0, size_t n_h_K = 0);
template <class T>
void FreeRiccatiCuda(RiccatiBatch<T>& r);

// Block-cooperative device functions, only visible to nvcc: host compilers
// see BOCQP_HAVE_CUDA too (through the bocqp_cuda target) but not __device__.
#ifdef __CUDACC__
namespace cuda {

// Returns false if a stage factorization failed.
template <class T>
__device__ bool RiccatiBackwardItem(const RiccatiItem<T>& r);
template <class T>
__device__ void RiccatiForwardItem(const RiccatiItem<T>& r);
template <class T>
__device__ void RiccatiBackwardLinearItem(const RiccatiItem<T>& r);

// With equality constraints or without, depending on r.HasEq(). The status is
// the same in every thread of the block.
template <class T>
__device__ RiccatiStatus RiccatiFactorize(const RiccatiItem<T>& r);
template <class T>
__device__ RiccatiStatus RiccatiSolve(const RiccatiItem<T>& r);

}  // namespace cuda
#endif  // __CUDACC__

#endif  // BOCQP_HAVE_CUDA

}  // namespace bocqp

#endif  // BOCQP_RICCATI_H_
