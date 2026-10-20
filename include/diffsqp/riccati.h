#ifndef DIFFSQP_RICCATI_H_
#define DIFFSQP_RICCATI_H_

#include <cstddef>

// Marks functions callable from both host and device code; empty when the
// header is compiled without nvcc.
#ifdef __CUDACC__
#define DIFFSQP_HD __host__ __device__
#else
#define DIFFSQP_HD
#endif

namespace diffsqp {

// All arrays are contiguous, batch-major, row-major.
// horizon is the number of control stages k = 0..horizon-1; the states live on
// k = 0..horizon, and stage k = horizon is the terminal stage (only Q, q are
// used there).

// is_batched = true : the arrays hold n_batch items (the public API).
// is_batched = false: a single item, obtained with AtBatchIdx(); n_batch = 1
// and the pointers address that item only.

// ---- LQR, optionally with stage state-control equality constraints
template <class T>
struct LqrParameters {
    // Tikhonov regularization on R'
    T gamma = T(0);
    // dual regularization of the extended KKT system (in the equality
    // constrained version)
    T eps = T(0);
};

template <class T, bool is_batched = true>
struct LqrProblem {
    size_t n_batch;
    size_t horizon;
    size_t n_x;
    size_t n_u;
    // Dynamics
    const T* A;  // [n_batch, horizon, n_x, n_x]
    const T* B;  // [n_batch, horizon, n_x, n_u]
    const T* b;  // [n_batch, horizon, n_x]
    // Cost
    const T* Q;  // [n_batch, horizon+1, n_x, n_x]
    const T* q;  // [n_batch, horizon+1, n_x]
    const T* R;  // [n_batch, horizon, n_u, n_u]
    const T* r;  // [n_batch, horizon, n_u]
    const T* S;  // [n_batch, horizon, n_u, n_x]
    // Optional stage equalities C dx + D du + d = 0, only read by the
    // equality-constrained recursion (Riccati*Eq*, Admm*Eq*); n_h = 0 and
    // nullptrs when absent.
    size_t n_h = 0;        // 0, or 1 <= n_h <= n_u
    const T* C = nullptr;  // [n_batch, horizon, n_h, n_x]
    const T* D = nullptr;  // [n_batch, horizon, n_h, n_u]
    const T* d = nullptr;  // [n_batch, horizon, n_h]

    // View of batch item i.
    DIFFSQP_HD LqrProblem<T, false> AtBatchIdx(size_t i) const {
        static_assert(is_batched, "AtBatchIdx on a single-item problem");
        const size_t H = horizon, nx = n_x, nu = n_u, nh = n_h;
        LqrProblem<T, false> s{};
        s.n_batch = 1;
        s.horizon = horizon;
        s.n_x = n_x;
        s.n_u = n_u;
        s.A = A + i * H * nx * nx;
        s.B = B + i * H * nx * nu;
        s.b = b + i * H * nx;
        s.Q = Q + i * (H + 1) * nx * nx;
        s.q = q + i * (H + 1) * nx;
        s.R = R + i * H * nu * nu;
        s.r = r + i * H * nu;
        s.S = S + i * H * nu * nx;
        s.n_h = n_h;
        s.C = C + i * H * nh * nx;
        s.D = D + i * H * nh * nu;
        s.d = d + i * H * nh;
        return s;
    }
};

template <class T, bool is_batched = true>
struct LqrSolution {
    T* dx;  // [n_batch, horizon+1, n_x]
    T* du;  // [n_batch, horizon, n_u]
    T* Ku;  // [n_batch, horizon, n_u, n_x]
    T* ku;  // [n_batch, horizon, n_u]
    T* P;   // [n_batch, horizon+1, n_x,n_x]
    T* p;   // [n_batch, horizon+1, n_x]
    T* mu;  // [n_batch, horizon+1, n_x]
    // Only written by the equality-constrained recursion; nullptr otherwise.
    T* Knu = nullptr;  // [n_batch, horizon, n_h, n_x]
    T* knu = nullptr;  // [n_batch, horizon, n_h]
    T* nu = nullptr;   // [n_batch, horizon, n_h]

    // View of batch item i; the dimensions are taken from `prob`.
    DIFFSQP_HD LqrSolution<T, false> AtBatchIdx(const LqrProblem<T>& prob,
                                                size_t i) const {
        static_assert(is_batched, "AtBatchIdx on a single-item solution");
        const size_t H = prob.horizon, n_x = prob.n_x, n_u = prob.n_u,
                     n_h = prob.n_h;
        LqrSolution<T, false> s{};
        s.dx = dx + i * (H + 1) * n_x;
        s.du = du + i * H * n_u;
        s.Ku = Ku + i * H * n_u * n_x;
        s.ku = ku + i * H * n_u;
        s.P = P + i * (H + 1) * n_x * n_x;
        s.p = p + i * (H + 1) * n_x;
        s.mu = mu + i * (H + 1) * n_x;
        s.Knu = Knu + i * H * n_h * n_x;
        s.knu = knu + i * H * n_h;
        s.nu = nu + i * H * n_h;
        return s;
    }
};

template <class T>
using LqrProblemSingle = LqrProblem<T, false>;
template <class T>
using LqrSolutionSingle = LqrSolution<T, false>;

// Batched Riccati recursions (solver_math.tex, Sec. 3).
//
//  Riccati*Cpu/Cuda   : typical Riccati recursion, Cholesky on R'; ignores the
//                       equality fields of LqrProblem / LqrSolution.
//  RiccatiEq*Cpu/Cuda : recursion with stage equality constraints; solves the
//                       extended KKT system [R' D^T; D -eps I] with LU at every
//                       stage. Needs 1 <= n_h <= n_u and non-null C, D, d,
//                       Knu, knu, nu (throws std::invalid_argument otherwise).

// Host pointers.
template <class T>
void RiccatiCpu(const LqrParameters<T>&, const LqrProblem<T>&,
                const LqrSolution<T>&);
template <class T>
void RiccatiEqCpu(const LqrParameters<T>&, const LqrProblem<T>&,
                  const LqrSolution<T>&);

#ifdef DIFFSQP_HAVE_CUDA
// Device pointers; `stream` is a cudaStream_t (0 = default stream).
template <class T>
void RiccatiCuda(const LqrParameters<T>&, const LqrProblem<T>&,
                 const LqrSolution<T>&, void* stream);
template <class T>
void RiccatiEqCuda(const LqrParameters<T>&, const LqrProblem<T>&,
                   const LqrSolution<T>&, void* stream);
#endif

}  // namespace diffsqp

#endif  // DIFFSQP_RICCATI_H_
