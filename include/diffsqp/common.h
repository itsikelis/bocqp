#ifndef DIFFSQP_COMMON_H_
#define DIFFSQP_COMMON_H_

namespace diffsqp {

// All arrays are contiguous, batch-major, row-major.
// Stage k = horizon is the terminal stage (only Q, q are used there).

// ---- LQR, optionally with stage state-control equality constraints
template <class T>
struct LqrProblem {
    int n_batch, horizon, n_x, n_u;
    // Dynamics
    const T* A;  // [n_batch, horizon-1, n_x, n_x]
    const T* B;  // [n_batch, horizon-1, n_x, n_u]
    const T* b;  // [n_batch, horizon-1, n_x]
    // Cost
    const T* Q;  // [n_batch, horizon, n_x, n_x]
    const T* q;  // [n_batch ,horizon, n_x]
    const T* R;  // [n_batch, horizon-1, n_u, n_u]
    const T* r;  // [n_batch, horizon-1, n_u]
    const T* S;  // [n_batch, horizon-1, n_u, n_x]
    // Tikhonov regularization on R'
    T gamma;
    // Optional stage equalities C dx + D du + d = 0, only read by the
    // equality-constrained recursion (Riccati*Eq*, Admm*Eq*); n_h = 0 and
    // nullptrs when absent.
    int n_h = 0;           // 0, or 1 <= n_h <= n_u
    const T* C = nullptr;  // [n_batch, horizon-1, n_h, n_x]
    const T* D = nullptr;  // [n_batch, horizon-1, n_h, n_u]
    const T* d = nullptr;  // [n_batch, horizon-1, n_h]
    T eps = T(0);          // dual regularization of the extended KKT system
};

template <class T>
struct LqrSolution {
    T* dx;  // [n_batch, horizon, n_x]
    T* du;  // [n_batch, horizon-1, n_u]
    T* Ku;  // [n_batch, horizon-1, n_u, n_x]
    T* ku;  // [n_batch, horizon-1, n_u]
    T* P;   // [n_batch, horizon, n_x,n_x]
    T* p;   // [n_batch, horizon, n_x]
    T* mu;  // [n_batch, horizon, n_x]
    // Only written by the equality-constrained recursion; nullptr otherwise.
    T* Knu = nullptr;  // [n_batch, horizon-1, n_h, n_x]
    T* knu = nullptr;  // [n_batch, horizon-1, n_h]
    T* nu = nullptr;   // [n_batch, horizon-1, n_h]
};

}  // namespace diffsqp

#endif  // DIFFSQP_COMMON_H_
