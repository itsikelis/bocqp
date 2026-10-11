#ifndef DIFFSQP_COMMON_H_
#define DIFFSQP_COMMON_H_

namespace diffsqp {

// All arrays are contiguous, batch-major, row-major.
// Stage k = horizon is the terminal stage (only Q, q are used there).

// ---- Plain (unconstrained) LQR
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
};

// ---- LQR with stage state-control equality constraints C dx + D du + d = 0
template <class T>
struct EqLqrProblem : LqrProblem<T> {
    int n_h;     // number of constraints per stage, 1 <= n_h <= n_u
    const T* C;  // [n_batch, horizon-1, n_h, n_x]
    const T* D;  // [n_batch, horizon-1, n_h, n_u]
    const T* d;  // [n_batch, horizon-1, n_h]
    T eps;       // dual regularization of the extended KKT system
};

template <class T>
struct EqLqrSolution : LqrSolution<T> {
    T* Knu;  // [n_batch, horizon-1, n_h, n_x]
    T* knu;  // [n_batch, horizon-1, n_h]
    T* nu;   // [n_batch, horizon-1, n_h]
};

}  // namespace diffsqp

#endif  // DIFFSQP_COMMON_H_
