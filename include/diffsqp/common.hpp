#pragma once

namespace diffsqp {

// All arrays are contiguous, batch-major, row-major. B = batch, H = horizon.
// Stage k = H is the terminal stage (only Q, q are used there).

// ---- Plain (unconstrained) LQR -------------------------------------------
template <class T>
struct LqrProblem {
  int B, H, nx, nu;
  const T *A, *Bm, *b;  // [B,H,nx,nx] [B,H,nx,nu] [B,H,nx]
  const T *Q, *q;       // [B,H+1,nx,nx] [B,H+1,nx]
  const T *R, *r;       // [B,H,nu,nu] [B,H,nu]
  const T *S;           // [B,H,nu,nx]
  T gamma;              // Levenberg-Marquardt regularization on R'
};

template <class T>
struct LqrSolution {
  T *dx, *du;  // [B,H+1,nx] [B,H,nu]
  T *Ku, *ku;  // [B,H,nu,nx] [B,H,nu]
  T *P, *p;    // [B,H+1,nx,nx] [B,H+1,nx]
  T *mu;       // [B,H+1,nx]
};

// ---- LQR with stage state-control equality constraints C dx + D du + d = 0
template <class T>
struct EqLqrProblem : LqrProblem<T> {
  int nc;               // number of constraints per stage, 1 <= nc <= nu
  const T *C, *D, *d;   // [B,H,nc,nx] [B,H,nc,nu] [B,H,nc]
  T eps;                // dual regularization of the extended KKT system
};

template <class T>
struct EqLqrSolution : LqrSolution<T> {
  T *Knu, *knu;  // [B,H,nc,nx] [B,H,nc]
  T *nu;         // [B,H,nc]
};

}  // namespace diffsqp
