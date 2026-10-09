#pragma once
#include "diffsqp/common.hpp"

namespace diffsqp {

// Batched Riccati recursions (solver_math.tex, Sec. 3).
//
//  riccati_*     : typical Riccati recursion, Cholesky on R'.
//  riccati_eq_*  : recursion with stage equality constraints; solves the extended
//                  KKT system [R' D^T; D -eps I] with LU at every stage.

// Host pointers.
template <class T> void riccati_cpu(const LqrProblem<T>&, const LqrSolution<T>&);
template <class T> void riccati_eq_cpu(const EqLqrProblem<T>&, const EqLqrSolution<T>&);

#ifdef DIFFSQP_HAVE_CUDA
// Device pointers; `stream` is a cudaStream_t (0 = default stream).
template <class T> void riccati_cuda(const LqrProblem<T>&, const LqrSolution<T>&, void* stream);
template <class T> void riccati_eq_cuda(const EqLqrProblem<T>&, const EqLqrSolution<T>&, void* stream);
#endif

}  // namespace diffsqp
