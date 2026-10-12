#ifndef DIFFSQP_RICCATI_H_
#define DIFFSQP_RICCATI_H_
#include "diffsqp/common.h"

namespace diffsqp {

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
