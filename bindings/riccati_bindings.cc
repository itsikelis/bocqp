// riccati_cpu, riccati_cuda(params, problem, solution, state[, stream]):
// LqrParameters, LqrProblem, LqrSolution and _RiccatiState dataclasses; the
// solution and the state are written in place. The equality-constrained
// recursion runs when problem.C is set.
// Python.h has to precede the standard headers.
// clang-format off
#include <nanobind/nanobind.h>
// clang-format on

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "bindings/common.h"
#include "bsqp/riccati.h"

namespace bsqp {
namespace bindings {
namespace {

template <class T, class Device>
void FillLqrSolution(nb::handle obj, const Dims& d, bool has_eq,
                     RiccatiBatch<T>& s) {
    const size_t batch = d.n_batch, H = d.horizon, nx = d.n_x, nu = d.n_u;
    s.dx = Output<T, Device>(obj, "dx", {batch, H + 1, nx});
    s.du = Output<T, Device>(obj, "du", {batch, H, nu});
    s.Ku = Output<T, Device>(obj, "Ku", {batch, H, nu, nx});
    s.ku = Output<T, Device>(obj, "ku", {batch, H, nu});
    s.P = Output<T, Device>(obj, "P", {batch, H + 1, nx, nx});
    s.p = Output<T, Device>(obj, "p", {batch, H + 1, nx});
    s.mu = Output<T, Device>(obj, "mu", {batch, H + 1, nx});
    if (!has_eq) return;
    const size_t nh = d.n_h;
    s.Knu = Output<T, Device>(obj, "Knu", {batch, H, nh, nx});
    s.knu = Output<T, Device>(obj, "knu", {batch, H, nh});
    s.nu = Output<T, Device>(obj, "nu", {batch, H, nh});
}

template <class T, class Device>
void FillRiccatiState(nb::handle obj, const Dims& d, RiccatiBatch<T>& s) {
    const size_t batch = d.n_batch, H = d.horizon, nx = d.n_x, nu = d.n_u,
                 ne = d.n_u + d.n_h;
    s.PA = Output<T, Device>(obj, "PA", {batch, nx, nx});
    s.PB = Output<T, Device>(obj, "PB", {batch, nx, nu});
    s.lin = Output<T, Device>(obj, "lin", {batch, nx});
    s.W = Output<T, Device>(obj, "W", {batch, ne, nx + 1});
    s.Ws = Output<T, Device>(obj, "Ws", {batch, ne, nx + 1});
    s.fac = Output<T, Device>(obj, "fac", {batch, H, ne, ne});
    s.piv = Output<int32_t, Device>(obj, "piv", {batch, H, ne});
}

template <class T, class Device>
void Run(nb::handle params_obj, nb::handle prob_obj, nb::handle sol_obj,
         nb::handle state_obj, uintptr_t stream) {
    const bool has_eq = HasEq(prob_obj);
    const Dims d = DimsOf(prob_obj, has_eq, /*has_ineq=*/false);
    if (has_eq && (d.n_h < 1 || d.n_h > d.n_u))
        throw std::invalid_argument("need 1 <= n_h <= n_u");
    const LqrRegularization<T> params = ReadLqrParameters<T>(params_obj);
    // A view of the Python tensors: nothing is allocated here.
    RiccatiBatch<T> lqr{};
    lqr.gamma = params.gamma;
    lqr.eps = params.eps;
    FillLqrProblem<T, Device>(prob_obj, d, has_eq, lqr);
    FillLqrSolution<T, Device>(sol_obj, d, has_eq, lqr);
    FillRiccatiState<T, Device>(state_obj, d, lqr);

    nb::gil_scoped_release release;
    if constexpr (kIsCuda<Device>) {
#ifdef BSQP_HAVE_CUDA
        const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        RiccatiBackwardBatch(lqr, s);
        RiccatiForwardBatch(lqr, s);
#else
        (void)stream;
        ThrowNoCuda();
#endif
    } else {
        (void)stream;
        RiccatiBackwardBatch(lqr);
        RiccatiForwardBatch(lqr);
    }
}

// Picks the float / double instantiation from the problem dtype.
template <class Device>
void Dispatch(nb::handle params, nb::handle prob, nb::handle sol,
              nb::handle state, uintptr_t stream) {
    if (IsFloat32(prob))
        Run<float, Device>(params, prob, sol, state, stream);
    else
        Run<double, Device>(params, prob, sol, state, stream);
}

void RiccatiCpuPy(nb::handle params, nb::handle prob, nb::handle sol,
                  nb::handle state) {
    Dispatch<Cpu>(params, prob, sol, state, 0);
}
void RiccatiCudaPy(nb::handle params, nb::handle prob, nb::handle sol,
                   nb::handle state, uintptr_t stream) {
    Dispatch<Cuda>(params, prob, sol, state, stream);
}

}  // namespace

void BindRiccati(nb::module_& m) {
    m.def("riccati_cpu", &RiccatiCpuPy, nb::arg("params"), nb::arg("problem"),
          nb::arg("solution"), nb::arg("state"),
          "Riccati recursion on host tensors (bsqp::RiccatiBackwardBatch, "
          "bsqp::RiccatiForwardBatch).");
    m.def("riccati_cuda", &RiccatiCudaPy, nb::arg("params"), nb::arg("problem"),
          nb::arg("solution"), nb::arg("state"), nb::arg("stream") = 0,
          "Riccati recursion on device tensors, on the given cudaStream_t "
          "(bsqp::RiccatiBackwardBatch, bsqp::RiccatiForwardBatch).");
}

}  // namespace bindings
}  // namespace bsqp
