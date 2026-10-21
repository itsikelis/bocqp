// riccati_cpu, riccati_eq_cpu, riccati_cuda, riccati_eq_cuda(params, problem,
// solution[, stream]): LqrParameters, LqrProblem and LqrSolution dataclasses;
// the solution is written in place.
// Python.h has to precede the standard headers.
// clang-format off
#include <nanobind/nanobind.h>
// clang-format on

#include <cstddef>
#include <cstdint>

#include "bindings/common.h"
#include "bsqp/riccati.h"

namespace bsqp {
namespace bindings {
namespace {

template <class T, class Device>
void FillLqrSolution(nb::handle obj, const Dims& d, bool has_eq,
                     LqrSolution<T>& s) {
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

template <class T, class Device, bool has_eq>
void Run(nb::handle params_obj, nb::handle prob_obj, nb::handle sol_obj,
         uintptr_t stream) {
    const Dims d = DimsOf(prob_obj, has_eq, /*has_ineq=*/false);
    const LqrParameters<T> params = ReadLqrParameters<T>(params_obj);
    LqrProblem<T> prob{};
    FillLqrProblem<T, Device>(prob_obj, d, has_eq, prob);
    LqrSolution<T> sol{};
    FillLqrSolution<T, Device>(sol_obj, d, has_eq, sol);

    nb::gil_scoped_release release;
    if constexpr (kIsCuda<Device>) {
#ifdef BSQP_HAVE_CUDA
        void* st = reinterpret_cast<void*>(stream);
        if constexpr (has_eq)
            RiccatiEqCuda<T>(params, prob, sol, st);
        else
            RiccatiCuda<T>(params, prob, sol, st);
#else
        (void)stream;
        ThrowNoCuda();
#endif
    } else {
        (void)stream;
        if constexpr (has_eq)
            RiccatiEqCpu<T>(params, prob, sol);
        else
            RiccatiCpu<T>(params, prob, sol);
    }
}

// Picks the float / double instantiation from the problem dtype.
template <class Device, bool has_eq>
void Dispatch(nb::handle params, nb::handle prob, nb::handle sol,
              uintptr_t stream) {
    if (IsFloat32(prob))
        Run<float, Device, has_eq>(params, prob, sol, stream);
    else
        Run<double, Device, has_eq>(params, prob, sol, stream);
}

void RiccatiCpuPy(nb::handle params, nb::handle prob, nb::handle sol) {
    Dispatch<Cpu, false>(params, prob, sol, 0);
}
void RiccatiEqCpuPy(nb::handle params, nb::handle prob, nb::handle sol) {
    Dispatch<Cpu, true>(params, prob, sol, 0);
}
void RiccatiCudaPy(nb::handle params, nb::handle prob, nb::handle sol,
                   uintptr_t stream) {
    Dispatch<Cuda, false>(params, prob, sol, stream);
}
void RiccatiEqCudaPy(nb::handle params, nb::handle prob, nb::handle sol,
                     uintptr_t stream) {
    Dispatch<Cuda, true>(params, prob, sol, stream);
}

}  // namespace

void BindRiccati(nb::module_& m) {
    m.def("riccati_cpu", &RiccatiCpuPy, nb::arg("params"), nb::arg("problem"),
          nb::arg("solution"),
          "Riccati recursion on host tensors (bsqp::RiccatiCpu).");
    m.def("riccati_eq_cpu", &RiccatiEqCpuPy, nb::arg("params"),
          nb::arg("problem"), nb::arg("solution"),
          "Equality-constrained Riccati recursion on host tensors "
          "(bsqp::RiccatiEqCpu).");
    m.def("riccati_cuda", &RiccatiCudaPy, nb::arg("params"), nb::arg("problem"),
          nb::arg("solution"), nb::arg("stream") = 0,
          "Riccati recursion on device tensors, on the given cudaStream_t "
          "(bsqp::RiccatiCuda).");
    m.def("riccati_eq_cuda", &RiccatiEqCudaPy, nb::arg("params"),
          nb::arg("problem"), nb::arg("solution"), nb::arg("stream") = 0,
          "Equality-constrained Riccati recursion on device tensors, on the "
          "given cudaStream_t (bsqp::RiccatiEqCuda).");
}

}  // namespace bindings
}  // namespace bsqp
