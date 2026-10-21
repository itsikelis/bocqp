// admm_cpu, admm_eq_cpu, admm_cuda, admm_eq_cuda(params, problem, solution[,
// stream]): AdmmParameters, AdmmProblem and AdmmSolution dataclasses; the
// solution is the warm start and is written in place.
// Python.h has to precede the standard headers.
// clang-format off
#include <nanobind/nanobind.h>
// clang-format on

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "bindings/common.h"
#include "bsqp/admm.h"

namespace bsqp {
namespace bindings {
namespace {

template <class T>
AdmmParameters<T> ReadAdmmParameters(nb::handle obj) {
    AdmmParameters<T> p{};
    // QpParameters
    p.lqr = ReadLqrParameters<T>(nb::getattr(obj, "lqr"));
    p.lqr_mode =
        static_cast<LqrMode>(nb::cast<int>(nb::getattr(obj, "lqr_mode")));
    p.eps_abs = Number<T>(obj, "eps_abs");
    p.eps_rel = Number<T>(obj, "eps_rel");
    p.max_iter = nb::cast<int>(nb::getattr(obj, "max_iter"));
    p.active_tol = Number<T>(obj, "active_tol");
    // AdmmParameters
    p.rho0 = Number<T>(obj, "rho0");
    p.rho_min = Number<T>(obj, "rho_min");
    p.rho_max = Number<T>(obj, "rho_max");
    p.sigma = Number<T>(obj, "sigma");
    p.alpha = Number<T>(obj, "alpha");
    p.check_every = nb::cast<int>(nb::getattr(obj, "check_every"));
    p.rho_update_every = nb::cast<int>(nb::getattr(obj, "rho_update_every"));
    p.rho_strategy = static_cast<RhoStrategy>(
        nb::cast<int>(nb::getattr(obj, "rho_strategy")));
    p.rb_mu = Number<T>(obj, "rb_mu");
    p.rb_tau = Number<T>(obj, "rb_tau");
    p.osqp_thr = Number<T>(obj, "osqp_thr");
    p.row_scaling = nb::cast<bool>(nb::getattr(obj, "row_scaling"));
    p.rho_eq_scale = Number<T>(obj, "rho_eq_scale");

    const int mode = static_cast<int>(p.lqr_mode),
              strategy = static_cast<int>(p.rho_strategy);
    if (mode < 0 || mode > 1)
        throw std::invalid_argument("lqr_mode must be an LqrMode");
    if (strategy < 0 || strategy > 2)
        throw std::invalid_argument("rho_strategy must be a RhoStrategy");
    if (p.max_iter < 0 || p.check_every < 1 || p.rho_update_every < 1)
        throw std::invalid_argument(
            "need max_iter >= 0, check_every >= 1, rho_update_every >= 1");
    if (!(p.alpha > 0 && p.alpha < 2))
        throw std::invalid_argument("alpha must be in (0, 2)");
    if (!(p.rho_min > 0 && p.rho_min <= p.rho_max))
        throw std::invalid_argument("need 0 < rho_min <= rho_max");
    if (!(p.sigma >= 0)) throw std::invalid_argument("sigma must be >= 0");
    if (!(p.rb_mu >= 1 && p.rb_tau > 1 && p.osqp_thr >= 1 &&
          p.rho_eq_scale > 0))
        throw std::invalid_argument(
            "need rb_mu >= 1, rb_tau > 1, osqp_thr >= 1, rho_eq_scale > 0");
    return p;
}

template <class T, class Device>
void FillAdmmSolution(nb::handle obj, const Dims& d, bool has_eq,
                      AdmmSolution<T>& s) {
    const size_t batch = d.n_batch, H = d.horizon, nx = d.n_x, nu = d.n_u,
                 nc = d.n_c;
    // QpSolution
    s.dx = Output<T, Device>(obj, "dx", {batch, H + 1, nx});
    s.du = Output<T, Device>(obj, "du", {batch, H, nu});
    s.mu = Output<T, Device>(obj, "mu", {batch, H + 1, nx});
    if (has_eq) s.nu = Output<T, Device>(obj, "nu", {batch, H, d.n_h});
    s.ineq_mult = Output<T, Device>(obj, "ineq_mult", {batch, H + 1, nc});
    s.active = Output<int8_t, Device>(obj, "active", {batch, H + 1, nc});
    s.iters = Output<int32_t, Device>(obj, "iters", {batch});
    s.status = Output<int32_t, Device>(obj, "status", {batch});
    s.r_prim = Output<T, Device>(obj, "r_prim", {batch});
    s.r_dual = Output<T, Device>(obj, "r_dual", {batch});
    // AdmmSolution
    s.z = Output<T, Device>(obj, "z", {batch, H + 1, nc});
    s.rho = Output<T, Device>(obj, "rho", {batch, H + 1, nc});
    s.rho_bar = Output<T, Device>(obj, "rho_bar", {batch});
}

template <class T, class Device, bool has_eq>
void Run(nb::handle params_obj, nb::handle prob_obj, nb::handle sol_obj,
         uintptr_t stream) {
    const Dims d = DimsOf(prob_obj, has_eq, /*has_ineq=*/true);
    const AdmmParameters<T> params = ReadAdmmParameters<T>(params_obj);
    AdmmProblem<T> prob{};
    FillQpProblem<T, Device>(prob_obj, d, has_eq, prob);
    AdmmSolution<T> sol{};
    FillAdmmSolution<T, Device>(sol_obj, d, has_eq, sol);

    nb::gil_scoped_release release;
    if constexpr (kIsCuda<Device>) {
#ifdef BSQP_HAVE_CUDA
        void* st = reinterpret_cast<void*>(stream);
        if constexpr (has_eq)
            AdmmEqCuda<T>(params, prob, sol, st);
        else
            AdmmCuda<T>(params, prob, sol, st);
#else
        (void)stream;
        ThrowNoCuda();
#endif
    } else {
        (void)stream;
        if constexpr (has_eq)
            AdmmEqCpu<T>(params, prob, sol);
        else
            AdmmCpu<T>(params, prob, sol);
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

void AdmmCpuPy(nb::handle params, nb::handle prob, nb::handle sol) {
    Dispatch<Cpu, false>(params, prob, sol, 0);
}
void AdmmEqCpuPy(nb::handle params, nb::handle prob, nb::handle sol) {
    Dispatch<Cpu, true>(params, prob, sol, 0);
}
void AdmmCudaPy(nb::handle params, nb::handle prob, nb::handle sol,
                uintptr_t stream) {
    Dispatch<Cuda, false>(params, prob, sol, stream);
}
void AdmmEqCudaPy(nb::handle params, nb::handle prob, nb::handle sol,
                  uintptr_t stream) {
    Dispatch<Cuda, true>(params, prob, sol, stream);
}

}  // namespace

void BindAdmm(nb::module_& m) {
    m.def("admm_cpu", &AdmmCpuPy, nb::arg("params"), nb::arg("problem"),
          nb::arg("solution"), "ADMM on host tensors (bsqp::AdmmCpu).");
    m.def("admm_eq_cpu", &AdmmEqCpuPy, nb::arg("params"), nb::arg("problem"),
          nb::arg("solution"),
          "ADMM with the equality-constrained inner recursion on host "
          "tensors (bsqp::AdmmEqCpu).");
    m.def("admm_cuda", &AdmmCudaPy, nb::arg("params"), nb::arg("problem"),
          nb::arg("solution"), nb::arg("stream") = 0,
          "ADMM on device tensors, on the given cudaStream_t "
          "(bsqp::AdmmCuda).");
    m.def("admm_eq_cuda", &AdmmEqCudaPy, nb::arg("params"), nb::arg("problem"),
          nb::arg("solution"), nb::arg("stream") = 0,
          "ADMM with the equality-constrained inner recursion on device "
          "tensors, on the given cudaStream_t (bsqp::AdmmEqCuda).");
}

}  // namespace bindings
}  // namespace bsqp
