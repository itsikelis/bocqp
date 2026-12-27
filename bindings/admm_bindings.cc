// make_admm_problem(n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K, float32, cuda,
// device): an AdmmProblem handle from MakeAdmmCpu / MakeAdmmCuda.
// admm_batch(params, prob, stream): Admm on the handle's arrays, which nothing
// reallocates. AdmmParameters is bocqp::AdmmParameters<double>, converted to
// float for float32 problems.
// Python.h has to precede the standard headers.
// clang-format off
#include <nanobind/nanobind.h>
// clang-format on

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "bindings/common.h"
#include "bocqp/admm.h"

namespace bocqp {
namespace bindings {
namespace {

using AdmmHandle = Handle<AdmmProblemBatched>;
using Params = AdmmParameters<double>;

// Every array of an AdmmProblemBatched with its name and shape, in the order
// of ForEachAdmmArray.
template <class T, class F>
void AdmmFields(AdmmProblemBatched<T>& p, F&& f) {
    const size_t N = p.n_batch, H = p.horizon, nx = p.n_x, nu = p.n_u,
                 nh = p.n_h, nh_K = p.n_h_K, nc = p.n_c;
    // Problem
    f("A", p.A, {N, H, nx, nx});
    f("B", p.B, {N, H, nx, nu});
    f("b", p.b, {N, H, nx});
    f("Q", p.Q, {N, H + 1, nx, nx});
    f("q", p.q, {N, H + 1, nx});
    f("R", p.R, {N, H, nu, nu});
    f("r", p.r, {N, H, nu});
    f("S", p.S, {N, H, nu, nx});
    f("C", p.C, {N, H, nh, nx});
    f("D", p.D, {N, H, nh, nu});
    f("d", p.d, {N, H, nh});
    f("C_K", p.C_K, {N, nh_K, nx});
    f("d_K", p.d_K, {N, nh_K});
    f("M", p.M, {N, H + 1, nc, nx});
    f("N", p.N, {N, H, nc, nu});
    f("n", p.n, {N, H + 1, nc});
    f("lb", p.lb, {N, H + 1, nc});
    f("ub", p.ub, {N, H + 1, nc});
    // Solution, rho, residuals, logs
    f("x", p.x, {N, H + 1, nx});
    f("u", p.u, {N, H, nu});
    f("mu", p.mu, {N, H + 1, nx});
    f("nu", p.nu, {N, H, nh});
    f("nu_K", p.nu_K, {N, nh_K});
    f("ksi", p.ksi, {N, H + 1, nc});
    f("z", p.z, {N, H + 1, nc});
    f("rho", p.rho, {N, H + 1, nc});
    f("rho_bar", p.rho_bar, {N});
    f("r_dual", p.r_dual, {N});
    f("r_prim_eq", p.r_prim_eq, {N});
    f("r_prim_ineq", p.r_prim_ineq, {N});
    f("active", p.active, {N, H + 1, nc});
    f("iters", p.iters, {N});
    f("status", p.status, {N});
    // Augmented cost
    f("Qc", p.Qc, {N, H + 1, nx, nx});
    f("qc", p.qc, {N, H + 1, nx});
    f("Rc", p.Rc, {N, H, nu, nu});
    f("rc", p.rc, {N, H, nu});
    f("Sc", p.Sc, {N, H, nu, nx});
    // Inner LQR (see RiccatiFactors)
    RiccatiFactorsFields(p.factors, N, H, nx, nu, nh, nh > 0 || nh_K > 0, f);
    // Scaling of the last solve (see QpScaling)
    QpScalingFields(p.scaling, N, H, nx, nu, nc, nh, nh_K, f);
    // Previous iterates and scratch
    f("x_prev", p.x_prev, {N, H + 1, nx});
    f("u_prev", p.u_prev, {N, H, nu});
    f("mu_prev", p.mu_prev, {N, H + 1, nx});
    f("nu_prev", p.nu_prev, {N, H, nh});
    f("nu_K_prev", p.nu_K_prev, {N, nh_K});
    f("z_prev", p.z_prev, {N, H + 1, nc});
    f("tmp", p.tmp, {N, H + 1, nc});
    f("stat_hess_x", p.stat_hess_x, {N, nx});
    f("stat_mult_x", p.stat_mult_x, {N, nx});
    f("stat_hess_u", p.stat_hess_u, {N, nu});
    f("stat_mult_u", p.stat_mult_u, {N, nu});
}

template <class T>
nb::object Make(size_t n_batch, size_t horizon, size_t n_x, size_t n_u,
                size_t n_c, size_t n_h, size_t n_h_K, bool cuda, int device) {
    auto fields = [](AdmmProblemBatched<T>& p, auto&& f) { AdmmFields(p, f); };
    if (cuda) {
#ifdef BOCQP_HAVE_CUDA
        return MakeHandle<AdmmProblemBatched, T>(
            [&] {
                return MakeAdmmCuda<T>(n_batch, horizon, n_x, n_u, n_c, n_h,
                                       n_h_K);
            },
            &FreeAdmmCuda<T>, true, device, fields);
#else
        ThrowNoCuda();
#endif
    }
    return MakeHandle<AdmmProblemBatched, T>(
        [&] {
            return MakeAdmmCpu<T>(n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K);
        },
        &FreeAdmmCpu<T>, false, 0, fields);
}

nb::object MakeAdmmProblemPy(size_t n_batch, size_t horizon, size_t n_x,
                             size_t n_u, size_t n_c, size_t n_h, size_t n_h_K,
                             bool float32, bool cuda, int device) {
    return float32 ? Make<float>(n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K,
                                 cuda, device)
                   : Make<double>(n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K,
                                  cuda, device);
}

void Check(const Params& p) {
    const int strategy = static_cast<int>(p.rho_strategy);
    if (strategy < 0 || strategy > 2)
        throw std::invalid_argument("rho_strategy must be a RhoStrategy");
    if (p.max_iter < 0 || p.check_convergence_every < 1 ||
        p.rho_update_every < 1)
        throw std::invalid_argument(
            "need max_iter >= 0, check_convergence_every >= 1, "
            "rho_update_every >= 1");
    if (!(p.alpha > 0 && p.alpha < 2))
        throw std::invalid_argument("alpha must be in (0, 2)");
    if (!(p.rho_min > 0 && p.rho_min <= p.rho_max))
        throw std::invalid_argument("need 0 < rho_min <= rho_max");
    if (!(p.sigma >= 0)) throw std::invalid_argument("sigma must be >= 0");
    if (!(p.rb_mu >= 1 && p.rb_tau > 1 && p.osqp_thr >= 1 &&
          p.rho_eq_scale > 0))
        throw std::invalid_argument(
            "need rb_mu >= 1, rb_tau > 1, osqp_thr >= 1, rho_eq_scale > 0");
    if (p.ruiz_iters < 0)
        throw std::invalid_argument("ruiz_iters must be >= 0");
}

// The parameters in the problem's precision (a copy on the stack).
template <class T>
AdmmParameters<T> Cast(const Params& d) {
    AdmmParameters<T> p{};
    p.riccati_gamma = T(d.riccati_gamma);
    p.riccati_rank_tol = T(d.riccati_rank_tol);
    p.abs_tol = T(d.abs_tol);
    p.rel_tol = T(d.rel_tol);
    p.max_iter = d.max_iter;
    p.active_tol = T(d.active_tol);
    p.check_convergence_every = d.check_convergence_every;
    p.sigma = T(d.sigma);
    p.alpha = T(d.alpha);
    p.rho_init = T(d.rho_init);
    p.rho_min = T(d.rho_min);
    p.rho_max = T(d.rho_max);
    p.rho_update_every = d.rho_update_every;
    p.rho_strategy = d.rho_strategy;
    p.rb_mu = T(d.rb_mu);
    p.rb_tau = T(d.rb_tau);
    p.osqp_thr = T(d.osqp_thr);
    p.row_scaling = d.row_scaling;
    p.rho_eq_scale = T(d.rho_eq_scale);
    p.ruiz_iters = d.ruiz_iters;
    return p;
}

void AdmmPy(const Params& params, const AdmmHandle& h, uintptr_t stream) {
    Check(params);
    Solve(
        h, stream,
        [&](auto& p) {
            using T = std::remove_pointer_t<decltype(p.A)>;
            Admm<T>(Cast<T>(params), p);
        },
        [&](auto& p, auto s) {
#ifdef BOCQP_HAVE_CUDA
            using T = std::remove_pointer_t<decltype(p.A)>;
            Admm<T>(Cast<T>(params), p, s);
#else
            (void)p, (void)s;
#endif
        });
}

}  // namespace

void BindAdmm(nb::module_& m) {
    nb::enum_<AdmmStatus>(m, "AdmmStatus", nb::is_arithmetic(),
                          "Per-item status of Admm (bocqp::AdmmStatus).")
        .value("RUNNING", AdmmStatus::kRunning)
        .value("SOLVED", AdmmStatus::kSolved)
        .value("MAX_ITER", AdmmStatus::kMaxIter)
        .value("FAILED", AdmmStatus::kFailed);
    nb::enum_<RhoStrategy>(m, "RhoStrategy", nb::is_arithmetic(),
                           "Penalty adaptation (bocqp::RhoStrategy).")
        .value("FIXED", RhoStrategy::kFixed)
        .value("RESIDUAL_BALANCING", RhoStrategy::kResidualBalancing)
        .value("OSQP", RhoStrategy::kOsqp);

    nb::class_<Params>(
        m, "AdmmParameters",
        "bocqp::AdmmParameters, with the C++ defaults. Stored in "
        "float64 and converted for float32 problems.")
        .def(nb::init<>())
        .def_rw("riccati_gamma", &Params::riccati_gamma)
        .def_rw("riccati_rank_tol", &Params::riccati_rank_tol)
        .def_rw("abs_tol", &Params::abs_tol)
        .def_rw("rel_tol", &Params::rel_tol)
        .def_rw("max_iter", &Params::max_iter)
        .def_rw("active_tol", &Params::active_tol)
        .def_rw("check_convergence_every", &Params::check_convergence_every)
        .def_rw("sigma", &Params::sigma)
        .def_rw("alpha", &Params::alpha)
        .def_rw("rho_init", &Params::rho_init)
        .def_rw("rho_min", &Params::rho_min)
        .def_rw("rho_max", &Params::rho_max)
        .def_rw("rho_update_every", &Params::rho_update_every)
        .def_rw("rho_strategy", &Params::rho_strategy)
        .def_rw("rb_mu", &Params::rb_mu)
        .def_rw("rb_tau", &Params::rb_tau)
        .def_rw("osqp_thr", &Params::osqp_thr)
        .def_rw("row_scaling", &Params::row_scaling)
        .def_rw("rho_eq_scale", &Params::rho_eq_scale)
        .def_rw("ruiz_iters", &Params::ruiz_iters);

    nb::class_<AdmmHandle> cls(
        m, "AdmmProblem",
        "Batched ADMM problem and state (bocqp::AdmmProblemBatched), built by "
        "MakeAdmmProblem. Every array is a torch tensor attribute viewing the "
        "C++ memory; fill it in place. Arrays with no elements (the equality "
        "fields when n_h (n_h_K) == 0, the rows when n_c == 0) are None.");
    DefCommon(cls);
    DefArrays(cls, [](auto& s, auto&& f) { AdmmFields(s, f); });
    cls.def_prop_ro("n_c", [](const AdmmHandle& h) {
        return h.Visit([](auto& p) { return p.n_c; });
    });

    m.def("make_admm_problem", &MakeAdmmProblemPy, nb::arg("n_batch"),
          nb::arg("horizon"), nb::arg("n_x"), nb::arg("n_u"), nb::arg("n_c"),
          nb::arg("n_h"), nb::arg("n_h_K"), nb::arg("float32"), nb::arg("cuda"),
          nb::arg("device"), "MakeAdmmCpu / MakeAdmmCuda.");
    m.def("admm_batch", &AdmmPy, nb::arg("params"), nb::arg("prob"),
          nb::arg("stream"), "Admm.");
}

}  // namespace bindings
}  // namespace bocqp
