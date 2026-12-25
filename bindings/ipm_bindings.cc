// make_ipm_problem(n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K, float32, cuda,
// device): an IpmProblem handle from MakeIpmCpu / MakeIpmCuda.
// ipm_batch(params, prob, stream): Ipm on the handle's arrays, which nothing
// reallocates. IpmParameters is bocqp::IpmParameters<double>, converted to
// float for float32 problems, except for the tolerances that are not set: they
// get the defaults of the problem's precision.
// Python.h has to precede the standard headers.
// clang-format off
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
// clang-format on

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "bindings/common.h"
#include "bocqp/ipm.h"

namespace bocqp {
namespace bindings {
namespace {

using IpmHandle = Handle<IpmProblemBatched>;

// The tolerances hide those of the base. Without a value (None in Python) they
// are the defaults of the problem's precision.
struct Params : IpmParameters<double> {
    std::optional<double> tol_stat, tol_eq, tol_ineq, tol_comp, rel_tol;
};

// Every array of an IpmProblemBatched with its name and shape, in the order of
// ForEachIpmArray.
template <class T, class F>
void IpmFields(IpmProblemBatched<T>& p, F&& f) {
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
    // Solution, residuals, logs
    f("x", p.x, {N, H + 1, nx});
    f("u", p.u, {N, H, nu});
    f("mu", p.mu, {N, H + 1, nx});
    f("nu", p.nu, {N, H, nh});
    f("nu_K", p.nu_K, {N, nh_K});
    f("ksi", p.ksi, {N, H + 1, nc});
    f("lam_l", p.lam_l, {N, H + 1, nc});
    f("lam_u", p.lam_u, {N, H + 1, nc});
    f("t_l", p.t_l, {N, H + 1, nc});
    f("t_u", p.t_u, {N, H + 1, nc});
    f("r_stat", p.r_stat, {N});
    f("r_eq", p.r_eq, {N});
    f("r_ineq", p.r_ineq, {N});
    f("r_comp", p.r_comp, {N});
    f("gap", p.gap, {N});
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
    // Newton residuals and step, scratch
    f("res_x", p.res_x, {N, H + 1, nx});
    f("res_u", p.res_u, {N, H, nu});
    f("res_dyn", p.res_dyn, {N, H, nx});
    f("res_eq", p.res_eq, {N, H, nh});
    f("res_eq_K", p.res_eq_K, {N, nh_K});
    f("res_lb", p.res_lb, {N, H + 1, nc});
    f("res_ub", p.res_ub, {N, H + 1, nc});
    f("comp_l", p.comp_l, {N, H + 1, nc});
    f("comp_u", p.comp_u, {N, H + 1, nc});
    f("dx", p.dx, {N, H + 1, nx});
    f("du", p.du, {N, H, nu});
    f("dmu", p.dmu, {N, H + 1, nx});
    f("dnu", p.dnu, {N, H, nh});
    f("dnu_K", p.dnu_K, {N, nh_K});
    f("dt_l", p.dt_l, {N, H + 1, nc});
    f("dt_u", p.dt_u, {N, H + 1, nc});
    f("dlam_l", p.dlam_l, {N, H + 1, nc});
    f("dlam_u", p.dlam_u, {N, H + 1, nc});
    f("sides", p.sides, {N, H + 1, nc});
    f("weight", p.weight, {N, H + 1, nc});
    f("tmp", p.tmp, {N, H + 1, nc});
    f("stat_hess_x", p.stat_hess_x, {N, nx});
    f("stat_mult_x", p.stat_mult_x, {N, nx});
    f("stat_hess_u", p.stat_hess_u, {N, nu});
    f("stat_mult_u", p.stat_mult_u, {N, nu});
}

template <class T>
nb::object Make(size_t n_batch, size_t horizon, size_t n_x, size_t n_u,
                size_t n_c, size_t n_h, size_t n_h_K, bool cuda, int device) {
    auto fields = [](IpmProblemBatched<T>& p, auto&& f) { IpmFields(p, f); };
    if (cuda) {
#ifdef BOCQP_HAVE_CUDA
        return MakeHandle<IpmProblemBatched, T>(
            [&] {
                return MakeIpmCuda<T>(n_batch, horizon, n_x, n_u, n_c, n_h,
                                      n_h_K);
            },
            &FreeIpmCuda<T>, true, device, fields);
#else
        ThrowNoCuda();
#endif
    }
    return MakeHandle<IpmProblemBatched, T>(
        [&] {
            return MakeIpmCpu<T>(n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K);
        },
        &FreeIpmCpu<T>, false, 0, fields);
}

nb::object MakeIpmProblemPy(size_t n_batch, size_t horizon, size_t n_x,
                            size_t n_u, size_t n_c, size_t n_h, size_t n_h_K,
                            bool float32, bool cuda, int device) {
    return float32 ? Make<float>(n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K,
                                 cuda, device)
                   : Make<double>(n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K,
                                  cuda, device);
}

template <class T>
void Check(const IpmParameters<T>& p) {
    const int warm_start = static_cast<int>(p.warm_start);
    if (warm_start < 0 || warm_start > 2)
        throw std::invalid_argument("warm_start must be an IpmWarmStart");
    if (p.max_iter < 0) throw std::invalid_argument("max_iter must be >= 0");
    if (!(p.tol_stat >= 0 && p.tol_eq >= 0 && p.tol_ineq >= 0 &&
          p.tol_comp > 0 && p.rel_tol >= 0))
        throw std::invalid_argument(
            "need tol_stat, tol_eq, tol_ineq, rel_tol >= 0 and tol_comp > 0");
    if (!(p.mu0 > 0 && p.warm_start_min > 0))
        throw std::invalid_argument("mu0 and warm_start_min must be > 0");
    if (!(p.tau_min < p.tol_comp))
        throw std::invalid_argument("need tau_min < tol_comp");
}

// The checked parameters in the problem's precision (a copy on the stack).
template <class T>
IpmParameters<T> Cast(const Params& d) {
    IpmParameters<T> p{};
    p.riccati_gamma = T(d.riccati_gamma);
    p.riccati_rank_tol = T(d.riccati_rank_tol);
    auto set = [](const std::optional<double>& v, T* dst) {
        if (v) *dst = T(*v);
    };
    set(d.tol_stat, &p.tol_stat);
    set(d.tol_eq, &p.tol_eq);
    set(d.tol_ineq, &p.tol_ineq);
    set(d.tol_comp, &p.tol_comp);
    set(d.rel_tol, &p.rel_tol);
    p.max_iter = d.max_iter;
    p.alpha_min = T(d.alpha_min);
    p.mu0 = T(d.mu0);
    p.tau_min = T(d.tau_min);
    p.lam_min = T(d.lam_min);
    p.t_min = T(d.t_min);
    p.mask_equal_bounds = d.mask_equal_bounds;
    p.warm_start = d.warm_start;
    p.warm_start_min = T(d.warm_start_min);
    Check(p);
    return p;
}

void IpmPy(const Params& params, const IpmHandle& h, uintptr_t stream) {
    Solve(
        h, stream,
        [&](auto& p) {
            using T = std::remove_pointer_t<decltype(p.A)>;
            Ipm<T>(Cast<T>(params), p);
        },
        [&](auto& p, auto s) {
#ifdef BOCQP_HAVE_CUDA
            using T = std::remove_pointer_t<decltype(p.A)>;
            Ipm<T>(Cast<T>(params), p, s);
#else
            (void)p, (void)s;
#endif
        });
}

}  // namespace

void BindIpm(nb::module_& m) {
    nb::enum_<IpmStatus>(m, "IpmStatus", nb::is_arithmetic(),
                         "Per-item status of Ipm (bocqp::IpmStatus).")
        .value("RUNNING", IpmStatus::kRunning)
        .value("SOLVED", IpmStatus::kSolved)
        .value("MAX_ITER", IpmStatus::kMaxIter)
        .value("FAILED", IpmStatus::kFailed)
        .value("MIN_STEP", IpmStatus::kMinStep);
    nb::enum_<IpmWarmStart>(
        m, "IpmWarmStart", nb::is_arithmetic(),
        "What Ipm reads from the solution on entry (bocqp::IpmWarmStart).")
        .value("COLD", IpmWarmStart::kCold)
        .value("PRIMAL", IpmWarmStart::kPrimal)
        .value("PRIMAL_DUAL", IpmWarmStart::kPrimalDual);

    nb::class_<Params>(
        m, "IpmParameters",
        "bocqp::IpmParameters, with the C++ defaults. Stored in "
        "float64 and converted for float32 problems. The "
        "tolerances tol_* and rel_tol are None until set, which "
        "stands for the defaults of the problem's dtype: 1e-3 in "
        "float32, 1e-6 and rel_tol = 0 in float64.")
        .def(nb::init<>())
        .def_rw("riccati_gamma", &Params::riccati_gamma)
        .def_rw("riccati_rank_tol", &Params::riccati_rank_tol)
        .def_rw("tol_stat", &Params::tol_stat)
        .def_rw("tol_eq", &Params::tol_eq)
        .def_rw("tol_ineq", &Params::tol_ineq)
        .def_rw("tol_comp", &Params::tol_comp)
        .def_rw("rel_tol", &Params::rel_tol)
        .def_rw("max_iter", &Params::max_iter)
        .def_rw("alpha_min", &Params::alpha_min)
        .def_rw("mu0", &Params::mu0)
        .def_rw("tau_min", &Params::tau_min)
        .def_rw("lam_min", &Params::lam_min)
        .def_rw("t_min", &Params::t_min)
        .def_rw("mask_equal_bounds", &Params::mask_equal_bounds)
        .def_rw("warm_start", &Params::warm_start)
        .def_rw("warm_start_min", &Params::warm_start_min);

    nb::class_<IpmHandle> cls(
        m, "IpmProblem",
        "Batched IPM problem and state (bocqp::IpmProblemBatched), built by "
        "MakeIpmProblem. Every array is a torch tensor attribute viewing the "
        "C++ memory; fill it in place. Arrays with no elements (the equality "
        "fields when n_h (n_h_K) == 0, the rows when n_c == 0) are None.");
    DefCommon(cls);
    DefArrays(cls, [](auto& s, auto&& f) { IpmFields(s, f); });
    cls.def_prop_ro("n_c", [](const IpmHandle& h) {
        return h.Visit([](auto& p) { return p.n_c; });
    });

    m.def("make_ipm_problem", &MakeIpmProblemPy, nb::arg("n_batch"),
          nb::arg("horizon"), nb::arg("n_x"), nb::arg("n_u"), nb::arg("n_c"),
          nb::arg("n_h"), nb::arg("n_h_K"), nb::arg("float32"), nb::arg("cuda"),
          nb::arg("device"), "MakeIpmCpu / MakeIpmCuda.");
    m.def("ipm_batch", &IpmPy, nb::arg("params"), nb::arg("prob"),
          nb::arg("stream"), "Ipm.");
}

}  // namespace bindings
}  // namespace bocqp
