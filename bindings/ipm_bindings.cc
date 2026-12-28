// make_ipm_problem(n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K, float32, cuda,
// device): an IpmProblem handle from MakeIpmCpu / MakeIpmCuda.
// ipm_batch(params, prob, stream): Ipm on the handle's arrays, which nothing
// reallocates. IpmParameters holds float64 values, converted to float for
// float32 problems.
// Python.h has to precede the standard headers.
// clang-format off
#include <nanobind/nanobind.h>
// clang-format on

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include <nanobind/stl/optional.h>

#include "bindings/common.h"
#include "bocqp/ipm.h"

namespace bocqp {
namespace bindings {
namespace {

using IpmHandle = Handle<IpmProblemBatched>;

// The C++ defaults of abs_tol and delta depend on the precision, which is only
// known with the problem. Here they are empty (None) until the user sets them,
// and Cast then takes the default for the precision of the problem.
struct Params : IpmParameters<double> {
    std::optional<double> user_abs_tol;
    std::optional<double> user_delta;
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
    f("ksi_l", p.ksi_l, {N, H + 1, nc});
    f("ksi_u", p.ksi_u, {N, H + 1, nc});
    f("s_l", p.s_l, {N, H + 1, nc});
    f("s_u", p.s_u, {N, H + 1, nc});
    f("r_dual", p.r_dual, {N});
    f("r_prim_eq", p.r_prim_eq, {N});
    f("r_prim_ineq", p.r_prim_ineq, {N});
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
    // Scaling of the last solve (see QpScaling)
    QpScalingFields(p.scaling, N, H, nx, nu, nc, nh, nh_K, f);
    // Newton residuals and steps (see IpmResidual, IpmStep)
    f("res_x", p.res.x, {N, H + 1, nx});
    f("res_u", p.res.u, {N, H, nu});
    f("res_b", p.res.b, {N, H, nx});
    f("res_d", p.res.d, {N, H, nh});
    f("res_d_K", p.res.d_K, {N, nh_K});
    f("res_l", p.res.l, {N, H + 1, nc});
    f("res_h", p.res.h, {N, H + 1, nc});
    f("res_r_l", p.res.r_l, {N, H + 1, nc});
    f("res_r_u", p.res.r_u, {N, H + 1, nc});
    f("res_ref_x", p.res_ref.x, {N, H + 1, nx});
    f("res_ref_u", p.res_ref.u, {N, H, nu});
    f("res_ref_b", p.res_ref.b, {N, H, nx});
    f("res_ref_d", p.res_ref.d, {N, H, nh});
    f("res_ref_d_K", p.res_ref.d_K, {N, nh_K});
    f("res_ref_l", p.res_ref.l, {N, H + 1, nc});
    f("res_ref_h", p.res_ref.h, {N, H + 1, nc});
    f("res_ref_r_l", p.res_ref.r_l, {N, H + 1, nc});
    f("res_ref_r_u", p.res_ref.r_u, {N, H + 1, nc});
    f("step_x", p.step.x, {N, H + 1, nx});
    f("step_u", p.step.u, {N, H, nu});
    f("step_mu", p.step.mu, {N, H + 1, nx});
    f("step_nu", p.step.nu, {N, H, nh});
    f("step_nu_K", p.step.nu_K, {N, nh_K});
    f("step_ksi_l", p.step.ksi_l, {N, H + 1, nc});
    f("step_ksi_u", p.step.ksi_u, {N, H + 1, nc});
    f("step_s_l", p.step.s_l, {N, H + 1, nc});
    f("step_s_u", p.step.s_u, {N, H + 1, nc});
    f("step_ref_x", p.step_ref.x, {N, H + 1, nx});
    f("step_ref_u", p.step_ref.u, {N, H, nu});
    f("step_ref_mu", p.step_ref.mu, {N, H + 1, nx});
    f("step_ref_nu", p.step_ref.nu, {N, H, nh});
    f("step_ref_nu_K", p.step_ref.nu_K, {N, nh_K});
    f("step_ref_ksi_l", p.step_ref.ksi_l, {N, H + 1, nc});
    f("step_ref_ksi_u", p.step_ref.ksi_u, {N, H + 1, nc});
    f("step_ref_s_l", p.step_ref.s_l, {N, H + 1, nc});
    f("step_ref_s_u", p.step_ref.s_u, {N, H + 1, nc});
    // Scratch
    f("sides", p.sides, {N, H + 1, nc});
    f("theta", p.theta, {N, H + 1, nc});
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

// The parameters in the problem's precision (a copy on the stack), with its
// defaults for abs_tol and delta. Checked after the conversion, which can round
// a value out of its range.
template <class T>
IpmParameters<T> Cast(const Params& d) {
    IpmParameters<T> p{};
    p.riccati_gamma = T(d.riccati_gamma);
    p.riccati_rank_tol = T(d.riccati_rank_tol);
    if (d.user_abs_tol) p.abs_tol = T(*d.user_abs_tol);
    p.rel_tol = T(d.rel_tol);
    p.max_iter = d.max_iter;
    if (d.user_delta) p.delta = T(*d.user_delta);
    p.eta = T(d.eta);
    p.refine = d.refine;
    p.warm_start = d.warm_start;
    p.warm_start_min = T(d.warm_start_min);
    p.ruiz_iters = d.ruiz_iters;
    p.scale_cost = d.scale_cost;

    if (p.max_iter < 0) throw std::invalid_argument("max_iter must be >= 0");
    if (!(p.delta >= 0)) throw std::invalid_argument("delta must be >= 0");
    if (!(p.eta > 0 && p.eta < 1))
        throw std::invalid_argument("eta must be in (0, 1)");
    if (!(p.warm_start_min > 0))
        throw std::invalid_argument("warm_start_min must be > 0");
    if (p.ruiz_iters < 0)
        throw std::invalid_argument("ruiz_iters must be >= 0");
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
        .value("FAILED", IpmStatus::kFailed);

    nb::class_<Params>(
        m, "IpmParameters",
        "bocqp::IpmParameters, with the C++ defaults. Stored in float64 and "
        "converted for float32 problems. abs_tol and delta are None by "
        "default, which means the C++ default for the dtype of the problem: "
        "1e-6 and 1e-8 in float64, 1e-3 and 1e-4 in float32.")
        .def(nb::init<>())
        .def_rw("riccati_gamma", &Params::riccati_gamma)
        .def_rw("riccati_rank_tol", &Params::riccati_rank_tol)
        .def_rw("abs_tol", &Params::user_abs_tol, nb::arg().none())
        .def_rw("rel_tol", &Params::rel_tol)
        .def_rw("max_iter", &Params::max_iter)
        .def_rw("delta", &Params::user_delta, nb::arg().none())
        .def_rw("eta", &Params::eta)
        .def_rw("refine", &Params::refine)
        .def_rw("warm_start", &Params::warm_start)
        .def_rw("warm_start_min", &Params::warm_start_min)
        .def_rw("ruiz_iters", &Params::ruiz_iters)
        .def_rw("scale_cost", &Params::scale_cost);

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
