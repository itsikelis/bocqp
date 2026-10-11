#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <typeinfo>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "diffsqp/admm.h"
#include "diffsqp/riccati.h"

namespace nb = nanobind;
using diffsqp::AdmmCpu;
using diffsqp::AdmmEqCpu;
using diffsqp::AdmmSettings;
using diffsqp::AdmmState;
using diffsqp::EqLqrProblem;
using diffsqp::EqLqrSolution;
using diffsqp::InequalityConstraints;
using diffsqp::LqrMode;
using diffsqp::LqrProblem;
using diffsqp::LqrSolution;
using diffsqp::QpSolution;
using diffsqp::RhoStrategy;
using diffsqp::RiccatiCpu;
using diffsqp::RiccatiEqCpu;

#ifdef DIFFSQP_HAVE_CUDA
using diffsqp::AdmmCuda;
using diffsqp::AdmmEqCuda;
using diffsqp::RiccatiCuda;
using diffsqp::RiccatiEqCuda;
#endif

namespace {

using In = nb::ndarray<nb::ro, nb::c_contig>;
using Out = nb::ndarray<nb::c_contig>;

template <class Arr>
Arr Get(nb::dict& d, const char* key) {
    if (!d.contains(key)) throw nb::key_error(key);
    try {
        // convert=false: reject wrong dtype / non-contiguous inputs instead of
        // copying.
        return nb::cast<Arr>(d[key], false);
    } catch (const std::bad_cast&) {
        throw nb::type_error(
            (std::string("'") + key + "' must be a C-contiguous array")
                .c_str());
    }
}

// Validates dtype / device / shape of every array and hands out raw pointers.
template <class T>
struct Args {
    nb::dict &in, &out;
    bool cuda;
    Args(nb::dict& i, nb::dict& o, bool c) : in(i), out(o), cuda(c) {}

    template <class U = T, class Arr>
    void Check(const char* k, const Arr& a,
               std::initializer_list<int64_t> shape) const {
        if (a.dtype() != nb::dtype<U>())
            throw std::invalid_argument(std::string("dtype mismatch for '") +
                                        k + "'");
        if (a.device_type() != (cuda
                                    ? static_cast<int>(nb::device::cuda::value)
                                    : static_cast<int>(nb::device::cpu::value)))
            throw std::invalid_argument(std::string("device mismatch for '") +
                                        k + "'");
        bool ok = a.ndim() == shape.size();
        size_t j = 0;
        for (int64_t s : shape) {
            if (ok && static_cast<int64_t>(a.shape(j)) != s) ok = false;
            ++j;
        }
        if (!ok)
            throw std::invalid_argument(std::string("bad shape for '") + k +
                                        "'");
    }
    const T* Input(const char* k, std::initializer_list<int64_t> shape) const {
        In a = Get<In>(in, k);
        Check(k, a, shape);
        return static_cast<const T*>(a.data());
    }
    template <class U = T>
    U* Output(const char* k, std::initializer_list<int64_t> shape) const {
        Out a = Get<Out>(out, k);
        Check<U>(k, a, shape);
        return static_cast<U*>(a.data());
    }
};

template <class T>
void FillLqr(const Args<T>& a, LqrProblem<T>& pb, LqrSolution<T>& s,
             int n_batch, int horizon, int n_x, int n_u, double gamma) {
    pb.n_batch = n_batch;
    pb.horizon = horizon;
    pb.n_x = n_x;
    pb.n_u = n_u;
    pb.A = a.Input("A", {n_batch, horizon - 1, n_x, n_x});
    pb.B = a.Input("B", {n_batch, horizon - 1, n_x, n_u});
    pb.b = a.Input("b", {n_batch, horizon - 1, n_x});
    pb.Q = a.Input("Q", {n_batch, horizon, n_x, n_x});
    pb.q = a.Input("q", {n_batch, horizon, n_x});
    pb.R = a.Input("R", {n_batch, horizon - 1, n_u, n_u});
    pb.r = a.Input("r", {n_batch, horizon - 1, n_u});
    pb.S = a.Input("S", {n_batch, horizon - 1, n_u, n_x});
    pb.gamma = static_cast<T>(gamma);
    s.dx = a.Output("dx", {n_batch, horizon, n_x});
    s.du = a.Output("du", {n_batch, horizon - 1, n_u});
    s.Ku = a.Output("Ku", {n_batch, horizon - 1, n_u, n_x});
    s.ku = a.Output("ku", {n_batch, horizon - 1, n_u});
    s.P = a.Output("P", {n_batch, horizon, n_x, n_x});
    s.p = a.Output("p", {n_batch, horizon, n_x});
    s.mu = a.Output("mu", {n_batch, horizon, n_x});
}

template <class T>
void Run(nb::dict& in, nb::dict& out, bool eq, double gamma, double eps,
         uintptr_t stream, bool cuda, int n_batch, int horizon, int n_x,
         int n_u) {
    Args<T> a(in, out, cuda);
    void* st = reinterpret_cast<void*>(stream);
    if (!eq) {
        LqrProblem<T> pb{};
        LqrSolution<T> s{};
        FillLqr(a, pb, s, n_batch, horizon, n_x, n_u, gamma);
        nb::gil_scoped_release release;
        if (cuda) {
#ifdef DIFFSQP_HAVE_CUDA
            RiccatiCuda<T>(pb, s, st);
#else
            throw std::runtime_error("diffsqp was built without CUDA support");
#endif
        } else {
            RiccatiCpu<T>(pb, s);
        }
    } else {
        const int n_h = static_cast<int>(Get<In>(in, "C").shape(2));
        if (n_h < 1 || n_h > n_u)
            throw std::invalid_argument("need 1 <= n_h <= n_u");
        EqLqrProblem<T> pb{};
        EqLqrSolution<T> s{};
        FillLqr(a, pb, s, n_batch, horizon, n_x, n_u, gamma);
        pb.n_h = n_h;
        pb.C = a.Input("C", {n_batch, horizon - 1, n_h, n_x});
        pb.D = a.Input("D", {n_batch, horizon - 1, n_h, n_u});
        pb.d = a.Input("d", {n_batch, horizon - 1, n_h});
        pb.eps = static_cast<T>(eps);
        s.Knu = a.Output("Knu", {n_batch, horizon - 1, n_h, n_x});
        s.knu = a.Output("knu", {n_batch, horizon - 1, n_h});
        s.nu = a.Output("nu", {n_batch, horizon - 1, n_h});
        nb::gil_scoped_release release;
        if (cuda) {
#ifdef DIFFSQP_HAVE_CUDA
            RiccatiEqCuda<T>(pb, s, st);
#else
            throw std::runtime_error("diffsqp was built without CUDA support");
#endif
        } else {
            RiccatiEqCpu<T>(pb, s);
        }
    }
}

struct Dims {
    int n_batch, horizon, n_x, n_u;
    bool cuda;
    bool f32;
};

Dims DimsOf(nb::dict& in) {
    In A = Get<In>(in, "A");
    In B = Get<In>(in, "B");
    if (A.ndim() != 4 || B.ndim() != 4)
        throw std::invalid_argument("A and B must be 4-D");
    const bool cuda = A.device_type() == nb::device::cuda::value;
    if (!cuda && A.device_type() != nb::device::cpu::value)
        throw std::invalid_argument("unsupported device");
    if (A.dtype() != nb::dtype<float>() && A.dtype() != nb::dtype<double>())
        throw std::invalid_argument("dtype must be float32 or float64");
    return {static_cast<int>(A.shape(0)),
            static_cast<int>(A.shape(1)) + 1,
            static_cast<int>(A.shape(2)),
            static_cast<int>(B.shape(3)),
            cuda,
            A.dtype() == nb::dtype<float>()};
}

void Dispatch(nb::dict in, nb::dict out, bool eq, double gamma, double eps,
              uintptr_t stream) {
    const Dims g = DimsOf(in);
    if (g.f32)
        Run<float>(in, out, eq, gamma, eps, stream, g.cuda, g.n_batch,
                   g.horizon, g.n_x, g.n_u);
    else
        Run<double>(in, out, eq, gamma, eps, stream, g.cuda, g.n_batch,
                    g.horizon, g.n_x, g.n_u);
}

// ---- ADMM

template <class T>
void FillIneq(const Args<T>& a, InequalityConstraints<T>& c, int n_batch,
              int horizon, int n_x, int n_u) {
    c.n_c = static_cast<int>(Get<In>(a.in, "M").shape(2));
    const int n_c = c.n_c;
    c.M = a.Input("M", {n_batch, horizon, n_c, n_x});
    c.N = a.Input("N", {n_batch, horizon - 1, n_c, n_u});
    c.n = a.Input("n", {n_batch, horizon, n_c});
    c.lb = a.Input("lb", {n_batch, horizon, n_c});
    c.ub = a.Input("ub", {n_batch, horizon, n_c});
}

template <class T>
void FillQpSolution(const Args<T>& a, QpSolution<T>& s, int n_batch,
                    int horizon, int n_c) {
    s.ineq_mult = a.Output("ineq_mult", {n_batch, horizon, n_c});
    s.active = a.template Output<int8_t>("active", {n_batch, horizon, n_c});
    s.iters = a.template Output<int32_t>("iters", {n_batch});
    s.status = a.template Output<int32_t>("status", {n_batch});
    s.r_prim = a.Output("r_prim", {n_batch});
    s.r_dual = a.Output("r_dual", {n_batch});
}

template <class T>
AdmmSettings<T> ParseAdmmSettings(nb::dict d) {
    auto num = [&](const char* k) {
        if (!d.contains(k)) throw nb::key_error(k);
        return nb::cast<double>(d[k]);
    };
    auto str = [&](const char* k) {
        if (!d.contains(k)) throw nb::key_error(k);
        return nb::cast<std::string>(d[k]);
    };
    AdmmSettings<T> s{};
    s.rho0 = static_cast<T>(num("rho0"));
    s.rho_min = static_cast<T>(num("rho_min"));
    s.rho_max = static_cast<T>(num("rho_max"));
    s.sigma = static_cast<T>(num("sigma"));
    s.alpha = static_cast<T>(num("alpha"));
    s.eps_abs = static_cast<T>(num("eps_abs"));
    s.eps_rel = static_cast<T>(num("eps_rel"));
    s.max_iter = static_cast<int>(num("max_iter"));
    s.check_every = static_cast<int>(num("check_every"));
    s.rho_update_every = static_cast<int>(num("rho_update_every"));
    s.rb_mu = static_cast<T>(num("rb_mu"));
    s.rb_tau = static_cast<T>(num("rb_tau"));
    s.osqp_thr = static_cast<T>(num("osqp_thr"));
    s.row_scaling = nb::cast<bool>(d["row_scaling"]);
    s.rho_eq_scale = static_cast<T>(num("rho_eq_scale"));
    s.active_tol = static_cast<T>(num("active_tol"));

    const std::string strategy = str("rho_strategy"), mode = str("lqr_mode");
    if (strategy == "fixed")
        s.rho_strategy = RhoStrategy::kFixed;
    else if (strategy == "residual_balancing")
        s.rho_strategy = RhoStrategy::kResidualBalancing;
    else if (strategy == "osqp")
        s.rho_strategy = RhoStrategy::kOsqp;
    else
        throw std::invalid_argument(
            "rho_strategy must be 'fixed', 'residual_balancing' or 'osqp'");
    if (mode == "full")
        s.lqr_mode = LqrMode::kFull;
    else if (mode == "cached")
        s.lqr_mode = LqrMode::kCached;
    else
        throw std::invalid_argument("lqr_mode must be 'full' or 'cached'");

    if (s.max_iter < 0 || s.check_every < 1 || s.rho_update_every < 1)
        throw std::invalid_argument(
            "need max_iter >= 0, check_every >= 1, rho_update_every >= 1");
    if (!(s.alpha > 0 && s.alpha < 2))
        throw std::invalid_argument("alpha must be in (0, 2)");
    if (!(s.rho_min > 0 && s.rho_min <= s.rho_max))
        throw std::invalid_argument("need 0 < rho_min <= rho_max");
    if (!(s.sigma >= 0)) throw std::invalid_argument("sigma must be >= 0");
    if (!(s.rb_mu >= 1 && s.rb_tau > 1 && s.osqp_thr >= 1 &&
          s.rho_eq_scale > 0))
        throw std::invalid_argument(
            "need rb_mu >= 1, rb_tau > 1, osqp_thr >= 1, rho_eq_scale > 0");
    return s;
}

template <class T>
void RunAdmm(nb::dict& in, nb::dict& out, nb::dict& state, nb::dict& settings,
             double gamma, double eps, uintptr_t stream, const Dims& g) {
    const int n_batch = g.n_batch, horizon = g.horizon, n_x = g.n_x,
              n_u = g.n_u;
    Args<T> a(in, out, g.cuda), sa(in, state, g.cuda);
    void* st_ptr = reinterpret_cast<void*>(stream);
    const AdmmSettings<T> s = ParseAdmmSettings<T>(settings);
    InequalityConstraints<T> cons{};
    FillIneq(a, cons, n_batch, horizon, n_x, n_u);
    QpSolution<T> qp{};
    FillQpSolution(a, qp, n_batch, horizon, cons.n_c);
    AdmmState<T> st{};
    st.z = sa.Output("z", {n_batch, horizon, cons.n_c});
    st.rho = sa.Output("rho", {n_batch, horizon, cons.n_c});
    st.rho_bar = sa.Output("rho_bar", {n_batch});

    if (!in.contains("C")) {
        LqrProblem<T> pb{};
        LqrSolution<T> sol{};
        FillLqr(a, pb, sol, n_batch, horizon, n_x, n_u, gamma);
        nb::gil_scoped_release release;
        if (g.cuda) {
#ifdef DIFFSQP_HAVE_CUDA
            AdmmCuda<T>(pb, cons, s, sol, qp, st, st_ptr);
#else
            throw std::runtime_error("diffsqp was built without CUDA support");
#endif
        } else {
            AdmmCpu<T>(pb, cons, s, sol, qp, st);
        }
    } else {
        const int n_h = static_cast<int>(Get<In>(in, "C").shape(2));
        if (n_h < 1 || n_h > n_u)
            throw std::invalid_argument("need 1 <= n_h <= n_u");
        EqLqrProblem<T> pb{};
        EqLqrSolution<T> sol{};
        FillLqr(a, pb, sol, n_batch, horizon, n_x, n_u, gamma);
        pb.n_h = n_h;
        pb.C = a.Input("C", {n_batch, horizon - 1, n_h, n_x});
        pb.D = a.Input("D", {n_batch, horizon - 1, n_h, n_u});
        pb.d = a.Input("d", {n_batch, horizon - 1, n_h});
        pb.eps = static_cast<T>(eps);
        sol.Knu = a.Output("Knu", {n_batch, horizon - 1, n_h, n_x});
        sol.knu = a.Output("knu", {n_batch, horizon - 1, n_h});
        sol.nu = a.Output("nu", {n_batch, horizon - 1, n_h});
        nb::gil_scoped_release release;
        if (g.cuda) {
#ifdef DIFFSQP_HAVE_CUDA
            AdmmEqCuda<T>(pb, cons, s, sol, qp, st, st_ptr);
#else
            throw std::runtime_error("diffsqp was built without CUDA support");
#endif
        } else {
            AdmmEqCpu<T>(pb, cons, s, sol, qp, st);
        }
    }
}

void DispatchAdmm(nb::dict in, nb::dict out, nb::dict state, nb::dict settings,
                  double gamma, double eps, uintptr_t stream) {
    const Dims g = DimsOf(in);
    if (g.f32)
        RunAdmm<float>(in, out, state, settings, gamma, eps, stream, g);
    else
        RunAdmm<double>(in, out, state, settings, gamma, eps, stream, g);
}

}  // namespace

NB_MODULE(_diffsqp, m) {
    m.doc() =
        "Batched Riccati / LQR / ADMM kernels (CPU: Eigen+OpenMP, GPU: CUDA); "
        "arrays passed via DLPack.";
    // Typical Riccati recursion: inputs A,B,b,Q,q,R,r,S; outputs
    // dx,du,Ku,ku,P,p,mu.
    m.def(
        "riccati",
        [](nb::dict in, nb::dict out, double gamma, uintptr_t stream) {
            Dispatch(in, out, false, gamma, 0.0, stream);
        },
        nb::arg("inputs"), nb::arg("outputs"), nb::arg("gamma") = 0.0,
        nb::arg("stream") = 0);
    // Equality-constrained recursion: additionally inputs C,D,d; outputs
    // Knu,knu,nu.
    m.def(
        "riccati_eq",
        [](nb::dict in, nb::dict out, double gamma, double eps,
           uintptr_t stream) { Dispatch(in, out, true, gamma, eps, stream); },
        nb::arg("inputs"), nb::arg("outputs"), nb::arg("gamma") = 0.0,
        nb::arg("eps") = 1e-8, nb::arg("stream") = 0);
    // ADMM for lb <= M dx + N du + n <= ub on top of the Riccati recursion
    // (equality-constrained inner recursion iff inputs contain C, D, d).
    // Outputs: LQR outputs + ineq_mult, active, iters, status, r_prim, r_dual;
    // dx, du, ineq_mult are also read as the warm start. State: z, rho,
    // rho_bar.
    m.def(
        "admm",
        [](nb::dict in, nb::dict out, nb::dict state, nb::dict settings,
           double gamma, double eps, uintptr_t stream) {
            DispatchAdmm(in, out, state, settings, gamma, eps, stream);
        },
        nb::arg("inputs"), nb::arg("outputs"), nb::arg("state"),
        nb::arg("settings"), nb::arg("gamma") = 0.0, nb::arg("eps") = 1e-8,
        nb::arg("stream") = 0);
    m.attr("has_cuda") =
#ifdef DIFFSQP_HAVE_CUDA
        true;
#else
        false;
#endif
}
