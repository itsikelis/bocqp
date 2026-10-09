#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <typeinfo>

#include "diffsqp/riccati.hpp"

namespace nb = nanobind;
using namespace diffsqp;

namespace {

using In = nb::ndarray<nb::ro, nb::c_contig>;
using Out = nb::ndarray<nb::c_contig>;

template <class Arr>
Arr get(nb::dict& d, const char* key) {
  if (!d.contains(key)) throw nb::key_error(key);
  try {
    // convert=false: reject wrong dtype / non-contiguous inputs instead of copying.
    return nb::cast<Arr>(d[key], false);
  } catch (const std::bad_cast&) {
    throw nb::type_error((std::string("'") + key + "' must be a C-contiguous array").c_str());
  }
}

// Validates dtype / device / shape of every array and hands out raw pointers.
template <class T>
struct Args {
  nb::dict &in, &out;
  bool cuda;
  Args(nb::dict& i, nb::dict& o, bool c) : in(i), out(o), cuda(c) {}

  template <class Arr>
  void check(const char* k, const Arr& a, std::initializer_list<int64_t> shape) const {
    if (a.dtype() != nb::dtype<T>()) throw std::invalid_argument(std::string("dtype mismatch for '") + k + "'");
    if (a.device_type() != (cuda ? (int)nb::device::cuda::value : (int)nb::device::cpu::value))
      throw std::invalid_argument(std::string("device mismatch for '") + k + "'");
    bool ok = a.ndim() == shape.size();
    size_t j = 0;
    for (int64_t s : shape) { if (ok && (int64_t)a.shape(j) != s) ok = false; ++j; }
    if (!ok) throw std::invalid_argument(std::string("bad shape for '") + k + "'");
  }
  const T* i(const char* k, std::initializer_list<int64_t> shape) const {
    In a = get<In>(in, k);
    check(k, a, shape);
    return static_cast<const T*>(a.data());
  }
  T* o(const char* k, std::initializer_list<int64_t> shape) const {
    Out a = get<Out>(out, k);
    check(k, a, shape);
    return static_cast<T*>(a.data());
  }
};

template <class T>
void fill_lqr(const Args<T>& a, LqrProblem<T>& pb, LqrSolution<T>& s, int B, int H, int nx, int nu,
              double gamma) {
  pb.B = B; pb.H = H; pb.nx = nx; pb.nu = nu;
  pb.A = a.i("A", {B, H, nx, nx});
  pb.Bm = a.i("B", {B, H, nx, nu});
  pb.b = a.i("b", {B, H, nx});
  pb.Q = a.i("Q", {B, H + 1, nx, nx});
  pb.q = a.i("q", {B, H + 1, nx});
  pb.R = a.i("R", {B, H, nu, nu});
  pb.r = a.i("r", {B, H, nu});
  pb.S = a.i("S", {B, H, nu, nx});
  pb.gamma = static_cast<T>(gamma);
  s.dx = a.o("dx", {B, H + 1, nx});
  s.du = a.o("du", {B, H, nu});
  s.Ku = a.o("Ku", {B, H, nu, nx});
  s.ku = a.o("ku", {B, H, nu});
  s.P = a.o("P", {B, H + 1, nx, nx});
  s.p = a.o("p", {B, H + 1, nx});
  s.mu = a.o("mu", {B, H + 1, nx});
}

template <class T>
void run(nb::dict& in, nb::dict& out, bool eq, double gamma, double eps, uintptr_t stream, bool cuda,
         int B, int H, int nx, int nu) {
  Args<T> a(in, out, cuda);
  void* st = reinterpret_cast<void*>(stream);
  if (!eq) {
    LqrProblem<T> pb{};
    LqrSolution<T> s{};
    fill_lqr(a, pb, s, B, H, nx, nu, gamma);
    nb::gil_scoped_release release;
    if (cuda) {
#ifdef DIFFSQP_HAVE_CUDA
      riccati_cuda<T>(pb, s, st);
#else
      throw std::runtime_error("diffsqp was built without CUDA support");
#endif
    } else {
      riccati_cpu<T>(pb, s);
    }
  } else {
    const int nc = (int)get<In>(in, "C").shape(2);
    if (nc < 1 || nc > nu) throw std::invalid_argument("need 1 <= nc <= nu");
    EqLqrProblem<T> pb{};
    EqLqrSolution<T> s{};
    fill_lqr(a, pb, s, B, H, nx, nu, gamma);
    pb.nc = nc;
    pb.C = a.i("C", {B, H, nc, nx});
    pb.D = a.i("D", {B, H, nc, nu});
    pb.d = a.i("d", {B, H, nc});
    pb.eps = static_cast<T>(eps);
    s.Knu = a.o("Knu", {B, H, nc, nx});
    s.knu = a.o("knu", {B, H, nc});
    s.nu = a.o("nu", {B, H, nc});
    nb::gil_scoped_release release;
    if (cuda) {
#ifdef DIFFSQP_HAVE_CUDA
      riccati_eq_cuda<T>(pb, s, st);
#else
      throw std::runtime_error("diffsqp was built without CUDA support");
#endif
    } else {
      riccati_eq_cpu<T>(pb, s);
    }
  }
}

void dispatch(nb::dict in, nb::dict out, bool eq, double gamma, double eps, uintptr_t stream) {
  In A = get<In>(in, "A");
  In Bm = get<In>(in, "B");
  if (A.ndim() != 4 || Bm.ndim() != 4) throw std::invalid_argument("A and B must be 4-D");
  const int B = (int)A.shape(0), H = (int)A.shape(1), nx = (int)A.shape(2), nu = (int)Bm.shape(3);
  const bool cuda = A.device_type() == nb::device::cuda::value;
  if (!cuda && A.device_type() != nb::device::cpu::value) throw std::invalid_argument("unsupported device");
  if (A.dtype() == nb::dtype<float>()) run<float>(in, out, eq, gamma, eps, stream, cuda, B, H, nx, nu);
  else if (A.dtype() == nb::dtype<double>()) run<double>(in, out, eq, gamma, eps, stream, cuda, B, H, nx, nu);
  else throw std::invalid_argument("dtype must be float32 or float64");
}

}  // namespace

NB_MODULE(_diffsqp, m) {
  m.doc() = "Batched Riccati / LQR kernels (CPU: Eigen+OpenMP, GPU: CUDA); arrays passed via DLPack.";
  // Typical Riccati recursion: inputs A,B,b,Q,q,R,r,S; outputs dx,du,Ku,ku,P,p,mu.
  m.def("riccati", [](nb::dict in, nb::dict out, double gamma, uintptr_t stream) {
          dispatch(in, out, false, gamma, 0.0, stream);
        },
        nb::arg("inputs"), nb::arg("outputs"), nb::arg("gamma") = 0.0, nb::arg("stream") = 0);
  // Equality-constrained recursion: additionally inputs C,D,d; outputs Knu,knu,nu.
  m.def("riccati_eq", [](nb::dict in, nb::dict out, double gamma, double eps, uintptr_t stream) {
          dispatch(in, out, true, gamma, eps, stream);
        },
        nb::arg("inputs"), nb::arg("outputs"), nb::arg("gamma") = 0.0, nb::arg("eps") = 1e-8,
        nb::arg("stream") = 0);
  m.attr("has_cuda") =
#ifdef DIFFSQP_HAVE_CUDA
      true;
#else
      false;
#endif
}
