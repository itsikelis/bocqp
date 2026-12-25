# bocqp

Batched solvers for optimal control QPs (linear dynamics, quadratic cost),
on the CPU (OpenMP over the batch) and on NVIDIA GPUs (one thread block per
batch item), in `float` or `double`:

- **Riccati / LQR** (`include/bocqp/riccati.h`): a square-root Riccati
  recursion for the LQR, optionally with equality constraints on the stages
  (`C x + D u + d = 0`, also on the state alone) and on the terminal state.
- **ADMM** (`include/bocqp/admm.h`): an OSQP-style ADMM for the LQR with stage
  inequalities `lb <= M x + N u + n <= ub`, which solves the inner LQR with
  the Riccati recursion at each iteration.
- **IPM** (`include/bocqp/ipm.h`): a primal-dual interior point method for the
  same QP, after [HPIPM](https://github.com/giaf/hpipm) (Mehrotra's
  predictor-corrector), with one Riccati factorization per iteration.

Each batch item is the QP

```
min  sum_{k<H} 1/2 x_k^T Q_k x_k + u_k^T S_k x_k + 1/2 u_k^T R_k u_k + q_k^T x_k + r_k^T u_k
     + 1/2 x_H^T Q_H x_H + q_H^T x_H
s.t. x_0 = 0,  x_{k+1} = A_k x_k + B_k u_k + b_k
     C_k x_k + D_k u_k + d_k = 0                    (optional, n_h rows)
     C_K x_H + d_K = 0                              (optional, n_h_K rows)
     lb_k <= M_k x_k + N_k u_k + n_k <= ub_k        (ADMM, IPM; n_c rows; terminal stage: M only)
```

The ADMM and the IPM return the primal solution `x`, `u` together with the
multipliers `mu` (dynamics), `nu`, `nu_K` (equalities) and `ksi` (inequalities), plus
per-item status, iteration count and residuals. The algorithms are derived in
`docs/solver_math.tex`.

## Requirements

- CMake 3.24 or newer, a C++17 compiler, OpenMP, Eigen 3.4 or newer
- Optional: the CUDA toolkit (`-DBOCQP_ENABLE_CUDA=OFF` builds without it)
- Python package: Python 3.10 or newer and PyTorch;
  [uv](https://docs.astral.sh/uv/) for the development setup

## Building

```sh
cmake -S . -B build -G Ninja      # -DBOCQP_ENABLE_CUDA=OFF for a CPU-only build
cmake --build build
```

This builds the static libraries `bocqp_cpu` and `bocqp_cuda` and the examples.

| Option                 | Default | Builds                                            |
|------------------------|---------|---------------------------------------------------|
| `BOCQP_ENABLE_CUDA`    | `ON`    | the CUDA backend `bocqp_cuda`                     |
| `BOCQP_BUILD_EXAMPLES` | `ON`    | `examples/cpu`, `examples/cuda`                   |
| `BOCQP_BUILD_TESTS`    | `OFF`   | the doctest suite (fetches doctest and OSQP)      |
| `BOCQP_BUILD_PYTHON`   | `OFF`   | the nanobind module (normally built by `uv sync`) |

## Usage

All arrays are contiguous, batch-major and row-major; the shapes are listed
in the headers. A factory allocates every array of the batch (problem,
solution and solver workspace), zero-initialized, so a solve allocates
nothing:

```cpp
#include "bocqp/admm.h"

bocqp::AdmmProblemBatched<double> prob =
    bocqp::MakeAdmmCpu<double>(n_batch, horizon, n_x, n_u, n_c /*, n_h, n_h_K */);
// Fill prob.A, prob.B, prob.b, prob.Q, ..., prob.lb, prob.ub.

bocqp::AdmmParameters<double> params{};  // tolerances, rho strategy, ...
bocqp::Admm(params, prob);               // solution in prob.x, prob.u, ...
bocqp::FreeAdmmCpu(prob);
```

On the GPU, `MakeAdmmCuda` allocates device memory (filled with `cudaMemcpy`)
and `bocqp::Admm(params, prob, stream)` runs asynchronously on `stream`. The
zeros left by the factory are a cold start; `x`, `u`, `mu`, `nu`, `nu_K`,
`ksi`, `z` and `rho_bar` are read on entry, so the previous solution warm-starts the next
solve. The Riccati solver follows the same pattern (`MakeRiccatiCpu`,
`RiccatiFactorizeBatch`, `RiccatiSolveBatch`). The factorization only reads the
matrices, so it can be followed by any number of solves with other vectors.

The recursion needs a cost that is positive semidefinite in `(x, u)`, positive
definite in the controls the equalities leave free, and linearly independent
equalities. `Riccati::status` tells per item what went wrong, if anything; the
ADMM and the IPM report `kFailed`. As `x_0 = 0` is fixed, equalities on the state
alone at `k = 0` can only hold with `d_0 = 0`.

The IPM has the same problem fields and is used alike (`MakeIpmCpu`,
`IpmParameters`, `Ipm`, `FreeIpmCpu`, and the `Cuda` variants). It needs far
fewer iterations than the ADMM, each of them more expensive. Two differences:

- It starts cold unless `IpmParameters::warm_start` asks for `kPrimal` or
  `kPrimalDual`.
- Inequality rows with `lb == ub` are not solved reliably, above all in
  `float`: write them as equalities (`C`, `D`, `d` or `C_K`, `d_K`). If that is not
  possible, `IpmParameters::mask_equal_bounds` solves nearly all such problems
  in `double`, but only about half of them in `float`.

The default tolerances depend on the precision: `1e-6` in `double`, and `1e-3`
with `rel_tol = 1e-3` in `float`. In Python, the tolerances of `IpmParameters` are
`None` until set, which stands for these defaults.

The examples solve batches of double integrators with input and velocity
limits:

| Example                         | Solver               |
|---------------------------------|----------------------|
| `examples/cpu/di_lqr_cpu.cc`    | Riccati, CPU         |
| `examples/cpu/di_admm_cpu.cc`   | ADMM, CPU            |
| `examples/cpu/di_ipm_cpu.cc`    | IPM, CPU             |
| `examples/cuda/di_lqr_cuda.cu`  | Riccati, GPU         |
| `examples/cuda/di_admm_cuda.cu` | ADMM, GPU            |
| `examples/cuda/di_ipm_cuda.cu`  | IPM, GPU             |
| `examples/python/di_lqr.py`     | Riccati, Python      |
| `examples/python/di_admm.py`    | ADMM, Python         |
| `examples/python/di_ipm.py`     | IPM, Python          |

```sh
./build/di_admm_cpu
```

### Python

The `bocqp` package mirrors the C++ API on PyTorch tensors; the factories
take `device` (CPU or CUDA) and `dtype` (float32 or float64):

```sh
uv sync
uv run examples/python/di_admm.py --device cuda --dtype float32
```

## Tests

```sh
cmake -S . -B build -G Ninja -DBOCQP_BUILD_TESTS=ON
cmake --build build
./build/tests/bocqp_tests          # or: ctest --test-dir build --output-on-failure
```

Random batches over a range of problem sizes are solved on the CPU and the
GPU and checked against OSQP and the KKT conditions; see
[CONTRIBUTING.md](CONTRIBUTING.md#tests).

## Repository layout

```
include/bocqp/   public headers: problem structs, factories, solver entry points
src/cpu/         CPU backend (Eigen, OpenMP)
src/cuda/        CUDA backend
bindings/        nanobind module; python/bocqp is the Python package around it
examples/        C++, CUDA and Python examples
tests/           doctest suite
docs/            derivation of the algorithms (solver_math.tex)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and code style.
