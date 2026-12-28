# Contributing

## Building

```sh
cmake -S . -B build -G Ninja      # -DBOCQP_ENABLE_CUDA=OFF for a CPU-only build
cmake --build build
```

This builds the `bocqp_cpu` and `bocqp_cuda` static libraries and the
examples (`-DBOCQP_BUILD_EXAMPLES=OFF` to skip them). It needs CMake 3.24 or
newer, Eigen 3.4 or newer and OpenMP (see the [README](README.md#requirements)).

### Tests

The C++ tests use [doctest](https://github.com/doctest/doctest) and
[OSQP](https://osqp.org) 1.0 as the reference solver. CMake uses installed
copies when `find_package` finds them and otherwise downloads and builds them
with FetchContent, so the first configure needs network access
(`-DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER` always downloads).

```sh
cmake -S . -B build -G Ninja -DBOCQP_BUILD_TESTS=ON
cmake --build build
./build/tests/bocqp_tests                  # or: ctest --test-dir build --output-on-failure
./build/tests/bocqp_tests -ltc             # list the test cases
./build/tests/bocqp_tests -tc="*KKT*"      # run the matching ones ("*CPU*", "*CUDA*<double>", ...)
./build/tests/bocqp_tests -s               # also print the passing assertions with their values
```

ctest runs the whole binary as one test; filter with the binary itself. Every
test case runs for `float` and `double`, over the batches of `kCases`:

| Test case          | Checks, for every batch item                                         |
|--------------------|----------------------------------------------------------------------|
| `Riccati ...`      | the KKT conditions for every kind of equality, reuse of the factors, semidefinite costs, failure statuses, CPU and GPU agreement |
| `Admm CPU vs OSQP` | `kSolved`, and `x`, `u` match OSQP on the same problem             |
| `Admm CPU KKT`     | the KKT conditions of the solution (`x`, `u`, `mu`, `nu`, `ksi`)   |
| `Ipm CPU ...`      | the same for the IPM, the default parameters, problems without finite bounds, constant rows at `k = 0`, rows with `lb == ub`, warm starts, failed factorizations |
| `... CUDA ...`     | the same on the GPU; passes with a message when there is no device   |
| `... ruiz ...`     | the ADMM and the IPM with equilibration, in good and bad units: the KKT conditions, warm starts, problem data unchanged after success and failure |

- `tests/cases.h`: the problem sizes `kCases`
  (`{n_batch, horizon, n_x, n_u, n_h, n_c, n_h_K, n_h_state}`), the Admm
  parameters and the tolerances. Add a row to test another size.
- `tests/random_problem.h`: `MakeRandomAdmmCpu` / `MakeRandomAdmmCuda`,
  seeded random batches (the same seed gives the same batch on both). The items
  are convex, have stable dynamics and are feasible by construction; some bounds
  are active at the optimum. The argument `units` writes the same problem in badly
  chosen units.
- `tests/riccati_helpers.h`: the problem sizes `kRiccatiCases`, the KKT check and
  the failure cases of the Riccati tests.
- `tests/scaling_helpers.h`: the checks of the equilibration.
- `tests/ipm_helpers.h`: the checks and special problems of the IPM tests.
- `tests/cuda_helpers.h`: device check and copies for the CUDA tests.
- `tests/solve_osqp.h`: the same QP, solved per item with OSQP.
- `tests/kkt.h`: the KKT conditions recomputed from the problem data. Items
  that did not reach `kSolved` are reported, not checked.

OSQP is run at the solver's tolerance, so the comparison checks that the two
solvers agree at the same accuracy. The CUDA tests are plain host C++: they
drive the CUDA backend through its host API, so doctest never goes through
nvcc.

## Python package

`pyproject.toml` builds the `bocqp` package (`python/bocqp`, with the nanobind
extension from `bindings/`) through scikit-build-core. With
[uv](https://docs.astral.sh/uv/):

```sh
uv sync                                       # build the extension, install torch (cu130) + dev tools
uv run examples/python/di_admm.py --device cuda --dtype float32
```

uv rebuilds the extension when files in `bindings/`, `src/` or `include/`
change. For a CPU-only build pass
`--config-settings=cmake.define.BOCQP_ENABLE_CUDA=OFF` (or build with plain
CMake: `-DBOCQP_BUILD_PYTHON=ON -DPython_EXECUTABLE=.venv/bin/python`).

`python/bocqp/solve.py` follows the C++ API: `MakeRiccati`, `MakeAdmmProblem`
and `MakeIpmProblem` allocate a batch (the factories, with `device` and `dtype` in
place of the Cpu/Cuda and float/double variants) whose arrays are torch tensors
viewing the C++ memory; fill them in place and call `RiccatiFactorizeBatched`,
`RiccatiSolveBatched`, `AdmmBatched` or `IpmBatched`. The structs, the parameters and the
enums come from the nanobind module (`bindings/`). `IpmParameters.abs_tol` and
`delta` are `None` by default, which means the C++ default for the `dtype` of the
problem. On CUDA the solves run
asynchronously on `stream`, by default torch's current stream. As in C++, the equality-constrained recursion
is used when `n_h > 0` or `n_h_K > 0`.

## Code style

The repository follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) (also for CUDA), including its naming rules.

| Language   | Formatter                         | Linters                                             |
|------------|-----------------------------------|-----------------------------------------------------|
| C++ / CUDA | `clang-format` (`.clang-format`)  | `cpplint` (`CPPLINT.cfg`), `clang-tidy` (`.clang-tidy`) |
| Python     | `ruff format`                     | `ruff check` (`pyproject.toml`)                     |
| CMake      | `gersemi` (`.gersemirc`)          |                                                     |
| Shell      |                                   | `shellcheck`                                        |

clang-tidy runs the naming rules plus the `bugprone`, `performance` and
`google` checks; `.clang-tidy` lists the ones left out and why. The `uv sync`
dev group provides all the tools (`clang-format` and `clang-tidy` 22), so run
them through `uv run`. To check without modifying files:

```sh
uv run clang-format --dry-run -Werror $(git ls-files '*.cc' '*.h' '*.cu' '*.cuh')
uv run cpplint --recursive --quiet src include bindings tests examples
uv run scripts/run_clang_tidy.sh          # CLANG_TIDY=... to pick the binary
uv run ruff format --check python examples && uv run ruff check python examples
uv run gersemi --check $(git ls-files '*CMakeLists.txt' '*.cmake')
uv run shellcheck $(git ls-files '*.sh')
```

To apply the fixes, use `clang-format -i ...`, `ruff format python examples`
and `gersemi -i ...`. `scripts/run_clang_tidy.sh` configures a compile database
in `build/tidy` with the tests and, under `uv run`, the bindings, so its first
run fetches doctest and OSQP; the CUDA sources are parsed with clang's CUDA
frontend and need `nvcc` on the `PATH` (or `CUDA_PATH`).

### Naming exception: math symbols

Names that are math symbols keep their mathematical spelling, even where Google naming would lowercase them. Examples: `A`, `B`, `Q`, `R`, `S`, `M`, `N`, `C`, `D`, `P`, `Ku`, `Knu`, `Pk`, `Rext`, and the suffix `_K` of the terminal stage (`C_K`, `nu_K`, `n_h_K`). This applies to variables, parameters and struct members.

Everything else follows the Google rules: `CamelCase` types and functions,
`kCamelCase` enumerators and constants, `snake_case` variables and members,
`.cc`/`.h` (`.cu`/`.cuh` for CUDA) files with `#define` header guards.
