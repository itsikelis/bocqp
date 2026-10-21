# Contributing

## Building

```sh
cmake -S . -B build -G Ninja      # -DBSQP_ENABLE_CUDA=OFF for a CPU-only build
cmake --build build
```

This builds the `bsqp_cpu` and `bsqp_cuda` static libraries and the
examples (`-DBSQP_BUILD_EXAMPLES=OFF` to skip them).

### In Docker

`scripts/docker.sh` runs commands in a container with the toolchain
(`docker/Dockerfile`: CUDA 13.3, CMake, Ninja, Eigen 3.4) and the repository
mounted at `/src`. It needs the NVIDIA Container Toolkit for `--gpus all`.

```sh
scripts/docker.sh                            # configure + build into build/docker
scripts/docker.sh build/docker/di_admm_cpu   # run a binary
scripts/docker.sh bash                       # shell in the container
```

Rebuild the image after changing the Dockerfile with
`docker build -t bsqp-dev docker`.

## Python package

`pyproject.toml` builds the `bsqp` package (`python/bsqp`, with the nanobind
extension from `bindings/`) through scikit-build-core. With
[uv](https://docs.astral.sh/uv/):

```sh
uv sync                                       # build the extension, install torch (cu130) + dev tools
uv run examples/python/di_admm.py --device cuda --dtype float32
```

uv rebuilds the extension when files in `bindings/`, `src/` or `include/`
change. For a CPU-only build pass
`--config-settings=cmake.define.BSQP_ENABLE_CUDA=OFF` (or build with plain
CMake: `-DBSQP_BUILD_PYTHON=ON -DPython_EXECUTABLE=.venv/bin/python`).

The dataclasses in `python/bsqp/types.py` mirror the C++ structs field by
field; `bsqp.riccati` / `bsqp.admm` run on the CPU or the GPU depending on the
tensor device, in float32 or float64 depending on the tensor dtype, and pick
the equality-constrained recursion when `C`, `D`, `d` are given (as
`bsqp::Riccati` / `bsqp::Admm` do in C++ when `n_h > 0`).

## Code style

The repository follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) (also for CUDA), including its naming rules.

| Language   | Formatter                         | Linters                                             |
|------------|-----------------------------------|-----------------------------------------------------|
| C++ / CUDA | `clang-format` (`.clang-format`)  | `cpplint` (`CPPLINT.cfg`), `clang-tidy` naming (`.clang-tidy`) |
| Python     | `ruff format`                     | `ruff check` (`pyproject.toml`)                     |

Use `clang-format` and `clang-tidy` 22 (from LLVM) and `cpplint`
(e.g. `pipx install cpplint`). To run them by hand do:

```sh
clang-format -i $(git ls-files '*.cc' '*.h' '*.cu' '*.cuh')
cpplint --recursive src include bindings
scripts/run_clang_tidy.sh                 # naming check; CLANG_TIDY=... to pick the binary
                                          # (uv run ... to include the bindings)
uv run ruff format python examples && uv run ruff check python examples
```

The `uv sync` dev group provides `cpplint`, `clang-format`, `clang-tidy` and
`ruff`, so the commands above also work through `uv run`.

### Naming exception: math symbols

Names that are math symbols keep their mathematical spelling, even where Google naming would lowercase them. Examples: `A`, `B`, `Q`, `R`, `S`, `M`, `N`, `C`, `D`, `P`, `Ku`, `Knu`, `Pk`, `Rext`. This applies to variables, parameters and struct members.

Everything else follows the Google rules: `CamelCase` types and functions,
`kCamelCase` enumerators and constants, `snake_case` variables and members,
`.cc`/`.h` (`.cu`/`.cuh` for CUDA) files with `#define` header guards.
