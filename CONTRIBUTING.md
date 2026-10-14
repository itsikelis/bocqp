# Contributing

## Building

```sh
cmake -S . -B build -G Ninja      # -DDIFFSQP_ENABLE_CUDA=OFF for a CPU-only build
cmake --build build
```

This builds the `diffsqp_cpu` and `diffsqp_cuda` static libraries and the
examples (`-DDIFFSQP_BUILD_EXAMPLES=OFF` to skip them).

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
`docker build -t diffsqp-dev docker`.

## Code style

The repository follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) (also for CUDA), including its naming rules.

| Language   | Formatter                         | Linters                                             |
|------------|-----------------------------------|-----------------------------------------------------|
| C++ / CUDA | `clang-format` (`.clang-format`)  | `cpplint` (`CPPLINT.cfg`), `clang-tidy` naming (`.clang-tidy`) |

Use `clang-format` and `clang-tidy` 22 (from LLVM) and `cpplint`
(e.g. `pipx install cpplint`). To run them by hand do:

```sh
clang-format -i $(git ls-files '*.cc' '*.h' '*.cu' '*.cuh')
cpplint --recursive src include
scripts/run_clang_tidy.sh                 # naming check; CLANG_TIDY=... to pick the binary
```

### Naming exception: math symbols

Names that are math symbols keep their mathematical spelling, even where Google naming would lowercase them. Examples: `A`, `B`, `Q`, `R`, `S`, `M`, `N`, `C`, `D`, `P`, `Ku`, `Knu`, `Pk`, `Rext`. This applies to variables, parameters and struct members.

Everything else follows the Google rules: `CamelCase` types and functions,
`kCamelCase` enumerators and constants, `snake_case` variables and members,
`.cc`/`.h` (`.cu`/`.cuh` for CUDA) files with `#define` header guards.
