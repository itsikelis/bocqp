# Contributing

## Code style

The repository follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) (also for CUDA) and the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html), including their naming rules.

| Language   | Formatter                         | Linters                                             |
|------------|-----------------------------------|-----------------------------------------------------|
| C++ / CUDA | `clang-format` (`.clang-format`)  | `cpplint` (`CPPLINT.cfg`), `clang-tidy` naming (`.clang-tidy`) |
| Python     | `ruff format`                     | `ruff check` (`[tool.ruff]` in `pyproject.toml`)    |

All tools are in the `dev` dependency group. To run them by hand do:

```sh
uv sync --group dev
uv run clang-format -i $(git ls-files '*.cc' '*.h' '*.cu' '*.cuh')
uv run cpplint --recursive src include
uv run ruff format
uv run ruff check
scripts/run_clang_tidy.sh                 # naming check
```

### Naming exception: math symbols

Names that are math symbols keep their mathematical spelling, even where Google naming would lowercase them. Examples: `A`, `B`, `Q`, `R`, `S`, `M`, `N`, `C`, `D`, `P`, `Ku`, `Knu`, `Pk`, `Rext`. This applies to C++ variables, parameters and struct members, to Python arguments and variables, and to the dict keys of the Python API.

Everything else follows the Google rules:

- C++: `CamelCase` types and functions, `kCamelCase` enumerators and
  constants, `snake_case` variables and members, `.cc`/`.h` (`.cu`/`.cuh`
  for CUDA) files with `#define` header guards.
- Python: `snake_case` functions and variables, `CapWords` classes,
  `CAPS` constants, Google-style docstrings.
