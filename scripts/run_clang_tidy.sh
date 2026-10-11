#!/usr/bin/env bash
# Runs clang-tidy (Google naming rules, see .clang-tidy) over the C++ and CUDA
# sources using a compile database generated in build/tidy.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build="${root}/build/tidy"
python="${PYTHON:-$(command -v python3)}"
tidy="clang-tidy"
if [[ -x "${root}/.venv/bin/python" ]]; then python="${root}/.venv/bin/python"; fi
if [[ -x "${root}/.venv/bin/clang-tidy" ]]; then tidy="${root}/.venv/bin/clang-tidy"; fi

cmake -S "${root}" -B "${build}" -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DPython_EXECUTABLE="${python}" "$@" > /dev/null

cd "${root}"
mapfile -t cc_files < <(git ls-files '*.cc')
mapfile -t cu_files < <(git ls-files '*.cu')

status=0
"${tidy}" -p "${build}" --quiet "${cc_files[@]}" || status=1
if [[ ${#cu_files[@]} -gt 0 ]]; then
  # The nvcc flags in the compile database are not understood by clang, so the
  # CUDA sources are parsed with clang's CUDA frontend instead. Host-only
  # parsing still sees every __device__/__global__ declaration, and avoids the
  # device-side pass, which rejects kernel launches with CUDA versions newer
  # than clang knows about.
  cuda_path="${CUDA_PATH:-$(dirname "$(dirname "$(command -v nvcc)")")}"
  cuda_args=(-x cuda --cuda-host-only --cuda-path="${cuda_path}"
             -Wno-unknown-cuda-version -std=c++17 -DDIFFSQP_HAVE_CUDA
             -I"${root}/include" -I"${root}/src")
  for f in "${cu_files[@]}"; do
    "${tidy}" --quiet "${f}" -- "${cuda_args[@]}" || status=1
  done
fi
exit "${status}"
