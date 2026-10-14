#!/usr/bin/env bash
# Runs a command inside the diffsqp build container, with the repository
# mounted at /src and the GPU passed through. Without arguments it configures
# and builds into build/docker. The image is built on first use.
#
#   scripts/docker.sh                          # build
#   scripts/docker.sh build/docker/di_admm_cpu # run an example
#   scripts/docker.sh bash                     # interactive shell
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="diffsqp-dev"

if ! docker image inspect "${image}" > /dev/null 2>&1; then
  docker build -t "${image}" "${root}/docker"
fi

if [[ $# -eq 0 ]]; then
  set -- bash -c "cmake -S . -B build/docker -G Ninja && cmake --build build/docker"
fi

tty=()
if [[ -t 0 && -t 1 ]]; then tty=(-it); fi

docker run --rm "${tty[@]}" --gpus all \
  --user "$(id -u):$(id -g)" \
  -v "${root}:/src" -w /src \
  "${image}" "$@"
