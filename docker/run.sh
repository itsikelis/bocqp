#!/usr/bin/env bash
# Run a command inside the container with the repo mounted and the GPU exposed.
# Usage: scripts/run.sh [cmd...]   (no cmd => interactive shell)
set -euo pipefail
cd "$(dirname "$0")"
GPU_FLAG=(--device nvidia.com/gpu=all)
[[ "${DIFFSQP_NO_GPU:-0}" == 1 ]] && GPU_FLAG=()
exec docker run --rm -it "${GPU_FLAG[@]}" --user "$(id -u):$(id -g)" \
    -v "$PWD":/workspace -w /workspace -e HOME=/tmp diffsqp "${@:-bash}"
