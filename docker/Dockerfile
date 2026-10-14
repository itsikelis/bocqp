# Build environment for diffsqp: CUDA toolkit, CMake, Ninja, Eigen, OpenMP.
# The sources are not copied in; scripts/docker.sh mounts the repository.
FROM nvidia/cuda:13.3.1-devel-ubuntu24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       cmake ninja-build libeigen3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
