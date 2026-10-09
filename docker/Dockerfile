FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git \
        python3 python3-dev python3-pip \
        libomp-dev libeigen3-dev \
    && rm -rf /var/lib/apt/lists/*

# torch is used by the Python wrapper/tests only; the C++ extension speaks DLPack.
RUN pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124 \
    && pip3 install --no-cache-dir numpy scipy pytest nanobind

WORKDIR /workspace
ENV PYTHONPATH=/workspace/python
CMD ["bash"]
