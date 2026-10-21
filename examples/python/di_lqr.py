"""Python version of examples/cpu/di_lqr_cpu.cc.

Batch of double integrators without inequality constraints, solved by the
Riccati recursion on the CPU or the GPU (picked from the tensor device).

  state x = [position, velocity], control u = acceleration
  min  sum_k x_k^T Q x_k + u_k^T R u_k
  s.t. x_{k+1} = A x_k + B u_k

Run from the repository root:
  uv run examples/python/di_lqr.py [--device cuda] [--dtype float32]
"""

import argparse
import sys
import time

import torch

import bsqp


def double_integrator(n_batch, horizon, dt, dtype, device):
    """LQR of n_batch double integrators with initial positions in [-2, 2]."""
    n_x, n_u = 2, 1

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.float64)

    x0 = zeros(n_batch, n_x)
    x0[:, 0] = torch.linspace(-2.0, 2.0, n_batch, dtype=torch.float64)

    A = zeros(n_batch, horizon, n_x, n_x)
    A[...] = torch.tensor([[1.0, dt], [0.0, 1.0]], dtype=torch.float64)
    B = zeros(n_batch, horizon, n_x, n_u)
    B[..., 0] = torch.tensor([0.5 * dt * dt, dt], dtype=torch.float64)
    # dx_0 is fixed to 0, so the initial state enters through b_0:
    # dx_1 = A x0 + B du_0.
    b = zeros(n_batch, horizon, n_x)
    b[:, 0] = (A[:, 0] @ x0[..., None]).squeeze(-1)

    Q = zeros(n_batch, horizon + 1, n_x, n_x)
    Q[..., 0, 0] = 10.0
    Q[..., 1, 1] = 1.0
    Q[:, horizon] *= 10.0  # heavier terminal cost
    R = torch.full((n_batch, horizon, n_u, n_u), 0.1, dtype=torch.float64)

    def to(t):
        return t.to(dtype=dtype, device=device)

    problem = dict(
        A=to(A),
        B=to(B),
        b=to(b),
        Q=to(Q),
        q=to(zeros(n_batch, horizon + 1, n_x)),
        R=to(R),
        r=to(zeros(n_batch, horizon, n_u)),
        S=to(zeros(n_batch, horizon, n_u, n_x)),
    )
    return problem, x0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype", default="float64", choices=["float32", "float64"]
    )
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)

    n_batch, horizon = 64, 59
    data, x0 = double_integrator(n_batch, horizon, 0.1, dtype, device)
    problem = bsqp.LqrProblem(**data)

    # Default parameters: no regularization (R is positive definite).
    bsqp.riccati(problem)  # warm-up (CUDA context, kernel attributes)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    sol = bsqp.riccati(problem)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = 1e3 * (time.perf_counter() - t0)

    dx, du = sol.dx.cpu().double(), sol.du.cpu().double()
    A, B, b = (data[k].cpu().double() for k in ("A", "B", "b"))
    # Largest violation of dx_{k+1} = A dx_k + B du_k + b_k over the batch.
    pred = (A @ dx[:, :-1, :, None] + B @ du[..., None]).squeeze(-1) + b
    max_dyn = (dx[:, 1:] - pred).abs().max().item()

    print(f"{'item':>6} {'x0':>9} {'pos_end':>9} {'vel_end':>9}")
    for i in range(n_batch):
        if i % 16 == 0 or i == n_batch - 1:
            end = dx[i, horizon]
            print(f"{i:6d} {x0[i, 0]:9.4f} {end[0]:9.4f} {end[1]:9.4f}")
    print(f"solved {n_batch} items in {ms:.3f} ms ({args.dtype}, {device})")
    print(
        f"max |u| = {du.abs().max():.4f}, max |v| = "
        f"{dx[:, 1:, 1].abs().max():.4f}, max dynamics residual = "
        f"{max_dyn:.2e}"
    )
    tol = 1e-9 if dtype == torch.float64 else 1e-4
    return 0 if max_dyn < tol else 1


if __name__ == "__main__":
    sys.exit(main())
