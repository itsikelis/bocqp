"""Python version of examples/cpu/di_lqr_cpu.cc.

Batch of double integrators without inequality constraints, solved by the
Riccati recursion on the CPU or the GPU (picked by the factory's device).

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


def initial_states(n_batch):
    """Initial positions spread over [-2, 2], zero velocity."""
    x0 = torch.zeros(n_batch, 2, dtype=torch.float64)
    x0[:, 0] = torch.linspace(-2.0, 2.0, n_batch, dtype=torch.float64)
    return x0


def fill_double_integrator(prob, dt, x0):
    """Writes the dynamics and cost into a Riccati or AdmmProblem in place."""
    horizon = prob.horizon
    dtype, device = prob.A.dtype, prob.A.device
    A = torch.tensor([[1.0, dt], [0.0, 1.0]], dtype=dtype, device=device)
    prob.A[...] = A
    prob.B[..., 0] = torch.tensor([0.5 * dt * dt, dt], dtype=dtype)
    prob.R[...] = 0.1
    prob.Q[..., 0, 0] = 10.0
    prob.Q[..., 1, 1] = 1.0
    prob.Q[:, horizon] *= 10.0  # heavier terminal cost
    # dx_0 is fixed to 0, so the initial state enters through b_0:
    # dx_1 = A x0 + B du_0.
    prob.b[:, 0] = x0.to(dtype=dtype, device=device) @ A.T


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype", default="float64", choices=["float32", "float64"]
    )
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)

    n_batch, horizon, n_x, n_u = 64, 59, 2, 1
    x0 = initial_states(n_batch)

    # Allocates every array of the batch (problem, solution and solver
    # state), zero-initialized; the dynamics and cost are filled in place.
    # Default parameters: no regularization (R is positive definite).
    lqr = bsqp.MakeRiccati(
        n_batch, horizon, n_x, n_u, dtype=dtype, device=device
    )
    fill_double_integrator(lqr, 0.1, x0)

    # Backward then forward pass; nothing is allocated. The solution is
    # written to lqr.dx, lqr.du, lqr.mu.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    bsqp.RiccatiBackwardBatched(lqr)
    bsqp.RiccatiForwardBatched(lqr)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = 1e3 * (time.perf_counter() - t0)

    dx, du = lqr.dx.cpu().double(), lqr.du.cpu().double()
    A, B, b = (lqr.A.cpu().double(), lqr.B.cpu().double(), lqr.b.cpu().double())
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
