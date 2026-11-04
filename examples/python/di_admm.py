"""Python version of examples/cpu/di_admm_cpu.cc.

Batch of double integrators with input and velocity limits, solved by ADMM on
the CPU or the GPU (picked by the factory's device).

  state x = [position, velocity], control u = acceleration
  min  sum_k x_k^T Q x_k + u_k^T R u_k
  s.t. x_{k+1} = A x_k + B u_k,  |u_k| <= u_max,  |v_k| <= v_max

Run from the repository root:
  uv run examples/python/di_admm.py [--device cuda] [--dtype float32]
"""

import argparse
import sys
import time

import torch
from di_lqr import fill_double_integrator
from di_lqr import initial_states

import bsqp


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype", default="float64", choices=["float32", "float64"]
    )
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)

    n_batch, horizon, n_x, n_u, n_c = 64, 59, 2, 1, 2
    u_max, v_max = 1.0, 0.5
    x0 = initial_states(n_batch)

    # Allocates every array of the batch (problem, solution and solver
    # state), zero-initialized, and fills the problem in place. The zeros are
    # also a cold start: dx, du, mu, ksi and z are read on entry as the warm
    # start, and rho_bar <= 0 means "start from params.rho_init".
    prob = bsqp.MakeAdmmProblem(
        n_batch, horizon, n_x, n_u, n_c, dtype=dtype, device=device
    )
    fill_double_integrator(prob, 0.1, x0)
    # Inequalities lb <= M dx + N du + n <= ub, n_c = 2 rows per stage:
    #   row 0: |u_k| <= u_max (N picks u; unbounded at the terminal stage,
    #          which has no control)
    #   row 1: |v_k| <= v_max (M picks the velocity)
    prob.N[..., 0, 0] = 1.0
    prob.M[..., 1, 1] = 1.0
    prob.ub[..., 0] = u_max
    prob.ub[:, horizon, 0] = float("inf")
    prob.ub[..., 1] = v_max
    prob.lb.copy_(-prob.ub)

    # Default parameters with tighter tolerances (looser in float32).
    params = bsqp.AdmmParameters()
    params.abs_tol = params.rel_tol = 1e-6 if dtype == torch.float64 else 1e-4

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    bsqp.AdmmBatched(params, prob)  # nothing is allocated
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = 1e3 * (time.perf_counter() - t0)

    dx, du = prob.dx.cpu().double(), prob.du.cpu().double()
    iters, status = prob.iters.cpu(), prob.status.cpu()
    n_solved = (status == int(bsqp.AdmmStatus.SOLVED)).sum().item()

    print(f"{'item':>6} {'x0':>9} {'pos_end':>9} {'vel_end':>9} {'iters':>6}")
    for i in range(n_batch):
        if i % 16 == 0 or i == n_batch - 1:
            end = dx[i, horizon]
            print(
                f"{i:6d} {x0[i, 0]:9.4f} {end[0]:9.4f} {end[1]:9.4f} "
                f"{iters[i]:6d}"
            )
    print(
        f"solved {n_solved}/{n_batch} in {ms:.1f} ms, max iterations "
        f"{iters.max()} ({args.dtype}, {device})"
    )
    print(
        f"max |u| = {du.abs().max():.4f} (limit {u_max:.1f}), max |v| = "
        f"{dx[:, 1:, 1].abs().max():.4f} (limit {v_max:.1f})"
    )
    return 0 if n_solved == n_batch else 1


if __name__ == "__main__":
    sys.exit(main())
