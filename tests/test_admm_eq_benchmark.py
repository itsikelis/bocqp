"""ADMM + equality-constrained LQR vs ADMM + plain LQR on the same QPs.

Each random QP has stage equalities C dx + D du + d = 0 and box inequalities
lb <= M dx + N du + n <= ub. Two ways to solve it:

  eq_lqr:     ADMM handles only the inequalities; the inner LQR is the
              equality-constrained Riccati recursion (C, D, d passed through).
  normal_lqr: the equalities are appended to the inequality rows with
              lb == ub == 0, so ADMM handles them too and the inner LQR is the
              plain Riccati recursion.

For every run a fresh random batch is solved by both; the report gives the
median over runs of the total ADMM iterations over the batch and of the wall
time of the batched solve.

Run with:  uv run pytest -s tests/test_admm_eq_benchmark.py
     or:   uv run python tests/test_admm_eq_benchmark.py --help
"""

import argparse
import statistics
import time

import torch

import diffsqp

import problems

METHODS = ("eq_lqr", "normal_lqr")
KKT_EPS = 1e-8  # dual regularization of the extended KKT system


def fold_equalities(prob, cons):
    """Moves C dx + D du + d = 0 into the inequality rows (lb == ub == 0).

    Args:
        prob: LQR problem with C, D, d.
        cons: Inequality constraints matching `prob`.

    Returns:
        (prob without C, D, d; constraints with n_c + n_h rows per stage). The
        terminal stage has no equalities, so its extra rows are unbounded.
    """
    lqr = {k: v for k, v in prob.items() if k not in ("C", "D", "d")}
    C, D, d = prob["C"], prob["D"], prob["d"]
    n_batch, _, n_h, n_x = C.shape

    def zeros(*s):
        return C.new_zeros(n_batch, 1, *s)

    inf = float("inf")
    eq_lb = torch.cat([torch.zeros_like(d), zeros(n_h) - inf], 1)
    eq_ub = torch.cat([torch.zeros_like(d), zeros(n_h) + inf], 1)
    folded = dict(
        M=torch.cat([cons["M"], torch.cat([C, zeros(n_h, n_x)], 1)], 2),
        N=torch.cat([cons["N"], D], 2),
        n=torch.cat([cons["n"], torch.cat([d, zeros(n_h)], 1)], 2),
        lb=torch.cat([cons["lb"], eq_lb], 2),
        ub=torch.cat([cons["ub"], eq_ub], 2),
    )
    return lqr, {k: v.contiguous() for k, v in folded.items()}


def make_inputs(dims, seed, dtype, device):
    n_batch, horizon, n_x, n_u, n_h, n_c = dims
    prob = problems.random_problem(
        n_batch, horizon, n_x, n_u, n_h, dtype=dtype, device=device, seed=seed
    )
    cons = problems.random_constraints(prob, n_c, "box", seed=seed + 1)
    lqr, folded = fold_equalities(prob, cons)
    return {"eq_lqr": {**prob, **cons}, "normal_lqr": {**lqr, **folded}}


def timed_solve(inputs, settings, eps):
    sync = inputs["A"].is_cuda
    if sync:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = diffsqp.admm_solve(**inputs, settings=settings, eps=eps)
    if sync:
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def run_benchmark(
    dims,
    n_runs,
    settings,
    dtype=torch.float64,
    device="cpu",
    seed=0,
    eps=KKT_EPS,
):
    """Solves `n_runs` random batches with both methods.

    Returns:
        {method: {"iters": [...], "max_iters": [...], "time": [...],
        "solved": [...]}} with one entry per run (total and slowest-item
        iterations, seconds, solved items), plus the outputs of the last run
        under "last".
    """
    # Warm-up: CUDA context / kernel loading and allocator caches.
    warm = make_inputs(dims, seed - 1, dtype, device)
    for m in METHODS:
        timed_solve(warm[m], settings, eps)

    keys = ("iters", "max_iters", "time", "solved")
    res = {m: {k: [] for k in keys} for m in METHODS}
    last = {}
    for run in range(n_runs):
        inputs = make_inputs(dims, seed + 2 * run, dtype, device)
        # Alternate the order so neither method systematically runs first.
        for m in METHODS if run % 2 == 0 else METHODS[::-1]:
            out, t = timed_solve(inputs[m], settings, eps)
            res[m]["iters"].append(int(out["iters"].sum()))
            res[m]["max_iters"].append(int(out["iters"].max()))
            res[m]["time"].append(t)
            res[m]["solved"].append(
                int((out["status"] == diffsqp.QpStatus.SOLVED).sum())
            )
            last[m] = out
    res["last"] = last
    return res


def report(dims, res, settings, dtype, device, eps=KKT_EPS):
    """Prints the median results over runs; returns {method: (iters, time)}."""
    n_batch, horizon, n_x, n_u, n_h, n_c = dims
    n_runs = len(res[METHODS[0]]["time"])
    lines = [
        f"device={device} dtype={str(dtype).removeprefix('torch.')}"
        f" batch={n_batch} horizon={horizon} n_x={n_x} n_u={n_u}"
        f" n_h={n_h} n_c={n_c} runs={n_runs}"
        f" rho={settings.rho_strategy} lqr={settings.lqr_mode}"
        f" tol={settings.eps_abs:g} kkt_eps={eps:g}",
        # Medians over runs. The batch runs until its slowest item stops, so
        # max iters/item drives the wall time on the GPU.
        f"{'method':>12} {'total iters':>12} {'iters/item':>11}"
        f" {'max iters/item':>15} {'wall time':>11} {'solved':>11}",
    ]
    med = {}
    for m in METHODS:
        it = statistics.median(res[m]["iters"])
        it_max = statistics.median(res[m]["max_iters"])
        t = statistics.median(res[m]["time"])
        solved = min(res[m]["solved"])
        med[m] = (it, t)
        lines.append(
            f"{m:>12} {it:>12.0f} {it / n_batch:>11.1f} {it_max:>15.0f}"
            f" {t * 1e3:>8.2f} ms {solved:>5}/{n_batch:<5}"
        )
    (it_e, t_e), (it_n, t_n) = med["eq_lqr"], med["normal_lqr"]
    lines.append(
        f"normal_lqr / eq_lqr: iters x{it_n / it_e:.2f}, time x{t_n / t_e:.2f}"
    )
    print("\n" + "\n".join(lines))
    return med


DIMS = (64, 30, 6, 4, 2, 4)  # (n_batch, horizon, n_x, n_u, n_h, n_c)
SETTINGS = diffsqp.AdmmSettings(eps_abs=1e-4, eps_rel=1e-4, max_iter=20000)


def test_eq_lqr_vs_normal_lqr(device):
    res = run_benchmark(DIMS, n_runs=5, settings=SETTINGS, device=device)
    report(DIMS, res, SETTINGS, torch.float64, device)

    n_batch = DIMS[0]
    for m in METHODS:
        assert min(res[m]["solved"]) == n_batch, (m, res[m]["solved"])
    # Same QP, so both must land on the same primal solution.
    eq, normal = res["last"]["eq_lqr"], res["last"]["normal_lqr"]
    for k in ("dx", "du"):
        err = (eq[k] - normal[k]).abs().max() / max(1.0, eq[k].abs().max())
        assert err < 1e-3, (k, err.item())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--dims",
        type=int,
        nargs=6,
        default=DIMS,
        metavar=("BATCH", "HORIZON", "NX", "NU", "NH", "NC"),
    )
    p.add_argument("--runs", type=int, default=11)
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--eps", type=float, default=SETTINGS.eps_abs)
    p.add_argument("--rho", default=SETTINGS.rho_strategy)
    p.add_argument("--lqr-mode", default=SETTINGS.lqr_mode)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dtype = getattr(torch, a.dtype)
    settings = diffsqp.AdmmSettings(
        eps_abs=a.eps,
        eps_rel=a.eps,
        max_iter=SETTINGS.max_iter,
        rho_strategy=a.rho,
        lqr_mode=a.lqr_mode,
    )
    kkt_eps = 1e-3 if dtype == torch.float32 else KKT_EPS
    res = run_benchmark(
        tuple(a.dims), a.runs, settings, dtype, a.device, a.seed, kkt_eps
    )
    report(tuple(a.dims), res, settings, dtype, a.device, kkt_eps)


if __name__ == "__main__":
    main()
