"""Random LQR problem generator (seeded)."""

import torch


def random_problem(
    n_batch, horizon, n_x, n_u, n_h=0, dtype=torch.float64, device="cpu", seed=0
):
    g = torch.Generator().manual_seed(seed)

    def rnd(*s):
        return torch.randn(*s, generator=g, dtype=torch.float64)

    # Stable-ish dynamics: scale A to spectral radius <= ~0.95.
    A = rnd(n_batch, horizon - 1, n_x, n_x)
    rad = torch.linalg.eigvals(A).abs().amax(-1)[..., None, None]
    A = (
        A
        / rad
        * (
            0.6
            + 0.35
            * torch.rand(
                n_batch, horizon - 1, 1, 1, generator=g, dtype=torch.float64
            )
        )
    )
    B = rnd(n_batch, horizon - 1, n_x, n_u)
    b = 0.5 * rnd(n_batch, horizon - 1, n_x)

    # Joint cost Hessian [[Q, S^T],[S, R]] is PD, so Q, R > 0 and the problem is convex.
    n = n_x + n_u
    Lm = rnd(n_batch, horizon, n, n)
    Hm = Lm.transpose(-1, -2) @ Lm / n + 0.1 * torch.eye(n, dtype=torch.float64)
    Q = Hm[..., :n_x, :n_x].contiguous()
    R = Hm[:, : horizon - 1, n_x:, n_x:].contiguous()
    S = Hm[:, : horizon - 1, n_x:, :n_x].contiguous()
    q = rnd(n_batch, horizon, n_x)
    r = rnd(n_batch, horizon - 1, n_u)

    prob = dict(A=A, B=B, b=b, Q=Q, q=q, R=R, r=r, S=S)
    if n_h > 0:
        assert n_h < n_u, "D must have full row rank (n_h < n_u)"
        prob.update(
            C=rnd(n_batch, horizon - 1, n_h, n_x),
            D=rnd(n_batch, horizon - 1, n_h, n_u),
            d=rnd(n_batch, horizon - 1, n_h),
        )
    return {
        k: v.to(device=device, dtype=dtype).contiguous()
        for k, v in prob.items()
    }


def random_constraints(prob, n_c, kind="box", seed=0):
    """Stage inequalities lb <= M dx + N du + n <= ub matching `prob` (same dtype / device).

    kind="box":      random M, N, n; bounds are a random box around the constraint values of an
                     anchor trajectory that satisfies the dynamics (and C, D, d), so the QP is
                     feasible by construction while its optimum hits some bounds.
    kind="eq":       lb == ub on non-terminal stages (needs n_c < n_u for full-row-rank N),
                     terminal rows unbounded.
    kind="inactive": all bounds infinite.
    """
    import diffsqp

    g = torch.Generator().manual_seed(seed)

    def rnd(*s):
        return torch.randn(*s, generator=g, dtype=torch.float64)

    P = {k: v.detach().cpu().double() for k, v in prob.items()}
    n_batch, horizon, n_x, _ = P["Q"].shape
    n_u = P["R"].shape[2]
    M = rnd(n_batch, horizon, n_c, n_x)
    N = rnd(n_batch, horizon - 1, n_c, n_u)
    n = 0.1 * rnd(n_batch, horizon, n_c)
    inf = float("inf")
    if kind == "box":
        anchor_cost = dict(
            P, q=rnd(n_batch, horizon, n_x), r=rnd(n_batch, horizon - 1, n_u)
        )
        a = (diffsqp.riccati_solve_eq if "C" in P else diffsqp.riccati_solve)(
            **anchor_cost
        )
        v = (M @ a["dx"][..., None]).squeeze(-1) + n
        v[:, :-1] += (N @ a["du"][..., None]).squeeze(-1)
        lo = 0.05 + 0.5 * torch.rand(
            n_batch, horizon, n_c, generator=g, dtype=torch.float64
        )
        hi = 0.05 + 0.5 * torch.rand(
            n_batch, horizon, n_c, generator=g, dtype=torch.float64
        )
        lb, ub = v - lo, v + hi
    elif kind == "eq":
        assert n_c < n_u, "equality rows need full-row-rank N (n_c < n_u)"
        lb = 0.5 * rnd(n_batch, horizon, n_c)
        lb[:, -1] = -inf
        ub = lb.clone()
        ub[:, -1] = inf
    elif kind == "inactive":
        lb = torch.full((n_batch, horizon, n_c), -inf, dtype=torch.float64)
        ub = torch.full((n_batch, horizon, n_c), inf, dtype=torch.float64)
    else:
        raise ValueError(kind)
    ref = prob["Q"]
    return {
        k: v.to(device=ref.device, dtype=ref.dtype).contiguous()
        for k, v in dict(M=M, N=N, n=n, lb=lb, ub=ub).items()
    }
