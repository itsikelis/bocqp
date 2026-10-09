"""Random LQR problem generator (seeded)."""
import torch


def random_problem(n_batch, horizon, n_x, n_u, n_h=0, dtype=torch.float64, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)

    # Stable-ish dynamics: scale A to spectral radius <= ~0.95.
    A = rnd(n_batch, horizon - 1, n_x, n_x)
    rad = torch.linalg.eigvals(A).abs().amax(-1)[..., None, None]
    A = A / rad * (0.6 + 0.35 * torch.rand(n_batch, horizon - 1, 1, 1, generator=g, dtype=torch.float64))
    B = rnd(n_batch, horizon - 1, n_x, n_u)
    b = 0.5 * rnd(n_batch, horizon - 1, n_x)

    # Joint cost Hessian [[Q, S^T],[S, R]] is PD, so Q, R > 0 and the problem is convex.
    n = n_x + n_u
    Lm = rnd(n_batch, horizon, n, n)
    Hm = Lm.transpose(-1, -2) @ Lm / n + 0.1 * torch.eye(n, dtype=torch.float64)
    Q = Hm[..., :n_x, :n_x].contiguous()
    R = Hm[:, :horizon - 1, n_x:, n_x:].contiguous()
    S = Hm[:, :horizon - 1, n_x:, :n_x].contiguous()
    q = rnd(n_batch, horizon, n_x)
    r = rnd(n_batch, horizon - 1, n_u)

    prob = dict(A=A, B=B, b=b, Q=Q, q=q, R=R, r=r, S=S)
    if n_h > 0:
        assert n_h < n_u, "D must have full row rank (n_h < n_u)"
        prob.update(C=rnd(n_batch, horizon - 1, n_h, n_x), D=rnd(n_batch, horizon - 1, n_h, n_u), d=rnd(n_batch, horizon - 1, n_h))
    return {k: v.to(device=device, dtype=dtype).contiguous() for k, v in prob.items()}
