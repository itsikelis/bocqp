"""Random LQR problem generator (seeded)."""
import torch


def random_problem(Bsz, H, nx, nu, nc=0, dtype=torch.float64, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)

    # Stable-ish dynamics: scale A to spectral radius <= ~0.95.
    A = rnd(Bsz, H, nx, nx)
    rad = torch.linalg.eigvals(A).abs().amax(-1)[..., None, None]
    A = A / rad * (0.6 + 0.35 * torch.rand(Bsz, H, 1, 1, generator=g, dtype=torch.float64))
    Bm = rnd(Bsz, H, nx, nu)
    b = 0.5 * rnd(Bsz, H, nx)

    # Joint cost Hessian [[Q, S^T],[S, R]] is PD, so Q, R > 0 and the problem is convex.
    n = nx + nu
    Lm = rnd(Bsz, H + 1, n, n)
    Hm = Lm.transpose(-1, -2) @ Lm / n + 0.1 * torch.eye(n, dtype=torch.float64)
    Q = Hm[..., :nx, :nx].contiguous()
    R = Hm[:, :H, nx:, nx:].contiguous()
    S = Hm[:, :H, nx:, :nx].contiguous()
    q = rnd(Bsz, H + 1, nx)
    r = rnd(Bsz, H, nu)

    prob = dict(A=A, B=Bm, b=b, Q=Q, q=q, R=R, r=r, S=S)
    if nc > 0:
        assert nc < nu, "D must have full row rank (nc < nu)"
        prob.update(C=rnd(Bsz, H, nc, nx), D=rnd(Bsz, H, nc, nu), d=rnd(Bsz, H, nc))
    return {k: v.to(device=device, dtype=dtype).contiguous() for k, v in prob.items()}
