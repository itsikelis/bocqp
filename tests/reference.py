"""Dense KKT reference for the equality-constrained LQR (float64).

Lagrangian: cost + sum_k lam_{k+1}^T (A dx_k + B du_k + b - dx_{k+1})
                 + sum_k nu_k^T (C dx_k + D du_k + d - eps nu_k),  dx_0 = 0,
which matches the Riccati multipliers  mu_k = P_k dx_k + p_k = lam_k  and the
-eps*I block of R_ext. gamma is added to R (identical to R' + gamma I).
"""

import torch


def kkt_reference(prob, gamma=0.0, eps=1e-8):
    def f(t):
        return t.detach().cpu().double()

    A, B, b, Q, q, R, r, S = (
        f(prob[k]) for k in ["A", "B", "b", "Q", "q", "R", "r", "S"]
    )
    n_h = prob["C"].shape[2] if "C" in prob else 0
    n_batch, horizon, n_x, _ = Q.shape
    n_u = R.shape[2]
    C = f(prob["C"]) if n_h else None
    D = f(prob["D"]) if n_h else None
    d = f(prob["d"]) if n_h else None

    # unknown layout: dx_1..dx_{(horizon - 1)} | du_0..du_{(horizon - 1)-1} | lam_1..lam_{(horizon - 1)} | nu_0..nu_{(horizon - 1)-1}
    def ix(k):
        return slice((k - 1) * n_x, k * n_x)  # k = 1..(horizon - 1)

    def iu(k):
        return slice(
            (horizon - 1) * n_x + k * n_u, (horizon - 1) * n_x + (k + 1) * n_u
        )

    def il(k):
        return slice(
            (horizon - 1) * (n_x + n_u) + (k - 1) * n_x,
            (horizon - 1) * (n_x + n_u) + k * n_x,
        )

    def inn(k):
        return slice(
            (horizon - 1) * (2 * n_x + n_u) + k * n_h,
            (horizon - 1) * (2 * n_x + n_u) + (k + 1) * n_h,
        )

    n_kkt = (horizon - 1) * (2 * n_x + n_u + n_h)

    out = {k: [] for k in ("dx", "du", "mu", "nu")}
    for bi in range(n_batch):
        K = torch.zeros(n_kkt, n_kkt, dtype=torch.float64)
        rhs = torch.zeros(n_kkt, dtype=torch.float64)
        for k in range(1, horizon):  # stationarity in dx_k
            K[ix(k), ix(k)] += Q[bi, k]
            rhs[ix(k)] -= q[bi, k]
            K[ix(k), il(k)] -= torch.eye(n_x, dtype=torch.float64)
            if k < (horizon - 1):
                K[ix(k), iu(k)] += S[bi, k].T
                K[ix(k), il(k + 1)] += A[bi, k].T
                if n_h:
                    K[ix(k), inn(k)] += C[bi, k].T
        for k in range(
            horizon - 1
        ):  # stationarity in du_k, dynamics, constraints
            K[iu(k), iu(k)] += R[bi, k] + gamma * torch.eye(
                n_u, dtype=torch.float64
            )
            rhs[iu(k)] -= r[bi, k]
            K[iu(k), il(k + 1)] += B[bi, k].T
            if k > 0:
                K[iu(k), ix(k)] += S[bi, k]
            # dynamics rows reuse the lam block index: A dx_k + B du_k - dx_{k+1} = -b
            row = il(k + 1)
            K[row, iu(k)] += B[bi, k]
            K[row, ix(k + 1)] -= torch.eye(n_x, dtype=torch.float64)
            rhs[row] -= b[bi, k]
            if k > 0:
                K[row, ix(k)] += A[bi, k]
            if n_h:
                K[iu(k), inn(k)] += D[bi, k].T
                K[inn(k), iu(k)] += D[bi, k]
                if k > 0:
                    K[inn(k), ix(k)] += C[bi, k]
                K[inn(k), inn(k)] -= eps * torch.eye(n_h, dtype=torch.float64)
                rhs[inn(k)] -= d[bi, k]
        z = torch.linalg.solve(K, rhs)
        dx = torch.cat(
            [
                torch.zeros(1, n_x, dtype=torch.float64),
                z[: (horizon - 1) * n_x].view((horizon - 1), n_x),
            ]
        )
        du = z[(horizon - 1) * n_x : (horizon - 1) * (n_x + n_u)].view(
            (horizon - 1), n_u
        )
        lam = z[
            (horizon - 1) * (n_x + n_u) : (horizon - 1) * (2 * n_x + n_u)
        ].view((horizon - 1), n_x)
        nu_mult = z[(horizon - 1) * (2 * n_x + n_u) :].view((horizon - 1), n_h)
        # lam_0 from stationarity in dx_0 (dx_0 = 0)
        lam0 = q[bi, 0] + S[bi, 0].T @ du[0] + A[bi, 0].T @ lam[0]
        if n_h:
            lam0 = lam0 + C[bi, 0].T @ nu_mult[0]
        out["dx"].append(dx)
        out["du"].append(du)
        out["mu"].append(torch.cat([lam0[None], lam]))
        out["nu"].append(nu_mult)
    return {k: torch.stack(v) for k, v in out.items()}


def admm_reference(prob, cons, settings, n_iter, gamma=0.0, eps=1e-8):
    """Dense float64 ADMM (solver_math.tex, Sec. 2) with a fixed rho.

    Runs `n_iter` iterations from a zero start. Each inner LQR with the augmented matrices is solved by `kkt_reference`.
    """
    assert settings.rho_strategy == "fixed"

    def f(t):
        return t.detach().cpu().double()

    P = {k: f(v) for k, v in prob.items()}
    M, N, n, lb, ub = (f(cons[k]) for k in ("M", "N", "n", "lb", "ub"))
    n_batch, horizon, n_x, _ = P["Q"].shape
    n_u = P["R"].shape[2]
    s, a = settings.sigma, settings.alpha

    rho = torch.full_like(n, settings.rho0)
    if settings.row_scaling:
        rho[torch.isneginf(lb) & torch.isposinf(ub)] = settings.rho_min
        rho[lb == ub] = settings.rho0 * settings.rho_eq_scale
    Mt, Nt = M.transpose(-1, -2), N.transpose(-1, -2)
    rM, rN = rho[..., None] * M, rho[:, :-1, :, None] * N

    def eye(m):
        return torch.eye(m, dtype=torch.float64)

    aug = dict(P)
    aug["Q"] = P["Q"] + Mt @ rM + s * eye(n_x)
    aug["R"] = P["R"] + Nt @ rN + s * eye(n_u)
    aug["S"] = P["S"] + Nt @ rM[:, :-1]

    def mv(A, x):
        return (A @ x[..., None]).squeeze(-1)

    dx = torch.zeros(n_batch, horizon, n_x, dtype=torch.float64)
    du = torch.zeros(n_batch, horizon - 1, n_u, dtype=torch.float64)
    z = torch.zeros_like(n)
    xi = torch.zeros_like(n)
    for _ in range(n_iter):
        g = xi - rho * z
        aug["q"] = P["q"] + mv(Mt, g) - s * dx
        aug["r"] = P["r"] + mv(Nt, g[:, :-1]) - s * du
        sol = kkt_reference(aug, gamma=gamma, eps=eps)
        w = mv(M, sol["dx"])
        w[:, :-1] += mv(N, sol["du"])
        dx = a * sol["dx"] + (1 - a) * dx
        du = a * sol["du"] + (1 - a) * du
        zhat = a * w + (1 - a) * z
        z_new = torch.minimum(torch.maximum(zhat + xi / rho, lb - n), ub - n)
        xi = xi + rho * (zhat - z_new)
        z = z_new
    return dict(dx=dx, du=du, z=z, ineq_mult=xi)
