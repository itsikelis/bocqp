"""Dense KKT reference for the equality-constrained LQR (float64).

Lagrangian: cost + sum_k lam_{k+1}^T (A dx_k + B du_k + b - dx_{k+1})
                 + sum_k nu_k^T (C dx_k + D du_k + d - eps nu_k),  dx_0 = 0,
which matches the Riccati multipliers  mu_k = P_k dx_k + p_k = lam_k  and the
-eps*I block of R_ext. gamma is added to R (identical to R' + gamma I).
"""
import torch


def kkt_reference(prob, gamma=0.0, eps=1e-8):
    f = lambda t: t.detach().cpu().double()
    A, Bm, b, Q, q, R, r, S = (f(prob[k]) for k in "A B b Q q R r S".split())
    nc = prob["C"].shape[2] if "C" in prob else 0
    Bsz, H, nx, _ = A.shape
    nu = Bm.shape[3]
    C = f(prob["C"]) if nc else None
    D = f(prob["D"]) if nc else None
    d = f(prob["d"]) if nc else None

    # unknown layout: dx_1..dx_H | du_0..du_{H-1} | lam_1..lam_H | nu_0..nu_{H-1}
    ix = lambda k: slice((k - 1) * nx, k * nx)                      # k = 1..H
    iu = lambda k: slice(H * nx + k * nu, H * nx + (k + 1) * nu)
    il = lambda k: slice(H * (nx + nu) + (k - 1) * nx, H * (nx + nu) + k * nx)
    inn = lambda k: slice(H * (2 * nx + nu) + k * nc, H * (2 * nx + nu) + (k + 1) * nc)
    N = H * (2 * nx + nu + nc)

    out = {k: [] for k in ("dx", "du", "mu", "nu")}
    for bi in range(Bsz):
        K = torch.zeros(N, N, dtype=torch.float64)
        rhs = torch.zeros(N, dtype=torch.float64)
        for k in range(1, H + 1):  # stationarity in dx_k
            K[ix(k), ix(k)] += Q[bi, k]
            rhs[ix(k)] -= q[bi, k]
            K[ix(k), il(k)] -= torch.eye(nx, dtype=torch.float64)
            if k < H:
                K[ix(k), iu(k)] += S[bi, k].T
                K[ix(k), il(k + 1)] += A[bi, k].T
                if nc:
                    K[ix(k), inn(k)] += C[bi, k].T
        for k in range(H):  # stationarity in du_k, dynamics, constraints
            K[iu(k), iu(k)] += R[bi, k] + gamma * torch.eye(nu, dtype=torch.float64)
            rhs[iu(k)] -= r[bi, k]
            K[iu(k), il(k + 1)] += Bm[bi, k].T
            if k > 0:
                K[iu(k), ix(k)] += S[bi, k]
            # dynamics rows reuse the lam block index: A dx_k + B du_k - dx_{k+1} = -b
            row = il(k + 1)
            K[row, iu(k)] += Bm[bi, k]
            K[row, ix(k + 1)] -= torch.eye(nx, dtype=torch.float64)
            rhs[row] -= b[bi, k]
            if k > 0:
                K[row, ix(k)] += A[bi, k]
            if nc:
                K[iu(k), inn(k)] += D[bi, k].T
                K[inn(k), iu(k)] += D[bi, k]
                if k > 0:
                    K[inn(k), ix(k)] += C[bi, k]
                K[inn(k), inn(k)] -= eps * torch.eye(nc, dtype=torch.float64)
                rhs[inn(k)] -= d[bi, k]
        z = torch.linalg.solve(K, rhs)
        dx = torch.cat([torch.zeros(1, nx, dtype=torch.float64), z[: H * nx].view(H, nx)])
        du = z[H * nx : H * (nx + nu)].view(H, nu)
        lam = z[H * (nx + nu) : H * (2 * nx + nu)].view(H, nx)
        nuv = z[H * (2 * nx + nu) :].view(H, nc)
        # lam_0 from stationarity in dx_0 (dx_0 = 0)
        lam0 = q[bi, 0] + S[bi, 0].T @ du[0] + A[bi, 0].T @ lam[0]
        if nc:
            lam0 = lam0 + C[bi, 0].T @ nuv[0]
        out["dx"].append(dx)
        out["du"].append(du)
        out["mu"].append(torch.cat([lam0[None], lam]))
        out["nu"].append(nuv)
    return {k: torch.stack(v) for k, v in out.items()}
