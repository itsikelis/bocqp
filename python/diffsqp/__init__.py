"""DiffSQP: batched differentiable SQP optimal control (Riccati/LQR/ADMM kernels)."""

import enum
from dataclasses import asdict, dataclass

import torch

from . import _diffsqp
from ._diffsqp import has_cuda

__all__ = [
    "riccati_solve",
    "riccati_solve_eq",
    "qp_solve",
    "admm_solve",
    "AdmmSettings",
    "QpStatus",
    "has_cuda",
]


def _prepare(A, B, b, Q, q, R, r, S, extra):
    ins = dict(A=A, B=B, b=b, Q=Q, q=q, R=R, r=r, S=S, **extra)
    ins = {k: v.contiguous() for k, v in ins.items()}
    n_batch, horizon, n_x, _ = Q.shape
    n_u = R.shape[2]
    new = lambda *s: A.new_empty(*s)
    outs = dict(
        dx=new(n_batch, horizon, n_x),
        du=new(n_batch, horizon - 1, n_u),
        Ku=new(n_batch, horizon - 1, n_u, n_x),
        ku=new(n_batch, horizon - 1, n_u),
        P=new(n_batch, horizon, n_x, n_x),
        p=new(n_batch, horizon, n_x),
        mu=new(n_batch, horizon, n_x),
    )
    stream = torch.cuda.current_stream(A.device).cuda_stream if A.is_cuda else 0
    return ins, outs, stream, (n_batch, horizon, n_x, n_u)


def riccati_solve(A, B, b, Q, q, R, r, S, gamma=0.0):
    """Typical batched Riccati recursion for an unconstrained LQR (Cholesky on R').

    Shapes:
    A[n_batch,horizon-1,n_x,n_x] B[n_batch,horizon-1,n_x,n_u] b[n_batch,horizon-1,n_x] Q[n_batch,horizon,n_x,n_x]
    q[n_batch,horizon,n_x] R[n_batch,horizon-1,n_u,n_u] r[n_batch,horizon-1,n_u] S[n_batch,horizon-1,n_u,n_x].

    Returns dict with dx[n_batch,horizon,n_x] du Ku ku P p mu.
    """
    ins, outs, stream, _ = _prepare(A, B, b, Q, q, R, r, S, {})
    _diffsqp.riccati(ins, outs, gamma, stream)
    return outs


def riccati_solve_eq(A, B, b, Q, q, R, r, S, C, D, d, gamma=0.0, eps=1e-8):
    """Batched Riccati recursion with stage equality constraints C dx + D du + d = 0.

    Same inputs as `riccati_solve` plus C[n_batch,horizon-1,n_h,n_x] D[n_batch,horizon-1,n_h,n_u] d[n_batch,horizon-1,n_h] with
    1 <= n_h <= n_u. Solves the extended KKT system [R' D^T; D -eps I] (LU) per stage.

    Returns the `riccati_solve` outputs plus Knu[n_batch,horizon-1,n_h,n_x] knu[n_batch,horizon-1,n_h] nu[n_batch,horizon-1,n_h].
    """
    ins, outs, stream, (n_batch, horizon, n_x, n_u) = _prepare(
        A, B, b, Q, q, R, r, S, dict(C=C, D=D, d=d)
    )
    n_h = C.shape[2]
    outs.update(
        Knu=A.new_empty(n_batch, horizon - 1, n_h, n_x),
        knu=A.new_empty(n_batch, horizon - 1, n_h),
        nu=A.new_empty(n_batch, horizon - 1, n_h),
    )
    _diffsqp.riccati_eq(ins, outs, gamma, eps, stream)
    return outs


class QpStatus(enum.IntEnum):
    """Per-item `status` of `qp_solve` (mirrors diffsqp::QpStatus)."""

    RUNNING = 0
    SOLVED = 1
    MAX_ITER = 2
    FAILED = 3


@dataclass
class AdmmSettings:
    """ADMM settings (solver_math.tex, Sec. 2).

    rho_strategy: "fixed" | "residual_balancing" | "osqp".
    lqr_mode: "full" (whole Riccati recursion every iteration) | "cached" (factorize only when
        rho changes, otherwise recompute only the linear terms).
    row_scaling: rows with lb == ub get rho_bar * rho_eq_scale, rows without finite bounds rho_min.
    """

    rho0: float = 0.1
    rho_min: float = 1e-6
    rho_max: float = 1e6
    sigma: float = 1e-6
    alpha: float = 1.6
    eps_abs: float = 1e-4
    eps_rel: float = 1e-4
    max_iter: int = 4000
    check_every: int = 10
    rho_update_every: int = 25
    rho_strategy: str = "osqp"
    rb_mu: float = 10.0
    rb_tau: float = 2.0
    osqp_thr: float = 5.0
    row_scaling: bool = True
    rho_eq_scale: float = 1e3
    lqr_mode: str = "cached"
    active_tol: float = 1e-8


_SETTINGS = {"admm": AdmmSettings}


def _prepare_qp(A, B, b, Q, q, R, r, S, M, N, n, lb, ub, C, D, d, warm_start):
    eq = C is not None
    if eq != (D is not None) or eq != (d is not None):
        raise ValueError("pass all of C, D, d or none of them")
    extra = dict(M=M, N=N, n=n, lb=lb, ub=ub)
    if eq:
        extra.update(C=C, D=D, d=d)
    ins, outs, stream, (n_batch, horizon, n_x, n_u) = _prepare(A, B, b, Q, q, R, r, S, extra)
    if (lb > ub).any():
        raise ValueError("lb must be <= ub")
    n_c = M.shape[2]
    if eq:
        n_h = C.shape[2]
    ws = warm_start or {}
    init = lambda key, src, shape: (
        src[key].to(A).contiguous().clone() if key in src else A.new_zeros(*shape)
    )
    if eq:
        outs.update(
            Knu=A.new_empty(n_batch, horizon - 1, n_h, n_x),
            knu=A.new_empty(n_batch, horizon - 1, n_h),
            nu=init("nu", ws, (n_batch, horizon - 1, n_h)),
        )
    ws_state = ws.get("state", {})
    outs.update(
        ineq_mult=init("ineq_mult", ws, (n_batch, horizon, n_c)),
        active=torch.empty(n_batch, horizon, n_c, dtype=torch.int8, device=A.device),
        iters=torch.empty(n_batch, dtype=torch.int32, device=A.device),
        status=torch.empty(n_batch, dtype=torch.int32, device=A.device),
        r_prim=A.new_empty(n_batch),
        r_dual=A.new_empty(n_batch),
    )
    outs["dx"] = init("dx", ws, (n_batch, horizon, n_x))
    outs["du"] = init("du", ws, (n_batch, horizon - 1, n_u))
    outs["mu"] = init("mu", ws, (n_batch, horizon, n_x))
    state = dict(
        z=init("z", ws_state, (n_batch, horizon, n_c)),
        rho=A.new_empty(n_batch, horizon, n_c),
        rho_bar=init("rho_bar", ws_state, (n_batch,)),
    )
    return ins, outs, state, stream, eq


def qp_solve(A, B, b, Q, q, R, r, S, M, N, n, lb, ub, C=None, D=None, d=None, *,
             method="admm", settings=None, gamma=0.0, eps=1e-8, warm_start=None):
    """Batched LQR with stage inequalities  lb <= M dx + N du + n <= ub.

    Same LQR inputs as `riccati_solve`, plus M[n_batch,horizon,n_c,n_x] N[n_batch,horizon-1,n_c,n_u]
    n, lb, ub [n_batch,horizon,n_c] (terminal stage: M only; infinite bounds allowed). If C, D, d
    are given, the inner LQR is the equality-constrained recursion of `riccati_solve_eq`.

    method: "admm" (settings: AdmmSettings).
    warm_start: optional dict with any of dx, du, mu, nu, ineq_mult and state (a previous result's
        "state"); missing entries start at zero.

    Returns dict with dx, du, mu, [nu], ineq_mult, active, iters, status (QpStatus), r_prim, r_dual,
    and state (ADMM: z, rho, rho_bar). (dx, du, mu, nu, ineq_mult) is a primal-dual estimate of the
    QP; r_prim / r_dual are its constraint violation and stationarity residual (inf-norms).
    """
    if method not in _SETTINGS:
        raise ValueError(f"unknown method {method!r}; expected one of {sorted(_SETTINGS)}")
    settings = _SETTINGS[method]() if settings is None else settings
    if not isinstance(settings, _SETTINGS[method]):
        raise TypeError(f"method {method!r} needs {_SETTINGS[method].__name__}, got {type(settings).__name__}")

    ins, outs, state, stream, eq = _prepare_qp(A, B, b, Q, q, R, r, S, M, N, n, lb, ub, C, D, d, warm_start)
    _diffsqp.admm(ins, outs, state, asdict(settings), gamma, eps, stream)

    keys = ["dx", "du", "mu"] + (["nu"] if eq else []) + [
        "ineq_mult", "active", "iters", "status", "r_prim", "r_dual"]
    res = {k: outs[k] for k in keys}
    res["state"] = state
    return res


def admm_solve(*args, **kwargs):
    """`qp_solve(..., method="admm")`."""
    return qp_solve(*args, method="admm", **kwargs)
