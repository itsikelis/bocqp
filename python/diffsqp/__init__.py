"""DiffSQP: batched differentiable SQP optimal control (Riccati/LQR/ADMM kernels)."""

import dataclasses
import enum

import torch

from . import _diffsqp

has_cuda = _diffsqp.has_cuda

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

    def new(*s):
        return A.new_empty(*s)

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

    Args:
        A: Dynamics state matrices, [n_batch, horizon-1, n_x, n_x].
        B: Dynamics control matrices, [n_batch, horizon-1, n_x, n_u].
        b: Dynamics offsets, [n_batch, horizon-1, n_x].
        Q: State cost Hessians, [n_batch, horizon, n_x, n_x].
        q: State cost gradients, [n_batch, horizon, n_x].
        R: Control cost Hessians, [n_batch, horizon-1, n_u, n_u].
        r: Control cost gradients, [n_batch, horizon-1, n_u].
        S: Cross cost terms, [n_batch, horizon-1, n_u, n_x].
        gamma: Tikhonov regularization added to R'.

    Returns:
        A dict with dx [n_batch, horizon, n_x], du, Ku, ku, P, p and mu.
    """
    ins, outs, stream, _ = _prepare(A, B, b, Q, q, R, r, S, {})
    _diffsqp.riccati(ins, outs, gamma, stream)
    return outs


def riccati_solve_eq(A, B, b, Q, q, R, r, S, C, D, d, gamma=0.0, eps=1e-8):
    """Batched Riccati recursion with stage equality constraints C dx + D du + d = 0.

    Solves the extended KKT system [R' D^T; D -eps I] (LU) at every stage.

    Args:
        A: See `riccati_solve`.
        B: See `riccati_solve`.
        b: See `riccati_solve`.
        Q: See `riccati_solve`.
        q: See `riccati_solve`.
        R: See `riccati_solve`.
        r: See `riccati_solve`.
        S: See `riccati_solve`.
        C: Constraint state matrices, [n_batch, horizon-1, n_h, n_x], with 1 <= n_h <= n_u.
        D: Constraint control matrices, [n_batch, horizon-1, n_h, n_u].
        d: Constraint offsets, [n_batch, horizon-1, n_h].
        gamma: Tikhonov regularization added to R'.
        eps: Dual regularization of the extended KKT system.

    Returns:
        The `riccati_solve` outputs plus Knu [n_batch, horizon-1, n_h, n_x],
        knu [n_batch, horizon-1, n_h] and nu [n_batch, horizon-1, n_h].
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


@dataclasses.dataclass
class AdmmSettings:
    """ADMM settings (solver_math.tex, Sec. 2).

    Attributes:
        rho0: Initial rho_bar when not warm-started.
        rho_min: Lower bound on rho_bar; also the weight of rows with no finite bound.
        rho_max: Upper bound on rho_bar.
        sigma: Proximal weight.
        alpha: Relaxation parameter, in (0, 2).
        eps_abs: Absolute stopping tolerance.
        eps_rel: Relative stopping tolerance.
        max_iter: Maximum number of iterations.
        check_every: Residual / convergence check period.
        rho_update_every: Rho adaptation period (ignored for "fixed").
        rho_strategy: "fixed", "residual_balancing" or "osqp".
        rb_mu: Residual balancing: rescale when one residual exceeds rb_mu x the other.
        rb_tau: Residual balancing: rescaling factor.
        osqp_thr: OSQP: only apply a rho change outside [1/osqp_thr, osqp_thr].
        row_scaling: Rows with lb == ub get rho_bar * rho_eq_scale, rows without finite bounds rho_min.
        rho_eq_scale: Rho multiplier for equality rows when row_scaling is on.
        lqr_mode: "full" (whole Riccati recursion every iteration) or "cached"
            (factorize only when rho changes, otherwise recompute only the linear terms).
        active_tol: |ineq_mult| above which a row at its bound is reported active.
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
    ins, outs, stream, (n_batch, horizon, n_x, n_u) = _prepare(
        A, B, b, Q, q, R, r, S, extra
    )
    if (lb > ub).any():
        raise ValueError("lb must be <= ub")
    n_c = M.shape[2]
    if eq:
        n_h = C.shape[2]
    ws = warm_start or {}

    def init(key, src, shape):
        return (
            src[key].to(A).contiguous().clone()
            if key in src
            else A.new_zeros(*shape)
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
        active=torch.empty(
            n_batch, horizon, n_c, dtype=torch.int8, device=A.device
        ),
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


def qp_solve(
    A,
    B,
    b,
    Q,
    q,
    R,
    r,
    S,
    M,
    N,
    n,
    lb,
    ub,
    C=None,
    D=None,
    d=None,
    *,
    method="admm",
    settings=None,
    gamma=0.0,
    eps=1e-8,
    warm_start=None,
):
    """Batched LQR with stage inequalities lb <= M dx + N du + n <= ub.

    Args:
        A: See `riccati_solve`.
        B: See `riccati_solve`.
        b: See `riccati_solve`.
        Q: See `riccati_solve`.
        q: See `riccati_solve`.
        R: See `riccati_solve`.
        r: See `riccati_solve`.
        S: See `riccati_solve`.
        M: Inequality state matrices, [n_batch, horizon, n_c, n_x]. The
            terminal stage uses M only.
        N: Inequality control matrices, [n_batch, horizon-1, n_c, n_u].
        n: Inequality offsets, [n_batch, horizon, n_c].
        lb: Lower bounds, [n_batch, horizon, n_c]; -inf is allowed.
        ub: Upper bounds, [n_batch, horizon, n_c]; +inf is allowed.
        C: Optional equality constraints (see `riccati_solve_eq`). If C, D, d
            are given, the inner LQR is the equality-constrained recursion.
        D: See C.
        d: See C.
        method: QP method; only "admm" (settings: AdmmSettings) for now.
        settings: Method settings; defaults to the method's default settings.
        gamma: Tikhonov regularization added to R'.
        eps: Dual regularization of the extended KKT system.
        warm_start: Optional dict with any of dx, du, mu, nu, ineq_mult and
            state (a previous result's "state"); missing entries start at zero.

    Returns:
        A dict with dx, du, mu, [nu], ineq_mult, active, iters, status
        (QpStatus), r_prim, r_dual and state (ADMM: z, rho, rho_bar).
        (dx, du, mu, nu, ineq_mult) is a primal-dual estimate of the QP;
        r_prim / r_dual are its constraint violation and stationarity
        residual (inf-norms).

    Raises:
        ValueError: If the method is unknown, only some of C, D, d are given,
            or lb > ub somewhere.
        TypeError: If settings do not match the method.
    """
    if method not in _SETTINGS:
        raise ValueError(
            f"unknown method {method!r}; expected one of {sorted(_SETTINGS)}"
        )
    settings = _SETTINGS[method]() if settings is None else settings
    if not isinstance(settings, _SETTINGS[method]):
        raise TypeError(
            f"method {method!r} needs {_SETTINGS[method].__name__}, got {type(settings).__name__}"
        )

    ins, outs, state, stream, eq = _prepare_qp(
        A, B, b, Q, q, R, r, S, M, N, n, lb, ub, C, D, d, warm_start
    )
    _diffsqp.admm(
        ins, outs, state, dataclasses.asdict(settings), gamma, eps, stream
    )

    keys = (
        ["dx", "du", "mu"]
        + (["nu"] if eq else [])
        + ["ineq_mult", "active", "iters", "status", "r_prim", "r_dual"]
    )
    res = {k: outs[k] for k in keys}
    res["state"] = state
    return res


def admm_solve(*args, **kwargs):
    """Solves the QP with ADMM; same as `qp_solve(..., method="admm")`."""
    return qp_solve(*args, method="admm", **kwargs)
