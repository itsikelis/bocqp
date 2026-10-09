"""DiffSQP: batched differentiable SQP optimal control (Riccati/LQR kernels)."""

import torch

from . import _diffsqp
from ._diffsqp import has_cuda

__all__ = ["riccati_solve", "riccati_solve_eq", "has_cuda"]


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
