"""DiffSQP: batched differentiable SQP optimal control (Riccati/LQR kernels)."""
import torch

from . import _diffsqp
from ._diffsqp import has_cuda

__all__ = ["riccati_solve", "riccati_solve_eq", "has_cuda"]


def _prepare(A, B, b, Q, q, R, r, S, extra):
    ins = dict(A=A, B=B, b=b, Q=Q, q=q, R=R, r=r, S=S, **extra)
    ins = {k: v.contiguous() for k, v in ins.items()}
    Bsz, H, nx, _ = A.shape
    nu = B.shape[3]
    new = lambda *s: A.new_empty(*s)
    outs = dict(
        dx=new(Bsz, H + 1, nx), du=new(Bsz, H, nu),
        Ku=new(Bsz, H, nu, nx), ku=new(Bsz, H, nu),
        P=new(Bsz, H + 1, nx, nx), p=new(Bsz, H + 1, nx), mu=new(Bsz, H + 1, nx),
    )
    stream = torch.cuda.current_stream(A.device).cuda_stream if A.is_cuda else 0
    return ins, outs, stream, (Bsz, H, nx, nu)


def riccati_solve(A, B, b, Q, q, R, r, S, gamma=0.0):
    """Typical batched Riccati recursion for an unconstrained LQR (Cholesky on R').

    Shapes (batch B, horizon H): A[B,H,nx,nx] B[B,H,nx,nu] b[B,H,nx] Q[B,H+1,nx,nx]
    q[B,H+1,nx] R[B,H,nu,nu] r[B,H,nu] S[B,H,nu,nx].

    Returns dict with dx[B,H+1,nx] du Ku ku P p mu.
    """
    ins, outs, stream, _ = _prepare(A, B, b, Q, q, R, r, S, {})
    _diffsqp.riccati(ins, outs, gamma, stream)
    return outs


def riccati_solve_eq(A, B, b, Q, q, R, r, S, C, D, d, gamma=0.0, eps=1e-8):
    """Batched Riccati recursion with stage equality constraints C dx + D du + d = 0.

    Same inputs as `riccati_solve` plus C[B,H,nc,nx] D[B,H,nc,nu] d[B,H,nc] with
    1 <= nc <= nu. Solves the extended KKT system [R' D^T; D -eps I] (LU) per stage.

    Returns the `riccati_solve` outputs plus Knu[B,H,nc,nx] knu[B,H,nc] nu[B,H,nc].
    """
    ins, outs, stream, (Bsz, H, nx, nu) = _prepare(A, B, b, Q, q, R, r, S, dict(C=C, D=D, d=d))
    nc = C.shape[2]
    outs.update(Knu=A.new_empty(Bsz, H, nc, nx), knu=A.new_empty(Bsz, H, nc), nu=A.new_empty(Bsz, H, nc))
    _diffsqp.riccati_eq(ins, outs, gamma, eps, stream)
    return outs
