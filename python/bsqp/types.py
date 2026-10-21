"""Dataclasses mirroring the C++ structs (include/bsqp/*.h).

Field names match the C++ members. Every tensor is batch-major and row-major;
`horizon` H is the number of control stages k = 0..H-1, the states live on
k = 0..H and stage H is the terminal stage. All float tensors of a problem and
its solution share one dtype (float32 or float64) and one device (cpu or
cuda), which select the C++ instantiation and backend.
"""

from __future__ import annotations

import dataclasses
import enum

import torch


class QpStatus(enum.IntEnum):
    """Per-item `status` of a QP solve (bsqp::QpStatus)."""

    RUNNING = 0
    SOLVED = 1
    MAX_ITER = 2
    FAILED = 3


class LqrMode(enum.IntEnum):
    """How the inner LQR is solved at each QP iteration (bsqp::LqrMode).

    FULL runs the complete Riccati recursion; CACHED factorizes only when the
    augmented quadratic cost changes (for ADMM, when rho changes), otherwise
    it only recomputes the linear terms with the stored stage factors.
    """

    FULL = 0
    CACHED = 1


class RhoStrategy(enum.IntEnum):
    """ADMM penalty adaptation (bsqp::RhoStrategy)."""

    FIXED = 0
    RESIDUAL_BALANCING = 1
    OSQP = 2


# ---- LQR


@dataclasses.dataclass(kw_only=True)
class LqrParameters:
    """Regularization of the Riccati recursion (bsqp::LqrParameters).

    Attributes:
        gamma: Tikhonov regularization on R'.
        eps: Dual regularization of the extended KKT system (equality
            constrained recursion only).
    """

    gamma: float = 0.0
    eps: float = 0.0


@dataclasses.dataclass(kw_only=True, eq=False)
class LqrProblem:
    """Batched LQR, optionally with stage equalities (bsqp::LqrProblem).

    Attributes:
        A: Dynamics state matrices, [n_batch, H, n_x, n_x].
        B: Dynamics control matrices, [n_batch, H, n_x, n_u].
        b: Dynamics offsets, [n_batch, H, n_x].
        Q: State cost Hessians, [n_batch, H+1, n_x, n_x].
        q: State cost gradients, [n_batch, H+1, n_x].
        R: Control cost Hessians, [n_batch, H, n_u, n_u].
        r: Control cost gradients, [n_batch, H, n_u].
        S: Cross cost terms, [n_batch, H, n_u, n_x].
        C: Optional stage equalities C dx + D du + d = 0, [n_batch, H, n_h,
            n_x] with 1 <= n_h <= n_u. Give all of C, D, d or none.
        D: [n_batch, H, n_h, n_u].
        d: [n_batch, H, n_h].
    """

    A: torch.Tensor
    B: torch.Tensor
    b: torch.Tensor
    Q: torch.Tensor
    q: torch.Tensor
    R: torch.Tensor
    r: torch.Tensor
    S: torch.Tensor
    C: torch.Tensor | None = None
    D: torch.Tensor | None = None
    d: torch.Tensor | None = None

    @property
    def n_batch(self) -> int:
        """Number of batch items."""
        return self.Q.shape[0]

    @property
    def horizon(self) -> int:
        """Number of control stages H."""
        return self.Q.shape[1] - 1

    @property
    def n_x(self) -> int:
        """State dimension."""
        return self.Q.shape[2]

    @property
    def n_u(self) -> int:
        """Control dimension."""
        return self.R.shape[2]

    @property
    def n_h(self) -> int:
        """Equality rows per stage (0 without C, D, d)."""
        return 0 if self.C is None else self.C.shape[2]

    @property
    def has_eq(self) -> bool:
        """Whether the stage equalities C, D, d are given."""
        return self.C is not None

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of the problem tensors."""
        return self.A.dtype

    @property
    def device(self) -> torch.device:
        """Device of the problem tensors."""
        return self.A.device


@dataclasses.dataclass(kw_only=True, eq=False)
class LqrSolution:
    """Output of the Riccati recursion (bsqp::LqrSolution).

    Attributes:
        dx: States, [n_batch, H+1, n_x].
        du: Controls, [n_batch, H, n_u].
        Ku: Feedback gains, [n_batch, H, n_u, n_x].
        ku: Feedforward terms, [n_batch, H, n_u].
        P: Value function Hessians, [n_batch, H+1, n_x, n_x].
        p: Value function gradients, [n_batch, H+1, n_x].
        mu: Dynamics multipliers, [n_batch, H+1, n_x].
        Knu: Equality multiplier gains, [n_batch, H, n_h, n_x] (with C, D, d).
        knu: Equality multiplier offsets, [n_batch, H, n_h] (with C, D, d).
        nu: Equality multipliers, [n_batch, H, n_h] (with C, D, d).
    """

    dx: torch.Tensor
    du: torch.Tensor
    Ku: torch.Tensor
    ku: torch.Tensor
    P: torch.Tensor
    p: torch.Tensor
    mu: torch.Tensor
    Knu: torch.Tensor | None = None
    knu: torch.Tensor | None = None
    nu: torch.Tensor | None = None

    @classmethod
    def empty(cls, problem: LqrProblem) -> LqrSolution:
        """Uninitialized buffers matching `problem` (all are written)."""
        nb, H, nx, nu = _dims(problem)

        def new(*shape):
            return problem.A.new_empty(shape)

        eq = {}
        if problem.has_eq:
            nh = problem.n_h
            eq = dict(
                Knu=new(nb, H, nh, nx), knu=new(nb, H, nh), nu=new(nb, H, nh)
            )
        return cls(
            dx=new(nb, H + 1, nx),
            du=new(nb, H, nu),
            Ku=new(nb, H, nu, nx),
            ku=new(nb, H, nu),
            P=new(nb, H + 1, nx, nx),
            p=new(nb, H + 1, nx),
            mu=new(nb, H + 1, nx),
            **eq,
        )


# ---- QP / ADMM


@dataclasses.dataclass(kw_only=True)
class QpParameters:
    """Parameters common to every QP method (bsqp::QpParameters).

    Attributes:
        lqr: Regularization of the inner LQR solves.
        lqr_mode: How the inner LQR is solved at each iteration.
        eps_abs: Absolute stopping tolerance.
        eps_rel: Relative stopping tolerance.
        max_iter: Maximum number of iterations.
        active_tol: |ineq_mult| above which a row at its bound is reported
            active.
    """

    lqr: LqrParameters = dataclasses.field(default_factory=LqrParameters)
    lqr_mode: LqrMode = LqrMode.CACHED
    eps_abs: float = 1e-4
    eps_rel: float = 1e-4
    max_iter: int = 4000
    active_tol: float = 1e-8


@dataclasses.dataclass(kw_only=True)
class AdmmParameters(QpParameters):
    """ADMM parameters (bsqp::AdmmParameters).

    Attributes:
        rho0: Initial rho_bar when not warm-started (rho_bar <= 0 on entry).
        rho_min: Lower bound on rho_bar; also the weight of rows with no
            finite bound.
        rho_max: Upper bound on rho_bar.
        sigma: Proximal weight.
        alpha: Relaxation parameter, in (0, 2).
        check_every: Residual / convergence check period.
        rho_update_every: Rho adaptation period (ignored for FIXED).
        rho_strategy: Rho adaptation strategy.
        rb_mu: Residual balancing: rescale when one residual exceeds rb_mu x
            the other.
        rb_tau: Residual balancing: rescaling factor.
        osqp_thr: OSQP: only apply a rho change outside [1/osqp_thr,
            osqp_thr].
        row_scaling: Rows with lb == ub get rho_bar * rho_eq_scale, rows
            without finite bounds rho_min.
        rho_eq_scale: Rho multiplier of the equality rows.
    """

    rho0: float = 0.1
    rho_min: float = 1e-6
    rho_max: float = 1e6
    sigma: float = 1e-6
    alpha: float = 1.6
    check_every: int = 10
    rho_update_every: int = 25
    rho_strategy: RhoStrategy = RhoStrategy.OSQP
    rb_mu: float = 10.0
    rb_tau: float = 2.0
    osqp_thr: float = 5.0
    row_scaling: bool = True
    rho_eq_scale: float = 1e3


@dataclasses.dataclass(kw_only=True, eq=False)
class QpProblem(LqrProblem):
    """LQR with stage inequalities lb <= M dx + N du + n <= ub (bsqp::QpProblem).

    The terminal stage has no control, so only M is used there. Infinite
    bounds are allowed.

    Attributes:
        M: Inequality state matrices, [n_batch, H+1, n_c, n_x].
        N: Inequality control matrices, [n_batch, H, n_c, n_u].
        n: Inequality offsets, [n_batch, H+1, n_c].
        lb: Lower bounds, [n_batch, H+1, n_c].
        ub: Upper bounds, [n_batch, H+1, n_c].
    """

    M: torch.Tensor
    N: torch.Tensor
    n: torch.Tensor
    lb: torch.Tensor
    ub: torch.Tensor

    @property
    def n_c(self) -> int:
        """Inequality rows per stage."""
        return self.M.shape[2]


@dataclasses.dataclass(kw_only=True, eq=False)
class AdmmProblem(QpProblem):
    """ADMM has no problem data of its own (bsqp::AdmmProblem)."""


@dataclasses.dataclass(kw_only=True, eq=False)
class QpSolution:
    """Primal-dual result of the QP (bsqp::QpSolution).

    dx, du, mu, nu and ineq_mult are also read on entry (warm start).

    Attributes:
        dx: States, [n_batch, H+1, n_x].
        du: Controls, [n_batch, H, n_u].
        mu: Dynamics multipliers, [n_batch, H+1, n_x].
        ineq_mult: Signed inequality multipliers (> 0 pushes on ub, < 0 on
            lb), [n_batch, H+1, n_c].
        active: int8, +1 upper-active, -1 lower-active, 0 inactive,
            [n_batch, H+1, n_c].
        iters: int32, iterations performed, [n_batch].
        status: int32 QpStatus, [n_batch].
        r_prim: Last primal residual (inf-norm), [n_batch].
        r_dual: Last dual residual (inf-norm), [n_batch].
        nu: Equality multipliers, [n_batch, H, n_h] (with C, D, d).
    """

    dx: torch.Tensor
    du: torch.Tensor
    mu: torch.Tensor
    ineq_mult: torch.Tensor
    active: torch.Tensor
    iters: torch.Tensor
    status: torch.Tensor
    r_prim: torch.Tensor
    r_dual: torch.Tensor
    nu: torch.Tensor | None = None


@dataclasses.dataclass(kw_only=True, eq=False)
class AdmmSolution(QpSolution):
    """QP solution plus the ADMM state, in/out (bsqp::AdmmSolution).

    Attributes:
        z: Slack in the shifted space lb - n <= z <= ub - n, [n_batch, H+1,
            n_c].
        rho: Per-row penalty (output), [n_batch, H+1, n_c].
        rho_bar: Scalar penalty, [n_batch]; <= 0 on entry means "use
            params.rho0".
    """

    z: torch.Tensor
    rho: torch.Tensor
    rho_bar: torch.Tensor

    @classmethod
    def zeros(cls, problem: QpProblem) -> AdmmSolution:
        """Cold start matching `problem`."""
        nb, H, nx, nu = _dims(problem)
        nc = problem.n_c

        def new(*shape, dtype=None):
            return problem.A.new_zeros(shape, dtype=dtype)

        return cls(
            dx=new(nb, H + 1, nx),
            du=new(nb, H, nu),
            mu=new(nb, H + 1, nx),
            nu=new(nb, H, problem.n_h) if problem.has_eq else None,
            ineq_mult=new(nb, H + 1, nc),
            active=new(nb, H + 1, nc, dtype=torch.int8),
            iters=new(nb, dtype=torch.int32),
            status=new(nb, dtype=torch.int32),
            r_prim=new(nb),
            r_dual=new(nb),
            z=new(nb, H + 1, nc),
            rho=new(nb, H + 1, nc),
            rho_bar=new(nb),
        )


def _dims(problem: LqrProblem) -> tuple[int, int, int, int]:
    return problem.n_batch, problem.horizon, problem.n_x, problem.n_u
