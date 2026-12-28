"""The bocqp API, as in the C++ examples: build once, then solve in a loop.

MakeRiccati / MakeAdmmProblem / MakeIpmProblem allocate every array of the
problem, its solution and the solver state once, on the CPU or a CUDA device, in float32 or float64.
Each array is an attribute of the returned object: a torch tensor viewing the
C++ memory, filled in place (``prob.A[...] = A``, ``prob.b[:, 0] = x``). RiccatiFactorizeBatched, RiccatiSolveBatched,
AdmmBatched and IpmBatched run on those arrays and allocate nothing, so they can be called in
an MPC loop. The memory is freed when the object and all of its tensors are
gone.
"""

from __future__ import annotations

import torch

from . import _bocqp

_DTYPES = {torch.float32: True, torch.float64: False}


def _target(dtype: torch.dtype, device) -> tuple[bool, bool, int]:
    """(float32, cuda, device index) for a factory."""
    if dtype not in _DTYPES:
        raise TypeError(f"dtype must be float32 or float64, got {dtype}")
    device = torch.device(device)
    if device.type == "cpu":
        return _DTYPES[dtype], False, 0
    if device.type != "cuda":
        raise ValueError(f"unsupported device {device}")
    if not _bocqp.has_cuda:
        raise RuntimeError("bocqp was built without CUDA support")
    index = (
        torch.cuda.current_device() if device.index is None else device.index
    )
    return _DTYPES[dtype], True, index


def _stream(obj, stream: int | None) -> int:
    """The cudaStream_t to run on: `stream`, else torch's current stream."""
    if not obj.is_cuda:
        return 0
    if stream is not None:
        return stream
    return torch.cuda.current_stream(obj.device_index).cuda_stream


def MakeRiccati(  # noqa: N802
    n_batch: int,
    horizon: int,
    n_x: int,
    n_u: int,
    n_h: int = 0,
    n_h_K: int = 0,  # noqa: N803
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> _bocqp.Riccati:
    """Allocates a zero-initialized batched LQR (MakeRiccatiCpu / Cuda).

    n_h > 0 adds the stage equalities C x + D u + d = 0, where D may have zero
    rows, and n_h_K > 0 the terminal equalities C_K x + d_K = 0.
    gamma and rank_tol are attributes of the result.
    """
    f32, cuda, index = _target(dtype, device)
    return _bocqp.make_riccati(
        n_batch, horizon, n_x, n_u, n_h, n_h_K, f32, cuda, index
    )


def MakeAdmmProblem(  # noqa: N802
    n_batch: int,
    horizon: int,
    n_x: int,
    n_u: int,
    n_c: int,
    n_h: int = 0,
    n_h_K: int = 0,  # noqa: N803
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> _bocqp.AdmmProblem:
    """Allocates a zero-initialized batched ADMM problem (MakeAdmmCpu / Cuda).

    n_h > 0 adds the stage equalities, n_h_K > 0 the terminal ones (see
    MakeRiccati). The zeros are a cold start: x, u, mu, nu, nu_K, ksi and z are read on entry
    as the warm start, and rho_bar <= 0 means "start from params.rho_init".
    """
    f32, cuda, index = _target(dtype, device)
    return _bocqp.make_admm_problem(
        n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K, f32, cuda, index
    )


def MakeIpmProblem(  # noqa: N802
    n_batch: int,
    horizon: int,
    n_x: int,
    n_u: int,
    n_c: int,
    n_h: int = 0,
    n_h_K: int = 0,  # noqa: N803
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> _bocqp.IpmProblem:
    """Allocates a zero-initialized batched IPM problem (MakeIpmCpu / Cuda).

    The problem fields are those of MakeAdmmProblem, but every inequality needs
    lb < ub: write a row with lb == ub as an equality. The solution fields are
    only read on entry with params.warm_start.
    """
    f32, cuda, index = _target(dtype, device)
    return _bocqp.make_ipm_problem(
        n_batch, horizon, n_x, n_u, n_c, n_h, n_h_K, f32, cuda, index
    )


def RiccatiFactorizeBatched(  # noqa: N802
    r: _bocqp.Riccati, stream: int | None = None
) -> None:
    """Factorizes the matrices of the problem (RiccatiFactorizeBatch).

    Writes r.status (RiccatiStatus). One factorization serves any number of
    RiccatiSolveBatched calls with other vectors b, q, r, d, d_K.

    On CUDA it runs asynchronously on `stream` (a cudaStream_t), by default
    torch's current stream of the object's device.
    """
    _bocqp.riccati_factorize_batch(r, _stream(r, stream))


def RiccatiSolveBatched(  # noqa: N802
    r: _bocqp.Riccati, stream: int | None = None
) -> None:
    """Solves with the last factorization: writes x, u, mu (nu, nu_K), status.

    Same stream rules as RiccatiFactorizeBatched.
    """
    _bocqp.riccati_solve_batch(r, _stream(r, stream))


def AdmmBatched(  # noqa: N802
    params: _bocqp.AdmmParameters,
    prob: _bocqp.AdmmProblem,
    stream: int | None = None,
) -> None:
    """Batched ADMM on `prob` in place (Admm).

    Same stream rules as RiccatiFactorizeBatched.
    """
    _bocqp.admm_batch(params, prob, _stream(prob, stream))


def IpmBatched(  # noqa: N802
    params: _bocqp.IpmParameters,
    prob: _bocqp.IpmProblem,
    stream: int | None = None,
) -> None:
    """Batched interior-point method on `prob` in place (Ipm).

    params.abs_tol and params.delta are None by default, which means the C++
    default for the dtype of `prob`. Same stream rules as
    RiccatiFactorizeBatched.
    """
    _bocqp.ipm_batch(params, prob, _stream(prob, stream))
