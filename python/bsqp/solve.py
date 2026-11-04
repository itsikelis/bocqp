"""The bsqp API, as in the C++ examples: build once, then solve in a loop.

MakeRiccati / MakeAdmmProblem allocate every array of the problem, its
solution and the solver state once, on the CPU or a CUDA device, in float32
or float64. Each array is an attribute of the returned object: a torch tensor
viewing the C++ memory, filled in place (``prob.A[...] = A``,
``prob.b[:, 0] = x``). RiccatiBackwardBatched, RiccatiForwardBatched and
AdmmBatched run on those arrays and allocate nothing, so they can be called in
an MPC loop. The memory is freed when the object and all of its tensors are
gone.
"""

from __future__ import annotations

import torch

from . import _bsqp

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
    if not _bsqp.has_cuda:
        raise RuntimeError("bsqp was built without CUDA support")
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
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> _bsqp.Riccati:
    """Allocates a zero-initialized batched LQR (MakeRiccatiCpu / Cuda).

    n_h > 0 adds the stage equalities C dx + D du + d = 0 (n_h <= n_u).
    gamma and eps are attributes of the result.
    """
    f32, cuda, index = _target(dtype, device)
    return _bsqp.make_riccati(n_batch, horizon, n_x, n_u, n_h, f32, cuda, index)


def MakeAdmmProblem(  # noqa: N802
    n_batch: int,
    horizon: int,
    n_x: int,
    n_u: int,
    n_c: int,
    n_h: int = 0,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> _bsqp.AdmmProblem:
    """Allocates a zero-initialized batched ADMM problem (MakeAdmmCpu / Cuda).

    The zeros are a cold start: dx, du, mu, nu, ksi and z are read on entry
    as the warm start, and rho_bar <= 0 means "start from params.rho_init".
    """
    f32, cuda, index = _target(dtype, device)
    return _bsqp.make_admm_problem(
        n_batch, horizon, n_x, n_u, n_c, n_h, f32, cuda, index
    )


def RiccatiBackwardBatched(  # noqa: N802
    r: _bsqp.Riccati, stream: int | None = None
) -> None:
    """Backward pass (RiccatiBackwardBatch): writes Ku, ku, P, p (Knu, knu).

    On CUDA it runs asynchronously on `stream` (a cudaStream_t), by default
    torch's current stream of the object's device.
    """
    _bsqp.riccati_backward_batch(r, _stream(r, stream))


def RiccatiForwardBatched(  # noqa: N802
    r: _bsqp.Riccati, stream: int | None = None
) -> None:
    """Forward pass (RiccatiForwardBatch): writes dx, du, mu (nu).

    Same stream rules as RiccatiBackwardBatched.
    """
    _bsqp.riccati_forward_batch(r, _stream(r, stream))


def AdmmBatched(  # noqa: N802
    params: _bsqp.AdmmParameters,
    prob: _bsqp.AdmmProblem,
    stream: int | None = None,
) -> None:
    """Batched ADMM on `prob` in place (Admm).

    Same stream rules as RiccatiBackwardBatched.
    """
    _bsqp.admm_batch(params, prob, _stream(prob, stream))
