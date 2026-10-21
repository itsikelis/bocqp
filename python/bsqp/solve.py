"""Solver entry points: pick the CPU or CUDA kernel from the tensor device."""

from __future__ import annotations

import dataclasses

import torch

from . import _bsqp
from .types import AdmmParameters
from .types import AdmmSolution
from .types import LqrParameters
from .types import LqrProblem
from .types import LqrSolution
from .types import QpProblem

_FLOAT_DTYPES = (torch.float32, torch.float64)


def riccati(
    problem: LqrProblem,
    params: LqrParameters | None = None,
    solution: LqrSolution | None = None,
) -> LqrSolution:
    """Batched Riccati recursion (bsqp::Riccati{,Eq}{Cpu,Cuda}).

    Without C, D, d this is the typical recursion (Cholesky on R'); with them
    it solves the extended KKT system [R' D^T; D -eps I] (LU) at every stage.

    Args:
        problem: The LQR; a QpProblem is accepted and its inequalities are
            ignored.
        params: Regularization; defaults to LqrParameters().
        solution: Optional output buffers, written in place; allocated when
            None.

    Returns:
        The solution (`solution` itself when given).
    """
    params = LqrParameters() if params is None else params
    problem = _prepare_problem(problem)
    if solution is None:
        solution = LqrSolution.empty(problem)
    _check_solution(problem, solution)
    _run("riccati", params, problem, solution)
    return solution


def admm(
    problem: QpProblem,
    params: AdmmParameters | None = None,
    solution: AdmmSolution | None = None,
) -> AdmmSolution:
    """Batched ADMM for the inequality-constrained LQR (bsqp::Admm{,Eq}{Cpu,Cuda}).

    With C, D, d the inner LQR uses the equality-constrained recursion.

    Args:
        problem: The QP (AdmmProblem or QpProblem).
        params: ADMM parameters; defaults to AdmmParameters().
        solution: Optional warm start (e.g. a previous result), updated in
            place; a cold start (AdmmSolution.zeros) when None.

    Returns:
        The solution (`solution` itself when given).
    """
    params = AdmmParameters() if params is None else params
    if not isinstance(problem, QpProblem):
        raise TypeError(f"admm needs a QpProblem, got {type(problem).__name__}")
    problem = _prepare_problem(problem)
    if solution is None:
        solution = AdmmSolution.zeros(problem)
    _check_solution(problem, solution)
    _run("admm", params, problem, solution)
    return solution


def _tensors(obj):
    """(name, tensor) for every tensor field of a dataclass."""
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if value is not None:
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"'{f.name}' must be a torch.Tensor")
            yield f.name, value


def _prepare_problem(problem: LqrProblem) -> LqrProblem:
    """Validates dtype / device and returns detached contiguous inputs."""
    eq = [problem.C is None, problem.D is None, problem.d is None]
    if any(eq) and not all(eq):
        raise ValueError("pass all of C, D, d or none of them")
    dtype, device = problem.dtype, problem.device
    if dtype not in _FLOAT_DTYPES:
        raise TypeError(
            f"problem dtype must be float32 or float64, got {dtype}"
        )
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device {device}")
    inputs = {}
    for name, t in _tensors(problem):
        if t.dtype != dtype or t.device != device:
            raise ValueError(
                f"'{name}' is {t.dtype} on {t.device}, expected {dtype} on "
                f"{device} (from 'A')"
            )
        # DLPack refuses tensors that require grad.
        inputs[name] = t.detach().contiguous()
    return dataclasses.replace(problem, **inputs)


def _check_solution(problem: LqrProblem, solution) -> None:
    """Solution buffers are written in place, so they are not converted."""
    for name, t in _tensors(solution):
        if t.device != problem.device:
            raise ValueError(
                f"solution '{name}' is on {t.device}, expected {problem.device}"
            )
        if t.is_floating_point() and t.dtype != problem.dtype:
            raise ValueError(
                f"solution '{name}' is {t.dtype}, expected {problem.dtype}"
            )
        if not t.is_contiguous():
            raise ValueError(f"solution '{name}' must be contiguous")
        if t.requires_grad:
            raise ValueError(f"solution '{name}' must not require grad")


def _run(solver: str, params, problem: LqrProblem, solution) -> None:
    device = problem.device
    name = f"{solver}{'_eq' if problem.has_eq else ''}_{device.type}"
    kernel = getattr(_bsqp, name)
    if device.type == "cpu":
        kernel(params, problem, solution)
        return
    # Run on the tensors' GPU, ordered with the surrounding torch work.
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        kernel(params, problem, solution, stream)
