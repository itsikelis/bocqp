"""bsqp: batched SQP optimal control (Riccati/LQR and ADMM kernels).

The C++ structs are mirrored by dataclasses holding torch tensors; `riccati`
and `admm` run on the CPU (Eigen + OpenMP) or the GPU (CUDA) depending on the
tensor device, in float32 or float64 depending on the tensor dtype.
"""

from . import _bsqp
from .solve import admm
from .solve import riccati
from .types import AdmmParameters
from .types import AdmmProblem
from .types import AdmmSolution
from .types import LqrMode
from .types import LqrParameters
from .types import LqrProblem
from .types import LqrSolution
from .types import QpParameters
from .types import QpProblem
from .types import QpSolution
from .types import QpStatus
from .types import RhoStrategy

has_cuda: bool = _bsqp.has_cuda

__all__ = [
    "AdmmParameters",
    "AdmmProblem",
    "AdmmSolution",
    "LqrMode",
    "LqrParameters",
    "LqrProblem",
    "LqrSolution",
    "QpParameters",
    "QpProblem",
    "QpSolution",
    "QpStatus",
    "RhoStrategy",
    "admm",
    "has_cuda",
    "riccati",
]
