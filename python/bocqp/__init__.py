"""bocqp: batched optimal control QP solver (Riccati/LQR, ADMM and IPM).

The API follows the C++ one (include/bocqp/*.h); see bocqp.solve.
"""

from . import _bocqp
from ._bocqp import AdmmParameters
from ._bocqp import AdmmProblem
from ._bocqp import AdmmStatus
from ._bocqp import IpmParameters
from ._bocqp import IpmProblem
from ._bocqp import IpmStatus
from ._bocqp import IpmWarmStart
from ._bocqp import RhoStrategy
from ._bocqp import Riccati
from ._bocqp import RiccatiStatus
from .solve import AdmmBatched
from .solve import IpmBatched
from .solve import MakeAdmmProblem
from .solve import MakeIpmProblem
from .solve import MakeRiccati
from .solve import RiccatiFactorizeBatched
from .solve import RiccatiSolveBatched

has_cuda: bool = _bocqp.has_cuda

__all__ = [
    "AdmmBatched",
    "AdmmParameters",
    "AdmmProblem",
    "AdmmStatus",
    "IpmBatched",
    "IpmParameters",
    "IpmProblem",
    "IpmStatus",
    "IpmWarmStart",
    "MakeAdmmProblem",
    "MakeIpmProblem",
    "MakeRiccati",
    "RhoStrategy",
    "Riccati",
    "RiccatiFactorizeBatched",
    "RiccatiSolveBatched",
    "RiccatiStatus",
    "has_cuda",
]
