"""bsqp: batched SQP optimal control (Riccati/LQR and ADMM kernels).

The API follows the C++ one (include/bsqp/*.h); see bsqp.solve.
"""

from . import _bsqp
from ._bsqp import AdmmParameters
from ._bsqp import AdmmProblem
from ._bsqp import AdmmStatus
from ._bsqp import LqrMode
from ._bsqp import RhoStrategy
from ._bsqp import Riccati
from .solve import AdmmBatched
from .solve import MakeAdmmProblem
from .solve import MakeRiccati
from .solve import RiccatiBackwardBatched
from .solve import RiccatiForwardBatched

has_cuda: bool = _bsqp.has_cuda

__all__ = [
    "AdmmBatched",
    "AdmmParameters",
    "AdmmProblem",
    "AdmmStatus",
    "LqrMode",
    "MakeAdmmProblem",
    "MakeRiccati",
    "RhoStrategy",
    "Riccati",
    "RiccatiBackwardBatched",
    "RiccatiForwardBatched",
    "has_cuda",
]
