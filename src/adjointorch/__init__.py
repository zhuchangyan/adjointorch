"""adjointorch: use any PyTorch loss as the figure of merit of adjoint FDTD optimization.

Backend-independent pieces live at the top level; the Lumerical/lumopt backend
is in :mod:`adjointorch.lumerical` (imported separately because it needs a
Lumerical installation).
"""

from .context import TorchFOMContext
from .gradcheck import DirectionalCheck, directional_check
from .joint import JointTrainer
from .ports import Port

__version__ = "0.1.0"

__all__ = [
    "DirectionalCheck",
    "JointTrainer",
    "Port",
    "TorchFOMContext",
    "directional_check",
    "__version__",
]
