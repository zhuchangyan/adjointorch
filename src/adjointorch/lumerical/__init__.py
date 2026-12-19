"""Lumerical FDTD / lumopt backend.

Importing this package locates the Lumerical Python API (set
``LUMERICAL_API_PATH`` if it is not in a standard location) and applies the
lumopt compatibility patches.
"""

from .api import setup_lumerical_api

setup_lumerical_api()

from .patches import apply_lumopt_patches  # noqa: E402

apply_lumopt_patches()

from .builder import build_optimization, check_gradient  # noqa: E402
from .fom import TransmissionMatrixFOM, measure_transmission_matrix  # noqa: E402
from .gpu import check_global_gpu_mode, configure_engine, enable_gpu  # noqa: E402
from .optimizer import NullPlotter, ScipyOptimizer  # noqa: E402

__all__ = [
    "NullPlotter",
    "ScipyOptimizer",
    "TransmissionMatrixFOM",
    "apply_lumopt_patches",
    "build_optimization",
    "check_global_gpu_mode",
    "check_gradient",
    "configure_engine",
    "enable_gpu",
    "measure_transmission_matrix",
    "setup_lumerical_api",
]
