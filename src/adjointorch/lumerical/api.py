"""Locate the Lumerical Python API (lumapi + lumopt) and make it importable."""

from __future__ import annotations

import glob
import os
import sys
from typing import Optional

_CANDIDATE_GLOBS = [
    r"C:\Program Files\Lumerical\v*\api\python",
    r"C:\Program Files\Ansys Inc\v*\Lumerical\api\python",
    "/opt/lumerical/v*/api/python",
    "/opt/ansys_inc/v*/Lumerical/api/python",
    "/Applications/Lumerical v*.app/Contents/API/Python",
]


def find_api_path(explicit: Optional[str] = None) -> Optional[str]:
    """Return the ``api/python`` directory to use.

    Order: ``explicit`` argument, ``$LUMERICAL_API_PATH``, newest standard install.
    """
    for path in (explicit, os.environ.get("LUMERICAL_API_PATH")):
        if path:
            if not os.path.isfile(os.path.join(path, "lumapi.py")):
                raise FileNotFoundError(f"lumapi.py not found in {path!r}.")
            return path
    found = []
    for pattern in _CANDIDATE_GLOBS:
        found.extend(p for p in glob.glob(pattern) if os.path.isfile(os.path.join(p, "lumapi.py")))
    return sorted(found)[-1] if found else None


def setup_lumerical_api(api_path: Optional[str] = None) -> str:
    """Put lumapi/lumopt on ``sys.path`` and Lumerical's ``bin`` on ``PATH``."""
    path = find_api_path(api_path)
    if path is None:
        raise ImportError(
            "Could not find the Lumerical Python API. Set LUMERICAL_API_PATH to the "
            "'api/python' folder of your installation (the one containing lumapi.py)."
        )
    if path not in sys.path:
        sys.path.append(path)
    bin_dir = os.path.join(os.path.dirname(os.path.dirname(path)), "bin")
    if os.path.isdir(bin_dir) and bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + bin_dir
    return path
