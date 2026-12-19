"""CPU/GPU engine selection for Lumerical FDTD and checks for the usual pitfalls.

Verified with Lumerical 2024 R1 (v241) on an NVIDIA RTX 5090:

* the GPU engine needs BOTH ``setresource("FDTD", "GPU", true)`` and the FDTD
  object's ``express mode``; either one alone fails with an error in the
  simulation log;
* ``express mode`` with a multi-process MPI CPU engine hangs, so GPU runs use
  one process (``-t 1``, the default for the GPU engine);
* ``setresource`` is persistent: it is written to the global
  ``FDTD Solutions.ini`` (``FDTD\\GPU-mode=true``). Every later simulation,
  including 2D ones that cannot run on the GPU, then fails silently with
  status 0 ("GPU simulation cannot run without FDTD property 'express mode'").
  Always select the engine explicitly in the base script with
  :func:`configure_engine`;
* the GPU engine supports 3D simulations only, and is slower than the CPU for
  simulations a few microns across.
"""

from __future__ import annotations

import os
import re
import warnings

_MARK = "# --- engine selection (adjointorch) ---"
_GPU_COMMANDS = f'\n{_MARK}\nsetresource("FDTD", "GPU", true);\nset(\'express mode\', 1);\n'
_CPU_COMMANDS = f'\n{_MARK}\nsetresource("FDTD", "GPU", false);\n'


def configure_engine(script: str, gpu: bool, anchor: str = "addfdtd;") -> str:
    """Return ``script`` with an explicit CPU or GPU engine selection after ``anchor``.

    ``anchor`` must be the command that creates the FDTD region, so that the
    following ``set`` acts on it. Only the Lumerical 2024 R1 API is
    implemented; later releases changed the GPU API and removed express mode.
    """
    if _MARK in script:
        raise ValueError("engine already configured in this script.")
    if anchor not in script:
        raise ValueError(f"anchor {anchor!r} not found in the base script.")
    return script.replace(anchor, anchor + (_GPU_COMMANDS if gpu else _CPU_COMMANDS), 1)


def enable_gpu(script: str, anchor: str = "addfdtd;") -> str:
    """Shorthand for ``configure_engine(script, gpu=True)``."""
    return configure_engine(script, True, anchor)


def check_global_gpu_mode(ini_path: str | None = None) -> bool:
    """Warn and return True if the global Lumerical config forces the GPU engine."""
    if ini_path is None:
        appdata = os.environ.get("APPDATA")
        if not appdata:
            return False
        ini_path = os.path.join(appdata, "Lumerical", "FDTD Solutions.ini")
    if not os.path.isfile(ini_path):
        return False
    with open(ini_path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    forced = re.search(r"^\s*(?:FDTD\\)?GPU-mode\s*=\s*true\s*$", text, flags=re.I | re.M) is not None
    if forced:
        warnings.warn(f"{ini_path} has GPU-mode=true: simulations whose script does not select the "
                      "engine will run on the GPU engine (and fail if they are 2D or lack express mode). "
                      "Use configure_engine(script, gpu=...) or build_optimization(..., gpu=...).")
    return forced
