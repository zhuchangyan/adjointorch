"""Backend-independent finite-difference gradient checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np


@dataclass
class DirectionalCheck:
    label: str
    finite_difference: float
    adjoint: float

    @property
    def relative_error(self) -> float:
        denom = max(abs(self.finite_difference), abs(self.adjoint), 1e-300)
        return abs(self.finite_difference - self.adjoint) / denom

    def __str__(self):
        return (f"{self.label:>12s}: FD = {self.finite_difference:+.6e}   "
                f"adjoint = {self.adjoint:+.6e}   rel. err = {self.relative_error:.2%}")


def directional_check(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    grad: np.ndarray,
    directions: Iterable[tuple[str, np.ndarray]],
    h: float,
    bounds: tuple[float, float] | None = None,
) -> list[DirectionalCheck]:
    """Compare ``grad . v`` with the central difference ``(f(x0+hv) - f(x0-hv)) / 2h``.

    Directional derivatives are used instead of per-parameter ones because
    a single pixel changes an FDTD objective by less than the solver noise,
    while a whole-design direction gives a clean signal for 2 simulations.
    """
    results = []
    for label, v in directions:
        v = np.asarray(v, dtype=float)
        v = v / np.max(np.abs(v))
        xp, xm = x0 + h * v, x0 - h * v
        if bounds is not None:
            lo, hi = bounds
            if np.any(xp < lo) or np.any(xp > hi) or np.any(xm < lo) or np.any(xm > hi):
                raise ValueError(f"x0 +/- h*v leaves the bounds for direction {label!r}; reduce h.")
        fd = (float(np.asarray(f(xp)).item()) - float(np.asarray(f(xm)).item())) / (2 * h)
        results.append(DirectionalCheck(label, float(fd), float(np.dot(grad, v))))
    return results
