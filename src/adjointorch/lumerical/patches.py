"""Compatibility and memory patches for lumopt (2024 R1) with current NumPy/SciPy."""

from __future__ import annotations

import numpy as np


def apply_lumopt_patches(memory_efficient_interpolation: bool = True) -> list[str]:
    """Apply the patches and return their names.

    * ``np.trapz`` alias for NumPy >= 2 (lumopt calls ``np.trapz``).
    * ``scipy.misc.derivative`` shim for SciPy >= 1.12 (removed upstream).
    * ``memory_efficient_interpolation``: lumopt's ``wrapped_GridInterpolator``
      copies every field component (``values.copy().squeeze()``). For a 3D
      design region with several adjoint ports this costs tens of GB (about
      47 GB for a 14 x 14 um, 6-port device) and can crash the run. A view
      gives identical results.
    """
    applied = []
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid
        applied.append("numpy.trapz")

    import scipy.misc
    if not hasattr(scipy.misc, "derivative"):
        def derivative(func, x0, dx=1.0, n=1, args=(), order=3):
            if n != 1:
                raise NotImplementedError("shim only implements first derivatives")
            return (func(x0 + dx, *args) - func(x0 - dx, *args)) / (2.0 * dx)
        scipy.misc.derivative = derivative
        applied.append("scipy.misc.derivative")

    if memory_efficient_interpolation:
        _patch_grid_interpolator()
        applied.append("lumopt wrapped_GridInterpolator (no copy)")
    return applied


def _patch_grid_interpolator():
    from scipy.interpolate import RegularGridInterpolator
    import lumopt.utilities.scipy_wrappers as scipy_wrappers
    import lumopt.utilities.fields as fields_module

    def wrapped_GridInterpolator(points, values, method="linear", bounds_error=True, fill_value=float("nan")):
        dim_1_inputs = [array.size == 1 for array in points]
        newpoints = [array for array in points if array.size > 1]
        newvalues = values.squeeze()  # view, not copy

        if not newpoints:
            return lambda point: newvalues

        interpolator = RegularGridInterpolator(points=tuple(newpoints), values=newvalues, method=method,
                                               bounds_error=bounds_error, fill_value=fill_value)

        def wrapped_interpolator(pts):
            try:
                reduced = []
                for point in pts:
                    reduced.append(tuple(
                        (x[0] if isinstance(x, (np.ndarray, list)) else x)
                        for x, single in zip(point, dim_1_inputs) if not single))
                return interpolator(np.array(reduced))
            except Exception:
                reduced = [(x if isinstance(x, (np.ndarray, list)) else np.array([x]))
                           for x, single in zip(pts, dim_1_inputs) if not single]
                return interpolator(tuple(reduced))

        return wrapped_interpolator

    scipy_wrappers.wrapped_GridInterpolator = wrapped_GridInterpolator
    fields_module.wrapped_GridInterpolator = wrapped_GridInterpolator
