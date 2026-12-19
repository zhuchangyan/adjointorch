"""Mode-expansion helpers for lumopt simulations (adapted from lumopt's ModeMatch).

``sim`` is a ``lumopt.utilities.simulation.Simulation``; ``sim.fdtd`` is the
lumapi session.
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.constants

from ..ports import Port

_C = scipy.constants.speed_of_light


def cross_section_props(monitor_type: str) -> tuple[list[str], str]:
    """Geometric properties to copy from a monitor, and its normal axis."""
    props = ["x", "y", "z"]
    table = {
        "2D X-normal": (["y span", "z span"], "x"),
        "2D Y-normal": (["x span", "z span"], "y"),
        "2D Z-normal": (["x span", "y span"], "z"),
        "Linear X": (["x span"], "y"),
        "Linear Y": (["y span"], "x"),
        "Linear Z": (["z span"], ""),
    }
    if monitor_type not in table:
        raise UserWarning(f"monitor type {monitor_type!r} cannot be used for a mode expansion "
                          "(it must be 2D or linear).")
    extra, normal = table[monitor_type]
    return props + extra, normal


def check_monitor_alignment(sim, monitor: str, tol: float = 1e-9) -> None:
    """Warn if the monitor is not on a mesh line (causes small phase errors)."""
    if sim.fdtd.getnamednumber(monitor) != 1:
        raise UserWarning(f"monitor {monitor!r} not found or not unique in the base simulation.")
    monitor_type = sim.fdtd.getnamed(monitor, "monitor type")
    _, normal = cross_section_props(monitor_type)
    if not normal:
        return
    solver = "FDTD" if sim.fdtd.getnamednumber("FDTD") == 1 else "varFDTD"
    grid = sim.fdtd.getresult(solver, normal)
    pos = sim.fdtd.getnamed(monitor, normal)
    dist = float(np.min(np.abs(np.asarray(grid) - pos)))
    if dist > tol:
        warnings.warn(f"monitor {monitor!r} is {dist:.3g} m off the mesh; add a mesh override "
                      "at the monitor to avoid phase errors in the adjoint gradient.")


def _select_mode(sim, obj: str, mode, update_cmd: str) -> None:
    if isinstance(mode, int):
        sim.fdtd.setnamed(obj, "mode selection", "user select")
        sim.fdtd.select(obj)
        getattr(sim.fdtd, update_cmd)(mode)
    else:
        sim.fdtd.setnamed(obj, "mode selection", mode)
        sim.fdtd.select(obj)
        getattr(sim.fdtd, update_cmd)()


def add_mode_expansion_monitor(sim, port: Port) -> None:
    """Attach a mode-expansion monitor to ``port.monitor`` (idempotent)."""
    if sim.fdtd.getnamednumber(port.expansion_monitor) > 0:
        return
    if sim.fdtd.getnamednumber(port.monitor) != 1:
        raise UserWarning(f"monitor {port.monitor!r} not found or not unique in the base simulation.")
    sim.fdtd.setnamed(port.monitor, "override global monitor settings", False)
    sim.fdtd.addmodeexpansion()
    sim.fdtd.set("name", port.expansion_monitor)
    sim.fdtd.setexpansion(port.expansion_monitor, port.monitor)
    sim.fdtd.setnamed(port.expansion_monitor, "auto update before analysis", True)
    sim.fdtd.setnamed(port.expansion_monitor, "override global monitor settings", False)
    monitor_type = sim.fdtd.getnamed(port.monitor, "monitor type")
    geo_props, _ = cross_section_props(monitor_type)
    for prop in ["monitor type"] + geo_props:
        sim.fdtd.setnamed(port.expansion_monitor, prop, sim.fdtd.getnamed(port.monitor, prop))
    _select_mode(sim, port.expansion_monitor, port.mode, "updatemodes")


def add_adjoint_source(sim, port: Port, multi_freq_src: bool = False) -> None:
    """Add the (disabled) mode source that excites ``port`` in its adjoint run (idempotent)."""
    name = port.adjoint_source
    if sim.fdtd.getnamednumber(name) > 0:
        sim.fdtd.setnamed(name, "enabled", False)
        return
    if sim.fdtd.getnamednumber("FDTD") == 1:
        sim.fdtd.addmode()
    elif sim.fdtd.getnamednumber("varFDTD") == 1:
        sim.fdtd.addmodesource()
    else:
        raise UserWarning("no FDTD or varFDTD solver object found.")
    sim.fdtd.set("name", name)
    sim.fdtd.select(name)
    monitor_type = sim.fdtd.getnamed(port.monitor, "monitor type")
    geo_props, normal = cross_section_props(monitor_type)
    sim.fdtd.setnamed(name, "injection axis", normal.lower() + "-axis")
    if sim.fdtd.getnamednumber("varFDTD") == 1:
        geo_props.remove("z")
    for prop in geo_props:
        sim.fdtd.setnamed(name, prop, sim.fdtd.getnamed(port.monitor, prop))
    sim.fdtd.setnamed(name, "override global source settings", False)
    sim.fdtd.setnamed(name, "direction", port.adjoint_direction)
    if sim.fdtd.haveproperty("multifrequency mode calculation"):
        sim.fdtd.setnamed(name, "multifrequency mode calculation", multi_freq_src)
        if multi_freq_src:
            sim.fdtd.setnamed(name, "frequency points", sim.fdtd.getglobalmonitor("frequency points"))
    _select_mode(sim, name, port.mode, "updatesourcemode")
    sim.fdtd.setnamed(name, "enabled", False)


def mode_coefficient(sim, port: Port) -> tuple[np.ndarray, np.ndarray]:
    """Complex amplitude ``S(lambda)`` of the outgoing mode at ``port``, and the wavelengths.

    ``|S|^2 / source_power`` is the power transmission into the mode.
    """
    result = "expansion for " + port.expansion_monitor
    if not sim.fdtd.haveresult(port.expansion_monitor, result):
        raise UserWarning(f"mode expansion failed for port {port.monitor!r}.")
    data = sim.fdtd.getresult(port.expansion_monitor, result)
    norm = np.asarray(data["N"]).real
    if np.any(norm <= 0):
        warnings.warn(f"mode normalisation N <= 0 at port {port.monitor!r}; clamping.")
    sqrt_n = np.sqrt(np.maximum(norm, 1e-20))
    a = np.asarray(data["a"]) * sqrt_n
    b = np.asarray(data["b"]) * sqrt_n
    coeff = a if port.direction == "Forward" else b
    return coeff.flatten(), np.asarray(data["lambda"]).flatten()


def source_power(sim, wavelengths: np.ndarray) -> np.ndarray:
    return np.asarray(sim.fdtd.sourcepower(_C / np.asarray(wavelengths))).flatten()


def transmission_adjoint_scaling(S: np.ndarray, P_fwd: np.ndarray, P_adj: np.ndarray,
                                 wavelengths: np.ndarray) -> np.ndarray:
    """Adjoint-field scaling that turns the adjoint run of a port into ``dT(lambda)/dp``.

    Identical to lumopt's ``ModeMatch.get_adjoint_field_scaling`` with
    ``T = |S|^2 / P_fwd``.
    """
    omega = 2.0 * np.pi * _C / np.asarray(wavelengths)
    phase_prefactors = S / 4.0 / P_fwd
    return np.conj(phase_prefactors) * omega * 1j / np.sqrt(P_adj)
