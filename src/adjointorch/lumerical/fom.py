"""lumopt figure-of-merit objects driven by a :class:`~adjointorch.TorchFOMContext`."""

from __future__ import annotations

import numpy as np

from ..context import TorchFOMContext
from . import modes


def measure_transmission_matrix(sim, ctx: TorchFOMContext):
    """Read ``T`` (ports x wavelengths) from a finished forward run.

    Also stores each port's complex mode coefficient and the source power in
    ``ctx.port_data`` so the adjoint scaling uses the same snapshot.
    """
    rows, wavelengths = [], None
    ctx.port_data = {}
    for i, port in enumerate(ctx.ports):
        S, wl = modes.mode_coefficient(sim, port)
        if wavelengths is None:
            wavelengths = wl
        elif not np.allclose(wl, wavelengths):
            raise UserWarning(f"port {port.monitor!r} reports different wavelengths from port 0.")
        P = modes.source_power(sim, wl)
        ctx.port_data[i] = {"S": S, "P": P, "wl": wl}
        rows.append(np.real(S * np.conj(S) / P))
    return np.vstack(rows), wavelengths


class TransmissionMatrixFOM:
    """One lumopt FOM per output port.

    lumopt combines one ``Optimization`` per FOM into a ``SuperOptimization``
    that shares a single forward run and runs one adjoint simulation per FOM.
    The FOM of port 0 (the master) measures the whole ``T`` and evaluates the
    PyTorch loss once; the others return 0, so the combined FOM is
    ``-loss``. In the adjoint step each port weights its ``dT[i, lambda]/dp``
    by ``-dL/dT[i, lambda]``, which sums to ``-dL/dp`` over the ports.
    """

    def __init__(self, context: TorchFOMContext, port_index: int, multi_freq_src: bool = False,
                 target_fom: float = 0.0):
        if not 0 <= port_index < context.n_ports:
            raise IndexError(f"port_index {port_index} out of range for {context.n_ports} ports.")
        self.context = context
        self.port_index = int(port_index)
        self.port = context.ports[port_index]
        self.monitor_name = self.port.monitor            # used by lumopt for labels
        self.adjoint_source_name = self.port.adjoint_source  # used by lumopt in one-forward mode
        self.multi_freq_src = bool(multi_freq_src)
        self.target_fom = float(target_fom)
        self.wavelengths = None

    @property
    def is_master(self) -> bool:
        return self.port_index == 0

    # -- simulation set-up ------------------------------------------------
    def initialize(self, sim):
        # In one-forward mode lumopt initialises only the first FOM before the
        # first forward run, so the master prepares every port.
        ports = self.context.ports if self.is_master else [self.port]
        for port in ports:
            modes.check_monitor_alignment(sim, port.monitor)
            modes.add_mode_expansion_monitor(sim, port)
            modes.add_adjoint_source(sim, port, self.multi_freq_src)

    def make_forward_sim(self, sim):
        sim.fdtd.setnamed(self.adjoint_source_name, "enabled", False)

    def make_adjoint_sim(self, sim):
        sim.fdtd.setnamed(self.adjoint_source_name, "enabled", True)

    # -- forward ----------------------------------------------------------
    def get_fom(self, sim):
        if not self.is_master:
            return 0.0
        T, wl = measure_transmission_matrix(sim, self.context)
        self.wavelengths = wl
        loss = self.context.compute(T, wl)
        return float(-loss)

    # -- adjoint ----------------------------------------------------------
    def _data(self):
        data = self.context.port_data.get(self.port_index)
        if data is None:
            raise RuntimeError("adjoint step before forward evaluation: no cached port data.")
        return data

    def get_adjoint_field_scaling(self, sim):
        d = self._data()
        self.wavelengths = d["wl"]
        P_adj = modes.source_power(sim, d["wl"])
        return modes.transmission_adjoint_scaling(d["S"], d["P"], P_adj, d["wl"])

    def _kernel(self, wl):
        d = self._data()
        if not np.allclose(np.asarray(wl).flatten(), d["wl"]):
            raise UserWarning("field-monitor wavelengths differ from mode-expansion wavelengths.")
        return self.context.dfom_dT(self.port_index)

    def fom_gradient_wavelength_integral(self, T_partial_derivs_vs_wl, wl):
        """Used by parameterised (non-topology) geometries; partials are (n_params, n_wl)."""
        kernel = self._kernel(wl)
        partials = np.asarray(T_partial_derivs_vs_wl)
        if partials.ndim == 1:
            partials = partials.reshape(-1, kernel.size)
        return np.real(partials.dot(kernel)).flatten()

    def fom_gradient_wavelength_integral_on_cad(self, sim, grad_var_name, wl):
        """Used by topology geometries; the per-wavelength partials stay on the CAD."""
        kernel = self._kernel(wl)
        if kernel.size > 1:
            sim.fdtd.putv("adjointorch_kernel", kernel.reshape(-1, 1))
            sim.fdtd.eval(
                "adjointorch_s = size({0});"
                "adjointorch_d = reshape(permute({0}, [3, 2, 1]), [adjointorch_s(3), adjointorch_s(2)*adjointorch_s(1)]);"
                "adjointorch_grad = real(mult(transpose(adjointorch_kernel), adjointorch_d));".format(grad_var_name)
            )
        else:
            sim.fdtd.eval("adjointorch_grad = real({0}) * {1:.17g};".format(grad_var_name, float(kernel[0])))
        return np.asarray(sim.fdtd.getv("adjointorch_grad")).flatten().real
