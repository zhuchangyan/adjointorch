"""Backend-independent bridge between an FDTD transmission matrix and a PyTorch loss.

The FDTD backend measures the power transmission matrix ``T`` (ports x
wavelengths) in a forward run. :class:`TorchFOMContext` evaluates the user's
PyTorch loss ``L(T)`` and returns ``dL/dT`` via autograd. The backend then
uses ``dFOM/dT = -dL/dT`` as the per-port, per-wavelength weight of its adjoint
gradient:

    dFOM/dp = sum_{i, lambda} (dFOM/dT[i, lambda]) * (dT[i, lambda]/dp)

``dT[i, lambda]/dp`` comes from one adjoint simulation per port. Because the
adjoint fields are linear in the adjoint source amplitude, the weights are
applied after the simulations have run. One iteration therefore costs
1 forward + M adjoint simulations, independent of how complex ``L`` is.
"""

from __future__ import annotations

import contextlib
import logging
import warnings
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from .ports import Port

log = logging.getLogger("adjointorch")

LossFn = Callable[[torch.Tensor], torch.Tensor]


class TorchFOMContext:
    """State shared by the per-port FOM objects of one optimization.

    Parameters
    ----------
    loss_fn:
        ``loss_fn(T) -> scalar tensor`` to be **minimised**. ``T`` is a
        ``(n_ports, n_wavelengths)`` tensor of power transmissions, rows ordered
        as ``ports``. Any differentiable PyTorch code is allowed (neural
        decoders, unrolled solvers, physics models ...).
    ports:
        Output ports, in the row order of ``T``.
    trainer:
        Optional :class:`~adjointorch.joint.JointTrainer`. When given, the
        trainable parameters inside ``loss_fn`` are updated once per *accepted*
        design iteration (never during line searches), see :meth:`on_accept`.
    device, dtype:
        Where and in which precision ``T`` is handed to ``loss_fn``. float64 is
        the default so the bridge itself adds no rounding error to the gradient.
    grad_T_max_norm:
        Optional clipping of ``||dL/dT||_F``. **Off by default**: clipping makes
        the returned gradient inconsistent with the returned FOM value, which
        breaks quasi-Newton line searches. Prefer lumopt's
        ``scale_initial_gradient_to`` for step-size control.
    nonfinite_penalty:
        Loss reported when ``T`` or ``L(T)`` is not finite (e.g. a failed mode
        expansion). The gradient is set to zero in that case.
    callbacks:
        Functions ``cb(ctx)`` called after every evaluation, e.g. to save
        ``ctx.last_T`` or plot reconstructions.
    """

    def __init__(
        self,
        loss_fn: LossFn,
        ports: Sequence[Port],
        *,
        trainer=None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        grad_T_max_norm: Optional[float] = None,
        nonfinite_penalty: float = 1e6,
        callbacks: Sequence[Callable[["TorchFOMContext"], None]] = (),
    ):
        if len(ports) == 0:
            raise ValueError("At least one port is required.")
        names = [p.monitor for p in ports]
        if len(set(names)) != len(names):
            raise ValueError(f"Port monitor names must be unique, got {names}.")
        self.loss_fn = loss_fn
        self.ports = list(ports)
        self.trainer = trainer
        self.device = torch.device(device)
        self.dtype = dtype
        self.grad_T_max_norm = grad_T_max_norm
        self.nonfinite_penalty = float(nonfinite_penalty)
        self.callbacks = list(callbacks)
        self.training_enabled = True

        # Results of the last evaluation.
        self.last_T: Optional[np.ndarray] = None
        self.last_loss: Optional[float] = None
        self.grad_T: Optional[np.ndarray] = None
        self.wavelengths: Optional[np.ndarray] = None
        self.n_evaluations = 0
        self.loss_history: list[float] = []  # one entry per evaluation (incl. line-search trials)
        # Backend-specific per-port data from the same forward run (complex mode
        # coefficients, source power ...), keyed by port index.
        self.port_data: dict[int, dict] = {}

    # ------------------------------------------------------------------ core
    @property
    def n_ports(self) -> int:
        return len(self.ports)

    def compute(self, T: np.ndarray, wavelengths: Optional[np.ndarray] = None) -> float:
        """Evaluate ``L(T)`` and cache ``dL/dT``. Returns the loss.

        Parameters of ``loss_fn`` are not touched here: only ``dL/dT`` is
        computed (``torch.autograd.grad``), so a line search sees a fixed
        objective.
        """
        T = np.asarray(T, dtype=float)
        if T.ndim != 2 or T.shape[0] != self.n_ports:
            raise ValueError(f"T must have shape (n_ports={self.n_ports}, n_wavelengths), got {T.shape}.")
        self.wavelengths = None if wavelengths is None else np.asarray(wavelengths, dtype=float)
        self.n_evaluations += 1

        if not np.all(np.isfinite(T)) or np.allclose(T, 0.0):
            return self._fail(T, "transmission matrix is non-finite or all zeros "
                                 "(check mode selection / monitor placement)")

        T_t = torch.tensor(T, dtype=self.dtype, device=self.device, requires_grad=True)
        loss = self.loss_fn(T_t)
        if not torch.is_tensor(loss) or loss.numel() != 1:
            raise TypeError("loss_fn must return a scalar torch.Tensor.")
        if not torch.isfinite(loss):
            return self._fail(T, f"loss is not finite ({loss.item()})")

        (grad,) = torch.autograd.grad(loss, T_t, allow_unused=True)
        grad = np.zeros_like(T) if grad is None else grad.detach().cpu().numpy().astype(float)

        if self.grad_T_max_norm is not None:
            norm = np.linalg.norm(grad)
            if norm > self.grad_T_max_norm:
                grad = grad * (self.grad_T_max_norm / norm)

        self.last_T = T
        self.grad_T = grad
        self.last_loss = float(loss.item())
        self.loss_history.append(self.last_loss)
        log.debug("evaluation %d: loss=%.6e |dL/dT|=%.3e", self.n_evaluations, self.last_loss, np.linalg.norm(grad))
        for cb in self.callbacks:
            cb(self)
        return self.last_loss

    def dfom_dT(self, port_index: int) -> np.ndarray:
        """Weight of port ``port_index``'s adjoint gradient per wavelength: ``-dL/dT[i, :]``."""
        if self.grad_T is None:
            raise RuntimeError("No gradient cached: the FOM must be evaluated before the adjoint step.")
        return -self.grad_T[port_index]

    def _fail(self, T, reason):
        warnings.warn(f"adjointorch: {reason}; reporting penalty loss {self.nonfinite_penalty:g}.")
        self.last_T = np.nan_to_num(T)
        self.grad_T = np.zeros_like(self.last_T)
        self.last_loss = self.nonfinite_penalty
        self.loss_history.append(self.last_loss)
        return self.last_loss

    # ------------------------------------------------------------ training
    def on_accept(self):
        """Called by the design optimizer after each accepted iteration.

        Runs the trainer's decoder update at the accepted design, with ``T``
        held fixed. Has no effect without a trainer or inside :meth:`frozen`.
        """
        if self.trainer is None or not self.training_enabled or self.last_T is None:
            return
        T_fixed = torch.tensor(self.last_T, dtype=self.dtype, device=self.device)
        self.trainer.step(lambda: self.loss_fn(T_fixed))

    @contextlib.contextmanager
    def frozen(self):
        """Temporarily disable decoder updates (e.g. for gradient checks)."""
        previous = self.training_enabled
        self.training_enabled = False
        try:
            yield self
        finally:
            self.training_enabled = previous
