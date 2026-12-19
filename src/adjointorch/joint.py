"""Joint (hardware + decoder) training schedule."""

from __future__ import annotations

import os
from typing import Callable, Optional

import torch


class JointTrainer:
    """Updates the trainable parameters inside a loss once per accepted design step.

    This is block-coordinate descent: the FDTD optimizer moves the design ``p``
    with the decoder frozen, then the decoder takes ``steps_per_iteration``
    optimizer steps on the accepted design's ``T``. Decoder steps therefore
    never happen inside a line search, so the objective the quasi-Newton
    method sees during one iteration is fixed.

    Parameters
    ----------
    optimizer:
        Any ``torch.optim`` optimizer over the decoder parameters.
    steps_per_iteration:
        Decoder steps per accepted design iteration. They are cheap (no FDTD),
        so values > 1 are reasonable.
    max_grad_norm:
        Optional clipping of the decoder-parameter gradient norm.
    scheduler:
        Optional learning-rate scheduler, stepped once per accepted iteration.
    module, save_dir:
        If both are given, ``module.state_dict()`` is saved to
        ``save_dir/decoder_<n>.pt`` after each update, so a run can be resumed.

    Notes
    -----
    After a decoder update the stored objective value at the current design is
    slightly stale for the next L-BFGS iteration. In practice the effect is
    small and is reset at every continuation (beta) step, which restarts
    L-BFGS. Use a small learning rate when coupling with L-BFGS.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        steps_per_iteration: int = 1,
        max_grad_norm: Optional[float] = None,
        scheduler=None,
        module: Optional[torch.nn.Module] = None,
        save_dir: Optional[str] = None,
    ):
        if steps_per_iteration < 1:
            raise ValueError("steps_per_iteration must be >= 1.")
        self.optimizer = optimizer
        self.steps_per_iteration = int(steps_per_iteration)
        self.max_grad_norm = max_grad_norm
        self.scheduler = scheduler
        self.module = module
        self.save_dir = save_dir
        self.n_updates = 0
        self.history: list[tuple[float, float]] = []  # (loss before, loss after last step)

    @property
    def parameters(self):
        return [p for group in self.optimizer.param_groups for p in group["params"]]

    def step(self, closure: Callable[[], torch.Tensor]) -> list[float]:
        """Take ``steps_per_iteration`` steps on ``closure()`` (the loss at fixed ``T``)."""
        losses = []
        for _ in range(self.steps_per_iteration):
            self.optimizer.zero_grad(set_to_none=True)
            loss = closure()
            loss.backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.parameters, self.max_grad_norm)
            self.optimizer.step()
            losses.append(float(loss.item()))
        if self.scheduler is not None:
            self.scheduler.step()
        with torch.no_grad():
            after = float(closure().item())
        self.history.append((losses[0], after))
        self.n_updates += 1
        if self.module is not None and self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)
            torch.save(self.module.state_dict(), os.path.join(self.save_dir, f"decoder_{self.n_updates}.pt"))
        return losses
