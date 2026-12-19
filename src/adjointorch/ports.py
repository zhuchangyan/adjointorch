"""Output-port description shared by all backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

_DIRECTIONS = ("Forward", "Backward")


@dataclass(frozen=True)
class Port:
    """One output channel of the device.

    Row ``i`` of the transmission matrix ``T`` is the power transmission into
    the chosen guided mode of ``ports[i]``, normalised by the source power.

    Parameters
    ----------
    monitor:
        Name of the field (DFT/power) monitor in the base simulation that sits
        across the output waveguide.
    direction:
        Propagation direction of the outgoing mode through the monitor,
        ``"Forward"`` (along +axis) or ``"Backward"`` (along -axis).
    mode:
        Mode used for the overlap. Either a Lumerical mode-selection string
        (``"fundamental mode"``, ``"fundamental TE mode"``,
        ``"fundamental TM mode"``) or a 1-based integer mode number.
    """

    monitor: str
    direction: str = "Forward"
    mode: Union[str, int] = "fundamental mode"

    def __post_init__(self):
        if not self.monitor:
            raise ValueError("Port.monitor must be a non-empty monitor name.")
        if self.direction not in _DIRECTIONS:
            raise ValueError(f"Port.direction must be one of {_DIRECTIONS}, got {self.direction!r}.")
        if isinstance(self.mode, int) and self.mode <= 0:
            raise ValueError("Integer mode numbers are 1-based and must be positive.")

    @property
    def expansion_monitor(self) -> str:
        """Name of the mode-expansion monitor attached to :attr:`monitor`."""
        return f"{self.monitor}_mode_exp"

    @property
    def adjoint_source(self) -> str:
        """Name of the mode source used to excite this port in its adjoint run."""
        return f"{self.monitor}_mode_src"

    @property
    def adjoint_direction(self) -> str:
        """The adjoint source injects back into the device."""
        return "Backward" if self.direction == "Forward" else "Forward"
