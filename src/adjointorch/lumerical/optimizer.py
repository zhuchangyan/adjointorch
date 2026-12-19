"""lumopt optimizer and plotter helpers."""

from __future__ import annotations

from typing import Callable

from lumopt.optimizers.generic_optimizers import ScipyOptimizers


class ScipyOptimizer(ScipyOptimizers):
    """lumopt's ``ScipyOptimizers`` plus hooks run after every accepted iteration.

    SciPy calls the optimizer callback only once a line search has accepted a
    step, so this is the place for decoder updates
    (:meth:`~adjointorch.TorchFOMContext.on_accept`). Hooks are stored as
    plain functions so that the ``deepcopy`` lumopt makes of the optimizer
    shares them instead of copying the objects they refer to.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._accept_hooks: list[Callable[[], None]] = []

    def add_accept_hook(self, fn: Callable[[], None]) -> None:
        def hook():
            fn()
        self._accept_hooks.append(hook)

    def define_callback(self, plotting_function):
        super().define_callback(plotting_function)
        base, hooks = self.callback, self._accept_hooks

        def callback(*args):
            base(*args)
            for hook in hooks:
                hook()

        self.callback = callback


class NullPlotter:
    """Drop-in for lumopt's ``Plotter`` that draws nothing (headless runs, no Tk)."""

    movie = False
    fig = None

    def clear(self):
        pass

    def update_fom(self, optimization):
        pass

    def update_geometry(self, optimization):
        pass

    def update_gradient(self, optimization):
        pass

    def set_legend(self, names):
        pass

    def draw_and_save(self):
        pass
