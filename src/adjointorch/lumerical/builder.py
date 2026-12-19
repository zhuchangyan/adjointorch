"""Assemble a lumopt optimization whose figure of merit is a PyTorch loss."""

from __future__ import annotations

import functools
import operator
import os

import numpy as np

from lumopt.optimization import Optimization

from ..context import TorchFOMContext
from ..gradcheck import directional_check
from .fom import TransmissionMatrixFOM
from .gpu import configure_engine
from .optimizer import NullPlotter, ScipyOptimizer


def build_optimization(
    base_script,
    wavelengths,
    geometry,
    context: TorchFOMContext,
    optimizer,
    *,
    gpu: bool | None = None,
    plotter=None,
    continuation_max_iter: int | None = None,
    multi_freq_src: bool = False,
    **optimization_kwargs,
):
    """Return a lumopt (Super)Optimization that minimises ``context.loss_fn(T)``.

    Parameters
    ----------
    base_script:
        lumopt base script (callable, ``.lsf``/``.fsp`` path or script string).
        It must contain exactly one source named ``"source"``, an
        ``opt_fields`` monitor over the design region, and one monitor per
        port; lumopt then shares one forward run between all ports.
    wavelengths:
        ``lumopt.utilities.wavelengths.Wavelengths`` or a float.
    geometry:
        Any lumopt geometry (e.g. ``TopologyOptimization3DLayered``).
    context:
        The :class:`~adjointorch.TorchFOMContext`; its ``ports`` define the rows of ``T``.
    optimizer:
        Preferably :class:`~adjointorch.lumerical.ScipyOptimizer`, which runs the
        context's decoder update after each accepted iteration. A plain lumopt
        optimizer works too, but then ``context.on_accept`` is never called.
    gpu:
        ``True``/``False`` selects the GPU/CPU engine inside the base script
        (requires a script string). Recommended: the engine choice is
        otherwise taken from the persistent global Lumerical settings.
    plotter:
        lumopt-compatible plotter; defaults to :class:`NullPlotter` (headless).
    optimization_kwargs:
        Passed to every ``lumopt.optimization.Optimization``. Defaults:
        ``use_deps=False, hide_fdtd_cad=True, plot_history=False,
        store_all_simulations=False``.
    """
    if gpu is not None:
        if not isinstance(base_script, str):
            raise TypeError("gpu=... needs the base script as a string (e.g. from load_from_lsf).")
        base_script = configure_engine(base_script, gpu)
    kwargs = dict(use_deps=False, hide_fdtd_cad=True, plot_history=False, store_all_simulations=False)
    kwargs.update(optimization_kwargs)
    save_global_index = kwargs.pop("save_global_index", False)

    opts = []
    for i in range(context.n_ports):
        fom = TransmissionMatrixFOM(context, i, multi_freq_src=multi_freq_src)
        opts.append(Optimization(base_script=base_script, wavelengths=wavelengths, fom=fom, geometry=geometry,
                                 optimizer=optimizer, save_global_index=(save_global_index and i == 0),
                                 **kwargs))
    combined = opts[0] if len(opts) == 1 else functools.reduce(operator.add, opts)
    combined.plot_history = kwargs["plot_history"]
    combined.plotter = plotter if plotter is not None else NullPlotter()
    if continuation_max_iter is not None:
        combined.continuation_max_iter = int(continuation_max_iter)

    if isinstance(optimizer, ScipyOptimizer):
        optimizer.add_accept_hook(context.on_accept)
    elif context.trainer is not None:
        raise TypeError("context has a JointTrainer but the optimizer is not "
                        "adjointorch.lumerical.ScipyOptimizer, so the decoder would never be updated.")
    return combined


def check_gradient(optimization, context: TorchFOMContext, *, h: float = 0.02, n_random: int = 2,
                   seed: int = 0, working_dir: str = "gradcheck"):
    """Finite-difference check of the full FDTD + PyTorch gradient.

    Compares the adjoint gradient along the normalised gradient direction and
    ``n_random`` random sign directions with central differences of the FOM
    (2 forward runs per direction). Works in the optimizer's scaled parameter
    space, where the bounds are [0, 1]. Decoder updates are disabled.

    Returns a list of :class:`~adjointorch.DirectionalCheck`.
    """
    optimizer = optimization.optimizations[0].optimizer if hasattr(optimization, "optimizations") \
        and optimization.optimizations else optimization.optimizer
    optimizer.scale_initial_gradient_to = 0.0  # no extra simulations, FOM scaling = 1

    # SuperOptimization.run normally sets these before initialize().
    optimization.calling_file_name = ""
    optimization.base_file_path = os.getcwd()
    with context.frozen():
        if type(optimization) is Optimization:
            optimization.initialize(working_dir)
        else:
            optimization.initialize(working_dir=working_dir)
        opt = optimization.optimizer
        x0 = np.array(opt.start_point, dtype=float)
        f0 = float(np.asarray(opt.callable_fom(x0)).item())
        g = np.asarray(opt.callable_jac(x0), dtype=float).flatten()
        rng = np.random.default_rng(seed)
        directions = [("gradient", -g)]  # descent direction of the minimised objective
        directions += [(f"random {k}", rng.choice([-1.0, 1.0], size=x0.size)) for k in range(n_random)]
        results = directional_check(opt.callable_fom, x0, g, directions, h, bounds=(0.0, 1.0))
    print(f"objective at x0 = {f0:.6e}")
    for r in results:
        print(r)
    return results
