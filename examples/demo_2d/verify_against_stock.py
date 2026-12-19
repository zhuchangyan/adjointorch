"""Check adjointorch against lumopt's own ModeMatch on identical simulations.

Stock ModeMatch(norm_p=1, target 1) maximises 1 - trapz(1 - T_2) / range, i.e. the
trapezoid-weighted mean transmission into port fom_2. adjointorch minimises the same quantity
written as a PyTorch loss over a 3-port T (ports 1 and 3 get zero weight but still run their
adjoint simulations). The two adjoint gradients must agree to rounding error; any larger
difference is a bug in the bridge.

    python verify_against_stock.py        # gradient equivalence (1 forward + adjoints each)
    python verify_against_stock.py --fd   # also: stock FOM vs finite differences (reference error level)
"""
import json
import os
import sys
import numpy as np
import torch
import adjointorch as at
from adjointorch.lumerical import ScipyOptimizer, build_optimization, check_gradient, configure_engine
from lumopt.figures_of_merit.modematch import ModeMatch
from lumopt.optimization import Optimization
from lumopt.geometries.topology import TopologyOptimization2D
from lumopt.utilities.load_lumerical_scripts import load_from_lsf
from lumopt.utilities.wavelengths import Wavelengths

DEMO = os.path.dirname(os.path.abspath(__file__))
SCRIPT = load_from_lsf(os.path.join(DEMO, "base_2d.lsf"))
wl = Wavelengths(1500e-9, 1600e-9, 11)
lam = wl.asarray()
d = np.diff(lam)
w = np.append(np.append(d[0], d[:-1] + d[1:]), d[-1]) / 2 / (lam.max() - lam.min())


def geometry():
    n = 61
    x = np.linspace(-1.5e-6, 1.5e-6, n)
    return TopologyOptimization2D(params=0.5 * np.ones((n, n)), eps_min=1.44 ** 2, eps_max=2.85 ** 2,
                                  x=x, y=x, z=0, filter_R=150e-9, beta=1)


def gradient(opt, workdir):
    opt.calling_file_name, opt.base_file_path = "", os.getcwd()
    if type(opt) is Optimization:
        opt.initialize(workdir)
    else:
        opt.initialize(working_dir=workdir)
    o = opt.optimizer
    f = float(np.asarray(o.callable_fom(o.start_point)).item())
    return f, np.asarray(o.callable_jac(o.start_point), float).flatten()


stock = Optimization(base_script=configure_engine(SCRIPT, gpu=False), wavelengths=wl,
                     fom=ModeMatch("fom_2", "fundamental mode", "Forward", norm_p=1), geometry=geometry(),
                     optimizer=ScipyOptimizer(max_iter=1, method="L-BFGS-B"), use_deps=False,
                     hide_fdtd_cad=True, plot_history=False, store_all_simulations=False)
f_s, g_s = gradient(stock, os.path.join(DEMO, "runs", "equiv_stock"))

w_t = torch.tensor(w)
ctx = at.TorchFOMContext(lambda T: 1 - (w_t * T[1]).sum(),
                         [at.Port(f"fom_{k}", "Forward", "fundamental mode") for k in (1, 2, 3)])
ours = build_optimization(SCRIPT, wl, geometry(), ctx, ScipyOptimizer(max_iter=1, method="L-BFGS-B"), gpu=False)
f_o, g_o = gradient(ours, os.path.join(DEMO, "runs", "equiv_ours"))

print(f"objective  stock = {f_s:.10e}   adjointorch = {f_o:.10e}")
print(f"|g| stock = {np.linalg.norm(g_s):.6e}   |g| adjointorch = {np.linalg.norm(g_o):.6e}")
print(f"relative difference of gradient vectors: {np.linalg.norm(g_o - g_s) / np.linalg.norm(g_s):.3e}")
np.savez(os.path.join(DEMO, "runs", "verify_against_stock.npz"), g_stock=g_s, g_adjointorch=g_o,
         f_stock=f_s, f_adjointorch=f_o)
print(f"cosine similarity: {g_o @ g_s / np.linalg.norm(g_o) / np.linalg.norm(g_s):.12f}")

if "--fd" in sys.argv:
    # Reference: how well does lumopt's own adjoint gradient match finite differences on this device?
    stock_fd = Optimization(base_script=configure_engine(SCRIPT, gpu=False), wavelengths=wl,
                            fom=ModeMatch("fom_2", "fundamental mode", "Forward", norm_p=1), geometry=geometry(),
                            optimizer=ScipyOptimizer(max_iter=1, method="L-BFGS-B"), use_deps=False,
                            hide_fdtd_cad=True, plot_history=False, store_all_simulations=False)
    h = 0.005
    res = check_gradient(stock_fd, at.TorchFOMContext(lambda T: T.sum(), [at.Port("fom_2")]), h=h,
                         working_dir=os.path.join(DEMO, "runs", "stock_fd"))
    with open(os.path.join(DEMO, "runs", f"gradcheck_stock_h{h:g}.json"), "w") as f:
        json.dump([{"label": r.label, "fd": r.finite_difference, "adjoint": r.adjoint} for r in res], f, indent=1)
