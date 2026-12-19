"""adjointorch 2D demo: a 1 x 3 topology device trained as a spectral encoder.

    python demo_2d.py                  # finite-difference check of the full gradient
    python demo_2d.py --optimize 10    # 10 joint design/decoder iterations

The loss is the reconstruction error of random smooth spectra from the 3 port
readings. ``--decoder ridge`` (default for the check) is parameter-free;
``--decoder neural`` uses an unrolled denoising decoder trained jointly.
"""

import argparse
import json
import os

# Windows/conda: PyTorch and NumPy/MKL can each load an OpenMP runtime (libiomp5md.dll), which aborts
# the process ("OMP: Error #15"). The usual workaround; remove it if your environment does not need it.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

import adjointorch as at
from adjointorch import models
from adjointorch.lumerical import ScipyOptimizer, build_optimization, check_gradient

from lumopt.geometries.topology import TopologyOptimization2D
from lumopt.utilities.load_lumerical_scripts import load_from_lsf
from lumopt.utilities.wavelengths import Wavelengths

HERE = os.path.dirname(os.path.abspath(__file__))
N_WL = 11
OPT_SIZE, DX = 3e-6, 50e-9
N_CORE, N_CLAD = 2.85, 1.44


def smooth_spectra(n_spectra, n_wl, seed=0):
    """Random non-negative spectra: sums of 1-3 Gaussian peaks, unit maximum."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, n_wl)
    out = np.zeros((n_spectra, n_wl))
    for s in range(n_spectra):
        for _ in range(rng.integers(1, 4)):
            out[s] += rng.uniform(0.3, 1) * np.exp(-0.5 * ((grid - rng.uniform()) / rng.uniform(0.08, 0.3)) ** 2)
        out[s] /= out[s].max()
    return torch.tensor(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimize", type=int, default=0, help="run N joint iterations instead of the gradient check")
    ap.add_argument("--decoder", choices=["ridge", "neural"], default=None)
    ap.add_argument("--h", type=float, default=0.02, help="finite-difference step (scaled parameters)")
    args = ap.parse_args()
    decoder_kind = args.decoder or ("neural" if args.optimize else "ridge")

    # ---- task: the loss on the transmission matrix -----------------------
    spectra = smooth_spectra(16, N_WL)
    noise = 0.01 * torch.randn(16, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    ports = [at.Port(f"fom_{k}", "Forward", "fundamental mode") for k in (1, 2, 3)]

    trainer = None
    if decoder_kind == "ridge":
        def loss_fn(T):
            return models.ridge_loss(T, spectra, noise)
    else:
        decoder = models.UnrolledReconstructor(models.SpectralDAE(N_WL, hidden=64), n_iter=4).double()
        trainer = at.JointTrainer(torch.optim.Adam(decoder.parameters(), lr=1e-3), steps_per_iteration=20)

        def loss_fn(T):
            return models.reconstruction_loss(T, spectra, decoder, noise)

    ctx = at.TorchFOMContext(loss_fn, ports, trainer=trainer)

    # ---- device: lumopt geometry and optimizer ---------------------------
    n = int(round(OPT_SIZE / DX)) + 1
    x = np.linspace(-OPT_SIZE / 2, OPT_SIZE / 2, n)
    geometry = TopologyOptimization2D(params=0.5 * np.ones((n, n)), eps_min=N_CLAD ** 2, eps_max=N_CORE ** 2,
                                      x=x, y=x, z=0, filter_R=150e-9, beta=1)
    optimizer = ScipyOptimizer(max_iter=max(args.optimize, 1), method="L-BFGS-B", pgtol=1e-6, ftol=1e-6,
                               scale_initial_gradient_to=0.25 if args.optimize else 0.0)
    opt = build_optimization(load_from_lsf(os.path.join(HERE, "base_2d.lsf")),
                             Wavelengths(1500e-9, 1600e-9, N_WL), geometry, ctx, optimizer,
                             gpu=False)  # 2D: CPU engine

    workdir = os.path.join(HERE, "runs", "optimize" if args.optimize else "gradcheck")
    if not args.optimize:
        results = check_gradient(opt, ctx, h=args.h, working_dir=workdir)
        worst = max(r.relative_error for r in results)
        print(f"worst relative error: {worst:.2%}")
        with open(os.path.join(HERE, "runs", f"gradcheck_{decoder_kind}_h{args.h:g}.json"), "w") as f:
            json.dump([{"label": r.label, "fd": r.finite_difference, "adjoint": r.adjoint} for r in results], f, indent=1)
        return

    # Record the design and T at every accepted iteration (runs before the decoder update).
    accepted = {"T": [], "params": []}
    optimizer.add_accept_hook(lambda: (accepted["T"].append(ctx.last_T.copy()),
                                       accepted["params"].append(np.array(geometry.get_current_params()).copy())))
    geometry.progress_continuation = lambda: False  # demo: skip the binarisation phase
    opt.run(working_dir=workdir)
    np.savez(os.path.join(HERE, "runs", f"optimize_{decoder_kind}.npz"),
             loss=np.array([float(f) for f in opt.fom_hist]), T=np.array(accepted["T"]),
             params=np.array(accepted["params"]), grid=x, wavelengths=Wavelengths(1500e-9, 1600e-9, N_WL).asarray(),
             decoder_history=np.array(trainer.history if trainer else []))
    print("loss per accepted iteration:", [f"{float(f):.4e}" for f in opt.fom_hist])
    if trainer:
        print("decoder updates (loss before -> after):",
              [f"{a:.3e}->{b:.3e}" for a, b in trainer.history])


if __name__ == "__main__":
    main()
