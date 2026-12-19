"""3D end-to-end co-design of a 6-port mid-IR reconstructive spectrometer (GPU).

This is the published pipeline (thin-SOI, 14 x 14 um, 280 x 280 pixels,
3.6-3.8 um, 6 output ports, unrolled DAE decoder) written with adjointorch.

    python run_codesign_3d.py --lsf splitter_base_3D_TE_topology_v3.lsf \
        --spectra Sdata_HITRAN_50_by_64.txt --noise Noise_HITRAN_6_by_64.txt

    # resume from a previous run (latest parameters_N.npz and decoder_N.pt)
    python run_codesign_3d.py ... --resume results/run_0

The base script must contain ``opt_size_x=14e-6`` / ``opt_size_y=14e-6`` and
the FDTD ``z min`` / ``z max`` placeholders replaced below, exactly one source,
an ``opt_fields`` monitor, and monitors ``fom_1`` ... ``fom_6``.
"""

import argparse
import glob
import os
import re

# Windows/conda: PyTorch and NumPy/MKL can each load an OpenMP runtime (libiomp5md.dll), which aborts
# the process ("OMP: Error #15"). The usual workaround; remove it if your environment does not need it.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

import adjointorch as at
from adjointorch import models
from adjointorch.lumerical import ScipyOptimizer, build_optimization

from lumopt.geometries.topology import TopologyOptimization3DLayered
from lumopt.utilities.load_lumerical_scripts import load_from_lsf
from lumopt.utilities.wavelengths import Wavelengths

# ---- device (thin SOI, values of the fabricated v3 design) -----------------
SIZE = 14e-6
N_GRID = 280                      # 50 nm pixels -> 78,400 parameters
SI_THICKNESS = 400e-9
N_SI, N_CLAD = 3.41, 1.0
FDTD_Z = (-3.0e-6, 1.5e-6)
FILTER_R = 150e-9
WAVELENGTHS = (3600e-9, 3800e-9)
MODE = "fundamental TE mode"
# Two ports on each of -Y, +X, +Y; -Y ports carry light along -y.
PORTS = [at.Port(f"fom_{i + 1}", d, MODE)
         for i, d in enumerate(["Backward"] * 2 + ["Forward"] * 4)]

# ---- optimisation schedule ------------------------------------------------
MAX_ITER = 25                     # L-BFGS iterations before binarisation
CONTINUATION_MAX_ITER = 30        # per beta step
BETA_FACTOR = 1.2
BATCH = 32                        # spectra used in the objective


def latest(pattern):
    files = glob.glob(pattern)
    return max(files, key=lambda f: int(re.findall(r"(\d+)\.\w+$", f)[0])) if files else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lsf", required=True)
    ap.add_argument("--spectra", required=True, help="text file, (n_wavelengths, n_spectra)")
    ap.add_argument("--noise", required=True, help="text file, (n_ports, n_spectra)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--output", default="results/run")
    ap.add_argument("--cpu", action="store_true", help="disable the GPU engine")
    ap.add_argument("--decoder-lr", type=float, default=1e-5)
    ap.add_argument("--decoder-steps", type=int, default=1)
    args = ap.parse_args()

    # ---- task ------------------------------------------------------------
    spectra = torch.tensor(np.loadtxt(args.spectra).T[:BATCH])          # (batch, n_wl)
    noise = torch.tensor(np.loadtxt(args.noise).T[:BATCH])              # fixed: deterministic objective
    n_wl = spectra.shape[1]

    dae = models.SpectralDAE(n_wl, hidden=128)
    decoder = models.UnrolledReconstructor(dae, n_iter=8, step_size=1.0).double()
    ckpt = latest(os.path.join(args.resume, "decoder", "decoder_*.pt")) if args.resume else None
    if ckpt:
        decoder.load_state_dict(torch.load(ckpt))
        print(f"decoder resumed from {ckpt}")
    else:
        pretrain_denoiser(dae, spectra)

    trainer = at.JointTrainer(torch.optim.Adam(decoder.parameters(), lr=args.decoder_lr),
                              steps_per_iteration=args.decoder_steps, max_grad_norm=1.0,
                              module=decoder, save_dir=os.path.join(os.path.abspath(args.output), "decoder"))

    def save_T(ctx):
        np.save(os.path.join(tm_dir, f"T_{ctx.n_evaluations}.npy"), ctx.last_T)

    tm_dir = os.path.join(os.path.abspath(args.output), "T_matrices")
    os.makedirs(tm_dir, exist_ok=True)
    ctx = at.TorchFOMContext(lambda T: models.reconstruction_loss(T, spectra, decoder, noise), PORTS,
                             trainer=trainer, callbacks=[save_T])

    # ---- device ----------------------------------------------------------
    script = load_from_lsf(args.lsf)
    for old, new in [("opt_size_x=14e-6", f"opt_size_x={SIZE:g}"), ("opt_size_y=14e-6", f"opt_size_y={SIZE:g}"),
                     ("set('z min',-1.5e-6)", f"set('z min',{FDTD_Z[0]:g})"),
                     ("set('z max',1.5e-6)", f"set('z max',{FDTD_Z[1]:g})")]:
        script = script.replace(old, new)

    x = np.linspace(-SIZE / 2, SIZE / 2, N_GRID, endpoint=False)
    z = np.array([-SI_THICKNESS / 2, SI_THICKNESS / 2])
    params, beta = np.ones(N_GRID * N_GRID), 1.0
    ckpt = latest(os.path.join(args.resume, "parameters_*.npz")) if args.resume else None
    if ckpt:
        loaded = TopologyOptimization3DLayered.from_file(ckpt, filter_R=FILTER_R, eta=0.5)
        params, beta = loaded.last_params.flatten(), float(loaded.beta)
        print(f"design resumed from {ckpt} (beta={beta:.3f})")
    geometry = TopologyOptimization3DLayered(params=params, eps_min=N_CLAD ** 2, eps_max=N_SI ** 2,
                                             x=x, y=x, z=z, filter_R=FILTER_R, min_feature_size=FILTER_R,
                                             beta=beta)
    geometry.beta_factor = BETA_FACTOR

    optimizer = ScipyOptimizer(max_iter=CONTINUATION_MAX_ITER if ckpt else MAX_ITER, method="L-BFGS-B",
                               scaling_factor=1, pgtol=1e-5, ftol=1e-4, scale_initial_gradient_to=0.25)
    opt = build_optimization(script, Wavelengths(*WAVELENGTHS, n_wl), geometry, ctx, optimizer,
                             gpu=not args.cpu, continuation_max_iter=CONTINUATION_MAX_ITER, save_global_index=True)
    opt.run(working_dir=os.path.abspath(args.output))


def pretrain_denoiser(dae, spectra, epochs=1000, noise_level=0.05, lr=1e-3):
    """Initialise the prior as a plain denoiser of the training spectra."""
    dae.double()
    optim = torch.optim.Adam(dae.parameters(), lr=lr)
    for _ in range(epochs):
        optim.zero_grad()
        loss = torch.mean((dae(spectra + noise_level * torch.randn_like(spectra)) - spectra) ** 2)
        loss.backward()
        optim.step()
    print(f"denoiser pre-trained, loss {loss.item():.3e}")


if __name__ == "__main__":
    main()
