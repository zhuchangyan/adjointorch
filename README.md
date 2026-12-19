# adjointorch

**Use any PyTorch loss as the figure of merit of adjoint FDTD inverse design.**

Adjoint optimization in FDTD normally targets a fixed figure of merit (FOM), such as the transmission
into one mode. End-to-end photonic design needs a different objective. The device's multi-port
transmission matrix `T` feeds a reconstruction algorithm, a neural network or a physical model, and
the objective is that downstream task's loss. `adjointorch` connects the two:

* the FDTD solver provides `T(p)` and, through adjoint simulations, `dT/dp`;
* PyTorch autograd provides `dL/dT` for an arbitrary differentiable `loss_fn(T)`;
* the chain rule is applied *inside the adjoint step*, so every design iteration costs
  **1 forward + M adjoint simulations** (M = number of ports), however complex the loss is.

Decoder parameters inside the loss can be trained jointly with the device, with updates
scheduled so that they never corrupt the line search of the design optimizer.

The current backend is Ansys Lumerical FDTD through its `lumopt` package (2024 R1 tested), including
3D GPU runs. A Lumerical license is required for the backend; the core (`adjointorch.TorchFOMContext`,
`JointTrainer`, `models`) is solver-independent.

## How it works

![adjointorch pipeline](docs/figures/pipeline.png)

*One design iteration on the 2D demo device. A forward FDTD run gives the transmission matrix `T`
(3 ports × 11 wavelengths); PyTorch evaluates the loss and `∂L/∂T`; one adjoint FDTD run per port,
weighted by its row of `∂L/∂T`, gives `∂L/∂p` for all 3,721 design pixels in a single step.
(Silicon is dark.)*

For ports `i = 1..M` and wavelengths `λ`, the power transmission is `T[i, λ] = |S_i(λ)|² / P(λ)`,
where `S_i` is the overlap of the field at port `i` with its guided mode. The objective is
`FOM(p) = -L(T(p))`, and its gradient is

```
dFOM/dp = Σ_i Σ_λ  ( -∂L/∂T[i, λ] )  ·  ∂T[i, λ]/∂p
              └── PyTorch autograd ──┘   └── adjoint run of port i ──┘
```

`∂T[i, λ]/∂p` is the standard mode-overlap adjoint gradient (Lalau-Keraly et al., *Opt. Express* 21,
21693 (2013)): one adjoint simulation per port, excited by a mode source at that port. The adjoint
field is linear in the source amplitude, so the weights `-∂L/∂T[i, λ]` are applied after the
simulations finish, and the M adjoint runs can be submitted together with the forward run.

In lumopt this is implemented as one FOM object per port, combined into a `SuperOptimization` that
shares a single forward run. The first port's FOM measures the whole `T` from that run and evaluates
`L` once. Each port's adjoint step then weights its per-wavelength gradient by its row of `-∂L/∂T`.
lumopt's own `ModeMatch` supports only a fixed single-port target.

## Install

```bash
pip install -e .                       # numpy, scipy, torch
# Lumerical backend: found automatically in standard install folders, or set
set LUMERICAL_API_PATH=C:\Program Files\Lumerical\v241\api\python
```

## Quick start

```python
import torch, adjointorch as at
from adjointorch import models
from adjointorch.lumerical import ScipyOptimizer, build_optimization
from lumopt.geometries.topology import TopologyOptimization3DLayered
from lumopt.utilities.wavelengths import Wavelengths
from lumopt.utilities.load_lumerical_scripts import load_from_lsf

ports = [at.Port("fom_1", "Forward", "fundamental TE mode"), ...]   # rows of T

decoder = models.UnrolledReconstructor(models.SpectralDAE(n_wl)).double()
loss_fn = lambda T: models.reconstruction_loss(T, spectra, decoder, noise)   # any scalar loss of T

trainer = at.JointTrainer(torch.optim.Adam(decoder.parameters(), lr=1e-5))   # optional
ctx = at.TorchFOMContext(loss_fn, ports, trainer=trainer)

opt = build_optimization(load_from_lsf("base.lsf"), Wavelengths(3.6e-6, 3.8e-6, n_wl),
                         geometry, ctx, ScipyOptimizer(max_iter=25, method="L-BFGS-B"),
                         gpu=True)
opt.run(working_dir="results/run")
```

The base simulation needs exactly one source named `source`, a monitor `opt_fields` over the design
region, and one power monitor per port, placed on a mesh line. See `examples/`.

## Demo: joint design of a device and its decoder

`python examples/demo_2d/demo_2d.py --optimize 10` designs a 3 × 3 µm, 1 × 3 silicon router as a
spectral encoder for 11 wavelengths (1500–1600 nm), jointly with an unrolled neural decoder that
reconstructs 16 test spectra from the 3 port readings (2D FDTD, CPU, about 4 min on a desktop).

![joint optimization demo](docs/figures/optimization.png)

***a**, Reconstruction loss at each accepted design iteration. The drop from iteration 0 to 1 is mostly
the first decoder update from a random initialisation; from iteration 1 to 10 the loss falls a further
2.5×, as the design and the decoder improve together. **b**, Design density at the start (uniform
0.5) and after 10 iterations (silicon dark; the binarisation phase is skipped in this short demo).
**c**, Transmission matrices: the uniform start sends light mostly to the centre port with little
wavelength dependence; the optimized device spreads power over all ports with opposite spectral
slopes, which is what makes the spectra recoverable.*

## Joint training without breaking the line search

L-BFGS assumes that `FOM(p)` stays the same function while it searches along a direction. If the
decoder were updated on every FOM evaluation, line-search trial points would be evaluated against
different objectives. `adjointorch` therefore

* computes only `dL/dT` during evaluations (decoder parameters are untouched), and
* updates the decoder in `ScipyOptimizer`'s callback, which SciPy calls only after a line search has
  **accepted** a step (`steps_per_iteration` decoder steps at that design's fixed `T`).

The scheme is block-coordinate descent. Gradient clipping of `dL/dT` is available
(`grad_T_max_norm`) but is **off by default**, because a clipped gradient no longer matches the
reported FOM. Use lumopt's `scale_initial_gradient_to` for step-size control instead.

## Verifying the gradient

```bash
python examples/demo_2d/verify_against_stock.py --fd   # bridge vs lumopt's own ModeMatch
python examples/demo_2d/demo_2d.py                # full gradient vs finite differences
```

Two checks run on the 2D demo device (a 1×3 router, 3,721 topology parameters, 11 wavelengths,
Lumerical 2024 R1, CPU):

![gradient verification](docs/figures/verification.png)

***a**, Adjoint gradient of the same objective computed by lumopt's stock `ModeMatch` and by
adjointorch on identical simulations, one point per design pixel. **b**, Ratio of the adjoint
directional derivative to central finite differences (h = 0.005) along the gradient and two random
directions, for the stock single-port FOM and for an adjointorch multi-port ridge-reconstruction loss.*

1. **Bridge correctness.** The same objective, written once as lumopt's stock `ModeMatch` and once as
   an adjointorch PyTorch loss, gives adjoint gradients that agree to a relative difference of
   **1.2 × 10⁻¹⁶** (cosine similarity 1.000000000000). The bridge adds no error.
2. **Agreement with finite differences.** Central differences along whole-design directions are
   compared with the adjoint gradient. Single-pixel differences fall below the FDTD noise floor.

   | direction | adjointorch, ridge loss | stock ModeMatch |
   |---|---|---|
   | gradient | 7.3 % | 1.4 % |
   | random 1 | 8.2 % | 4.3 % |
   | random 2 | 26.0 % | 12.8 % |

   (relative error, h = 0.005 for both)

   These are typical errors of lumopt's topology adjoint gradient at this resolution
   (`mesh accuracy 2`, 50 nm pixels), present for the stock FOM as well. The multi-port loss sums
   M per-port gradients with weights of both signs, so near-cancelling directions show larger
   relative errors. Signs and magnitudes agree in every direction, which is what a gradient-based
   optimizer needs.

## Lumerical and environment notes (2024 R1)

* The GPU engine needs **both** `setresource("FDTD","GPU",true)` and the FDTD object's `express mode`.
  `build_optimization(..., gpu=True)` inserts both into the base script.
* `express mode` combined with a multi-process MPI CPU engine hangs. The GPU engine runs as one process.
* `setresource` is **persistent**: it is written to the global `FDTD Solutions.ini`. Afterwards,
  simulations that do not select an engine, including every 2D simulation, fail silently
  (status 0). Always pass `gpu=True/False`. `check_global_gpu_mode()` reports the global state.
* Importing `adjointorch.lumerical` replaces a field copy inside lumopt's interpolator with a view.
  For a 14 × 14 µm, 6-port 3D design this saves about 47 GB of RAM. Results are unchanged, because
  lumopt rebuilds the interpolators whenever it scales fields in place.
* On Windows/conda, PyTorch and NumPy/MKL may each load an OpenMP runtime, and the process aborts with
  `OMP: Error #15` at the first decoder update. The examples set `KMP_DUPLICATE_LIB_OK=TRUE`, the usual
  workaround.

The figures in this README are drawn by `docs/figures/make_readme_figures.py` from the data the demo
scripts save in `examples/demo_2d/runs/`.

## Layout

| module | role |
|---|---|
| `adjointorch.TorchFOMContext` | evaluates `L(T)`, caches `dL/dT`, schedules decoder updates |
| `adjointorch.JointTrainer` | decoder optimizer, steps once per accepted design iteration |
| `adjointorch.models` | unrolled physics-informed decoder, DAE prior, ridge baseline |
| `adjointorch.lumerical.TransmissionMatrixFOM` | per-port lumopt FOM driven by the context |
| `adjointorch.lumerical.build_optimization` | assembles the shared-forward SuperOptimization |
| `adjointorch.lumerical.check_gradient` | finite-difference validation through the solver |
| `adjointorch.lumerical.configure_engine` | explicit CPU/GPU engine selection |

## Limitations

* The objective depends on power transmissions `|S|²`. Losses on complex amplitudes need a different
  adjoint weight; this is planned.
* lumopt's one-forward mode requires one source in the base script, so one input per optimization.
* Only the 2024 R1 GPU API is implemented. Later releases changed `setresource` and removed express mode.

## Citation

If you use adjointorch in your research, please cite it as software (GitHub's "Cite this
repository" button gives the same entry from [CITATION.cff](CITATION.cff)):

```bibtex
@software{zhu_adjointorch_2026,
  author  = {Zhu, Changyan},
  title   = {adjointorch: PyTorch losses as adjoint figures of merit for FDTD inverse design},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/zhuchangyan/adjointorch},
  license = {MIT}
}
```

A paper describing the method and its application to an on-chip spectrometer is in preparation;
this section will point to it once it is available.

## Acknowledgements

Much of the library code, tests and documentation was written with the help of Claude Opus 5.5
(Anthropic) through Claude Code. The method, the original research implementation and the
verification against Lumerical are the author's.

## License

MIT, see [LICENSE](LICENSE). The Lumerical backend calls Ansys Lumerical FDTD and its `lumopt` package, which are licensed separately and not included.
