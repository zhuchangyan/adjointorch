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
python examples/demo_2d/verify_against_stock.py   # bridge vs lumopt's own ModeMatch
python examples/demo_2d/demo_2d.py                # full gradient vs finite differences
```

Two checks run on the 2D demo device (a 1×3 router, 3,721 topology parameters, 11 wavelengths,
Lumerical 2024 R1, CPU):

1. **Bridge correctness.** The same objective, written once as lumopt's stock `ModeMatch` and once as
   an adjointorch PyTorch loss, gives adjoint gradients that agree to a relative difference of
   **1.2 × 10⁻¹⁶** (cosine similarity 1.000000000000). The bridge adds no error.
2. **Agreement with finite differences.** Central differences along whole-design directions are
   compared with the adjoint gradient. Single-pixel differences fall below the FDTD noise floor.

   | direction | adjointorch, ridge loss (h = 0.005) | stock ModeMatch (h = 0.02) |
   |---|---|---|
   | gradient | 7.3 % | 1.7 % |
   | random 0 | 8.2 % | 4.3 % |
   | random 1 | 26.0 % | 12.7 % |

   These are typical errors of lumopt's topology adjoint gradient at this resolution
   (`mesh accuracy 2`, 50 nm pixels), present for the stock FOM as well. The multi-port loss sums
   M per-port gradients with weights of both signs, so near-cancelling directions show larger
   relative errors. Signs and magnitudes agree in every direction, which is what a gradient-based
   optimizer needs.

## GPU notes (Lumerical 2024 R1)

* The GPU engine needs **both** `setresource("FDTD","GPU",true)` and the FDTD object's `express mode`.
  `build_optimization(..., gpu=True)` inserts both into the base script.
* `express mode` combined with a multi-process MPI CPU engine hangs. The GPU engine runs as one process.
* `setresource` is **persistent**: it is written to the global `FDTD Solutions.ini`. Afterwards,
  simulations that do not select an engine, including every 2D simulation, fail silently
  (status 0). Always pass `gpu=True/False`. `check_global_gpu_mode()` reports the global state.
* Importing `adjointorch.lumerical` replaces a field copy inside lumopt's interpolator with a view.
  For a 14 × 14 µm, 6-port 3D design this saves about 47 GB of RAM. Results are unchanged, because
  lumopt rebuilds the interpolators whenever it scales fields in place.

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

If you use this code, please cite: *to be added*.

## License

MIT, see [LICENSE](LICENSE). The Lumerical backend calls Ansys Lumerical FDTD and its `lumopt` package, which are licensed separately and not included.
