"""Backend tests that need lumopt importable but do not launch Lumerical."""

import copy
import unittest

import numpy as np
import torch

import adjointorch as at

try:
    from adjointorch.lumerical import ScipyOptimizer, TransmissionMatrixFOM
    from adjointorch.lumerical import modes
    from lumopt.figures_of_merit.modematch import ModeMatch
    HAVE_LUMOPT = True
except ImportError:  # pragma: no cover
    HAVE_LUMOPT = False

C = 299792458.0


class FakeFDTD:
    def __init__(self, power):
        self.power = power

    def sourcepower(self, f):
        return self.power(C / np.asarray(f))


class FakeSim:
    def __init__(self, power):
        self.fdtd = FakeFDTD(power)


@unittest.skipUnless(HAVE_LUMOPT, "lumopt not available")
class BackendTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.wl = np.linspace(1.5e-6, 1.6e-6, 7)
        self.ports = [at.Port(f"fom_{k}") for k in range(1, 4)]
        self.S = [rng.normal(size=7) + 1j * rng.normal(size=7) for _ in self.ports]
        self.P = 1.0 + 0.2 * np.sin(np.arange(7))

    def _ctx(self, loss_fn):
        ctx = at.TorchFOMContext(loss_fn, self.ports)
        T = np.vstack([np.real(S * S.conj() / self.P) for S in self.S])
        ctx.port_data = {i: {"S": S, "P": self.P, "wl": self.wl} for i, S in enumerate(self.S)}
        ctx.compute(T, self.wl)
        return ctx, T

    def test_adjoint_scaling_equals_stock_modematch(self):
        ctx, _ = self._ctx(lambda T: T.sum())
        P_adj = lambda wl: 0.7 + 0.1 * wl / wl.max()
        sim = FakeSim(P_adj)
        for i, S in enumerate(self.S):
            stock = ModeMatch(self.ports[i].monitor, "fundamental mode", "Forward")
            stock.wavelengths = self.wl
            stock.phase_prefactors = S / 4.0 / self.P
            ours = TransmissionMatrixFOM(ctx, i).get_adjoint_field_scaling(sim)
            np.testing.assert_allclose(ours, stock.get_adjoint_field_scaling(sim), rtol=1e-12)

    def test_port_gradients_sum_to_chain_rule(self):
        # Synthetic device: T(p) = T + J p, so dT[i, l]/dp = J[i, l, :].
        target = torch.rand(3, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
        loss_fn = lambda T: ((T - target) ** 2).sum() + (T[0] * T[2]).sum()
        ctx, T = self._ctx(loss_fn)
        J = np.random.default_rng(4).normal(size=(3, 7, 5))
        total = sum(TransmissionMatrixFOM(ctx, i).fom_gradient_wavelength_integral(J[i].T, self.wl)
                    for i in range(3))
        p = torch.zeros(5, dtype=torch.float64, requires_grad=True)
        Tp = torch.tensor(T) + torch.einsum("ilk,k->il", torch.tensor(J), p)
        (dLdp,) = torch.autograd.grad(loss_fn(Tp), p)
        np.testing.assert_allclose(total, -dLdp.numpy(), rtol=1e-10)

    def test_only_master_reports_the_loss(self):
        ctx, _ = self._ctx(lambda T: T.sum())
        self.assertTrue(TransmissionMatrixFOM(ctx, 0).is_master)
        self.assertEqual(TransmissionMatrixFOM(ctx, 2).get_fom(None), 0.0)

    def test_accept_hook_runs_once_per_iteration_and_survives_deepcopy(self):
        calls = []

        class Target:
            def on_accept(self):
                calls.append(1)

        target = Target()
        opt = ScipyOptimizer(max_iter=5, method="L-BFGS-B", pgtol=1e-12, ftol=1e-15)
        opt.add_accept_hook(target.on_accept)
        opt = copy.deepcopy(opt)  # lumopt deep-copies the optimizer of a SuperOptimization
        n_fom = []

        def fom(x):
            n_fom.append(1)
            return -float(np.sum((x - 0.3) ** 2))  # lumopt maximises

        opt.initialize(start_params=np.full(4, 0.9), callable_fom=fom,
                       callable_jac=lambda x: -2 * (x - 0.3),
                       bounds=np.array([[0.0, 1.0]] * 4), plotting_function=None)
        opt.run()
        self.assertEqual(len(calls), opt.iteration)
        self.assertGreaterEqual(len(n_fom), len(calls))


    def test_engine_selection_and_ini_detection(self):
        import os, tempfile, warnings
        from adjointorch.lumerical import check_global_gpu_mode, configure_engine
        script = "addrect;addfdtd;set('dimension','3D');"
        gpu = configure_engine(script, gpu=True)
        self.assertLess(gpu.index("addfdtd;"), gpu.index('setresource("FDTD", "GPU", true)'))
        self.assertIn("express mode", gpu)
        self.assertIn('setresource("FDTD", "GPU", false)', configure_engine(script, gpu=False))
        with self.assertRaises(ValueError):
            configure_engine(gpu, gpu=False)
        with tempfile.TemporaryDirectory() as d:
            ini = os.path.join(d, "FDTD Solutions.ini")
            for text, expected in [("[General]\nFDTD\\GPU-mode=true\n", True), ("GPU-mode=true\n", True),
                                   ("FDTD\\GPU-mode=false\n", False)]:
                with open(ini, "w") as f:
                    f.write(text)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.assertEqual(check_global_gpu_mode(ini), expected, text)


if __name__ == "__main__":
    unittest.main()
