import unittest
import warnings

import numpy as np
import torch

import adjointorch as at
from adjointorch import models

PORTS = [at.Port("a"), at.Port("b"), at.Port("c", "Backward")]


class ContextTests(unittest.TestCase):
    def test_gradient_of_quadratic(self):
        T0 = np.random.default_rng(0).random((3, 5))
        ctx = at.TorchFOMContext(lambda T: ((T - torch.tensor(T0)) ** 2).sum(), PORTS)
        T = T0 + 0.1
        loss = ctx.compute(T)
        self.assertAlmostEqual(loss, 15 * 0.01)
        np.testing.assert_allclose(ctx.grad_T, 2 * (T - T0))
        np.testing.assert_allclose(ctx.dfom_dT(1), -2 * (T - T0)[1])

    def test_compute_does_not_touch_decoder(self):
        dec = models.UnrolledReconstructor(models.SpectralDAE(5, 8), n_iter=2).double()
        x = torch.rand(4, 5, dtype=torch.float64)
        trainer = at.JointTrainer(torch.optim.SGD(dec.parameters(), lr=1e-3))
        ctx = at.TorchFOMContext(lambda T: models.reconstruction_loss(T, x, dec), PORTS, trainer=trainer)
        before = [p.detach().clone() for p in dec.parameters()]
        T = np.random.default_rng(1).random((3, 5))
        l1 = ctx.compute(T)
        l2 = ctx.compute(T)
        self.assertEqual(l1, l2)  # objective is fixed during a line search
        for p, q in zip(before, dec.parameters()):
            self.assertTrue(torch.equal(p, q))
            self.assertIsNone(q.grad)
        with ctx.frozen():
            ctx.on_accept()
        self.assertEqual(trainer.n_updates, 0)
        ctx.on_accept()
        self.assertEqual(trainer.n_updates, 1)
        self.assertLess(ctx.compute(T), l1)

    def test_failure_returns_penalty(self):
        ctx = at.TorchFOMContext(lambda T: T.sum(), PORTS, nonfinite_penalty=7.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(ctx.compute(np.zeros((3, 4))), 7.0)
            np.testing.assert_array_equal(ctx.grad_T, 0)
            self.assertEqual(ctx.compute(np.full((3, 4), np.nan)), 7.0)

    def test_shape_and_port_validation(self):
        ctx = at.TorchFOMContext(lambda T: T.sum(), PORTS)
        with self.assertRaises(ValueError):
            ctx.compute(np.ones((2, 4)))
        with self.assertRaises(ValueError):
            at.TorchFOMContext(lambda T: T.sum(), [at.Port("a"), at.Port("a")])
        with self.assertRaises(ValueError):
            at.Port("a", "Sideways")

    def test_optional_clipping(self):
        ctx = at.TorchFOMContext(lambda T: 100 * T.sum(), PORTS, grad_T_max_norm=1.0)
        ctx.compute(np.ones((3, 4)))
        self.assertAlmostEqual(np.linalg.norm(ctx.grad_T), 1.0)

    def test_ridge_loss_gradient_matches_finite_difference(self):
        x = torch.rand(6, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        ctx = at.TorchFOMContext(lambda T: models.ridge_loss(T, x), PORTS)
        T = np.random.default_rng(2).random((3, 5))
        ctx.compute(T)
        g = ctx.grad_T.copy()
        eps = 1e-6
        for idx in [(0, 0), (1, 3), (2, 4)]:
            Tp, Tm = T.copy(), T.copy()
            Tp[idx] += eps
            Tm[idx] -= eps
            fd = (ctx.compute(Tp) - ctx.compute(Tm)) / (2 * eps)
            self.assertAlmostEqual(fd, g[idx], places=6)


if __name__ == "__main__":
    unittest.main()
