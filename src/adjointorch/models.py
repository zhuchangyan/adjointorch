"""Reusable differentiable decoders and losses for reconstructive spectrometers.

Everything here is optional: any ``loss_fn(T) -> scalar`` works with
:class:`~adjointorch.context.TorchFOMContext`.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.LeakyReLU(0.1)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(x)))


class SpectralDAE(nn.Module):
    """Residual MLP denoiser acting on spectra of length ``n``."""

    def __init__(self, n: int, hidden: int = 128, n_blocks: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n, hidden), nn.LeakyReLU(0.1))
        self.body = nn.Sequential(*[ResidualBlock(hidden) for _ in range(n_blocks)])
        self.decoder = nn.Linear(hidden, n)

    def forward(self, x):
        return self.decoder(self.body(self.encoder(x)))


class UnrolledReconstructor(nn.Module):
    """Physics-informed decoder: ``x0 = T^T y``, then ``n_iter`` times
    ``z = x - alpha T^T (T x - y)``; ``x = prior(z)``.

    ``T`` enters every data-consistency step, so ``dL/dT`` contains both how
    the hardware encodes the spectrum and how the decoder uses the hardware.
    """

    def __init__(self, prior: nn.Module, n_iter: int = 8, step_size: float = 1.0):
        super().__init__()
        self.prior = prior
        self.n_iter = int(n_iter)
        self.step_size = float(step_size)

    def forward(self, T: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # T: (m, n), y: (batch, m) -> (batch, n)
        x = y @ T
        for _ in range(self.n_iter):
            z = x - self.step_size * ((x @ T.T - y) @ T)
            x = self.prior(z)
        return x


def measure(T: torch.Tensor, spectra: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Detector readings ``y = x T^T (+ noise)`` for spectra of shape (batch, n)."""
    y = spectra @ T.T
    return y if noise is None else y + noise


def reconstruction_loss(
    T: torch.Tensor,
    spectra: torch.Tensor,
    decoder: nn.Module,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mean-squared reconstruction error of ``decoder(T, y)`` against ``spectra``.

    Pass a fixed ``noise`` tensor for a deterministic objective (recommended
    with L-BFGS); resample it in the loss for stochastic training.
    """
    spectra = spectra.to(T.dtype)
    if noise is not None:
        noise = noise.to(T.dtype)
    x_hat = decoder(T, measure(T, spectra, noise))
    return torch.mean((x_hat - spectra) ** 2)


def ridge_loss(T: torch.Tensor, spectra: torch.Tensor, noise: Optional[torch.Tensor] = None,
               gamma: float = 1e-3) -> torch.Tensor:
    """Reconstruction error of the closed-form ridge decoder
    ``x = (T^T T + 2 gamma I)^-1 T^T y``, a linear, parameter-free baseline."""
    spectra = spectra.to(T.dtype)
    y = measure(T, spectra, None if noise is None else noise.to(T.dtype))
    n = T.shape[1]
    A = T.T @ T + 2 * gamma * torch.eye(n, dtype=T.dtype, device=T.device)
    x_hat = torch.linalg.solve(A, (y @ T).T).T
    return torch.mean((x_hat - spectra) ** 2)
