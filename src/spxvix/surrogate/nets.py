"""Surrogate networks: a grid MLP baseline and a DeepONet.

Inputs u = (theta scaled to [-1, 1] on the calibration box, standardised log xi_0).
Both predict log implied vol; the DeepONet also takes the query point
y = (scaled log tau, z) and can be evaluated at any market (tau, k).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..models.calibrate_mc import LOWER, UPPER
from . import grid as G

LOG_TAU_MIN, LOG_TAU_MAX = np.log(G.TAUS[0]), np.log(G.TAUS[-1])


def mlp(n_in, n_out, width, depth, act=nn.SiLU):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), act()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class InputScaler(nn.Module):
    """theta -> [-1, 1] on the box; log xi -> standardised with training stats."""

    def __init__(self, logxi_mean, logxi_std):
        super().__init__()
        self.register_buffer("lo", torch.tensor(LOWER, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(UPPER, dtype=torch.float32))
        self.register_buffer("m", torch.tensor(logxi_mean, dtype=torch.float32))
        self.register_buffer("s", torch.tensor(logxi_std, dtype=torch.float32))

    def forward(self, theta, xi):
        t = 2 * (theta - self.lo) / (self.hi - self.lo) - 1
        x = (torch.log(xi) - self.m) / self.s
        return torch.cat([t, x], dim=-1)


def scale_query(tau, z):
    """(tau years, z) -> trunk input in roughly [-1, 1]^2."""
    lt = 2 * (torch.log(tau) - LOG_TAU_MIN) / (LOG_TAU_MAX - LOG_TAU_MIN) - 1
    return torch.stack([lt, z / 3.5], dim=-1)


class GridMLP(nn.Module):
    kind = "grid_mlp"

    def __init__(self, scaler: InputScaler, width=256, depth=4):
        super().__init__()
        self.scaler = scaler
        self.net = mlp(G.N_THETA + G.N_XI, len(G.TAUS) * len(G.Z), width, depth)
        nn.init.constant_(self.net[-1].bias, float(np.log(0.2)))  # start at a 20% vol

    def forward(self, theta, xi):
        """-> log iv on the fixed grid, (B, nT, nZ)."""
        return self.net(self.scaler(theta, xi)).view(-1, len(G.TAUS), len(G.Z))


class DeepONet(nn.Module):
    kind = "deeponet"

    def __init__(self, scaler: InputScaler, width=256, depth=4, p=128):
        super().__init__()
        self.scaler = scaler
        self.branch = mlp(G.N_THETA + G.N_XI, p, width, depth)
        self.trunk = mlp(2, p, width // 2, depth, act=nn.Tanh)
        self.bias = nn.Parameter(torch.full((1,), float(np.log(0.2))))

    def forward(self, theta, xi, tau, z):
        """theta (B,6), xi (B,nk); tau, z: (B, M) query points -> log iv (B, M)."""
        b = self.branch(self.scaler(theta, xi))                 # (B, p)
        t = self.trunk(scale_query(tau, z))                     # (B, M, p)
        return torch.einsum("bp,bmp->bm", b, t) + self.bias

    def on_grid(self, theta, xi):
        """Training path: the query grid is shared by the whole batch, so run the
        trunk once on the 170 grid points instead of B x 170 times."""
        B = theta.shape[0]
        tt, zz = np.meshgrid(G.TAUS, G.Z, indexing="ij")
        tau = torch.tensor(tt.ravel(), dtype=theta.dtype, device=theta.device)
        z = torch.tensor(zz.ravel(), dtype=theta.dtype, device=theta.device)
        t = self.trunk(scale_query(tau, z))                     # (M, p)
        b = self.branch(self.scaler(theta, xi))                 # (B, p)
        return (b @ t.T + self.bias).view(B, len(G.TAUS), len(G.Z))
