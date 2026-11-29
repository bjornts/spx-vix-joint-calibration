"""Quintic OU SPX pricer batched over parameter sets, for surrogate training data.

Same scheme as quintic_ou.simulate_paths (exact OU, trapezoid + Ito correction,
conditional MC, moment matching), vectorised over a batch of B parameter sets with
their own xi_0 curves, so one GPU pass prices B whole surfaces.

Shapes: B parameter sets, N paths each, uniform time step dt, xi_0 piecewise
constant on shared knots (right edges, years).
"""

from __future__ import annotations

import numpy as np
import torch

from .quintic_ou import std_normal_moments


def _p2_coeffs_batch(alpha: np.ndarray) -> np.ndarray:
    """alpha (B, 4) for powers (0,1,3,5) -> coefficients of p^2, (B, 11)."""
    B = alpha.shape[0]
    c = np.zeros((B, 6))
    c[:, 0], c[:, 1], c[:, 3], c[:, 5] = alpha.T
    out = np.zeros((B, 11))
    for i in range(6):
        for j in range(6):
            out[:, i + j] += c[:, i] * c[:, j]
    return out


def mean_p2_batch(alpha: np.ndarray, var: np.ndarray) -> np.ndarray:
    """E[p(X)^2], X ~ N(0, var). alpha (B,4), var (B,) or (S, B) -> same shape as var."""
    c = _p2_coeffs_batch(alpha)
    mu = std_normal_moments(10)
    var = np.asarray(var, float)
    return sum(c[:, j] * mu[j] * var ** (j / 2) for j in range(0, 11, 2))


def xi_on_grid(xi_knots_t: np.ndarray, xi_vals: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Piecewise-constant xi_0 (B, nk) on right-edge knots, evaluated at times s (S,) -> (S, B)."""
    i = np.minimum(np.searchsorted(xi_knots_t, s, side="left"), len(xi_knots_t) - 1)
    return xi_vals[:, i].T


def price_grid_batch(rho, H, eps, alpha, xi_knots_t, xi_vals, taus, log_strikes,
                     n_paths: int = 8192, steps_per_year: int = 1460, seed: int = 0,
                     device: str = "cpu", dtype=torch.float64):
    """OTM prices on a per-sample grid.

    rho, H, eps: (B,); alpha: (B, 4); xi_vals: (B, nk) on knots xi_knots_t (nk,);
    taus: (nT,) years, each a multiple of 1/steps_per_year;
    log_strikes: (B, nT, nZ) k = ln(K/F) per sample and maturity.
    Returns price (B, nT, nZ) float64 numpy, stderr (B, nT, nZ), forward_err (B, nT).
    """
    rho, H, eps = (np.asarray(x, float) for x in (rho, H, eps))
    alpha = np.asarray(alpha, float)
    B = len(rho)
    dt = 1.0 / steps_per_year
    steps = np.rint(np.asarray(taus) * steps_per_year).astype(int)
    assert np.allclose(steps / steps_per_year, taus), "taus must lie on the time grid"
    n_steps = int(steps.max())

    kappa = (0.5 - H) / eps
    nu = eps ** (H - 0.5)
    xvar = lambda t: nu**2 * (-np.expm1(-2 * kappa * t)) / (2 * kappa)  # noqa: E731
    decay = np.exp(-kappa * dt)
    var_I = xvar(dt)
    beta = nu * (-np.expm1(-kappa * dt)) / kappa / dt
    resid = np.sqrt(np.maximum(var_I - beta**2 * dt, 0.0))

    t_left = np.arange(n_steps) * dt
    xi_step = xi_on_grid(xi_knots_t, xi_vals, t_left + 0.5 * dt)                 # (S, B)
    # Endpoint g_0 for sigma itself keeps E[g^2 p(X_t)^2] = xi_0 exact at every node (so
    # E[V] is unbiased). The Ito correction uses midpoint g_0: when a0 -> 0, g_0(t) ~
    # 1/sqrt(t) near 0 (Var X_0 = 0), and g_0(0) * p'(X_0) = sqrt(xi)/a0 injects a huge
    # spurious drift (measured: forward errors up to 38,600%).
    g = np.sqrt(xi_step / mean_p2_batch(alpha, xvar(t_left[:, None] * np.ones(B))))
    g_r = np.sqrt(xi_step / mean_p2_batch(alpha, xvar((t_left[:, None] + dt) * np.ones(B))))
    g_m = np.sqrt(xi_step / mean_p2_batch(alpha, xvar((t_left[:, None] + 0.5 * dt) * np.ones(B))))

    T = lambda a: torch.as_tensor(np.asarray(a, float), dtype=dtype, device=device)  # noqa: E731
    gT, grT, gmT = T(g), T(g_r), T(g_m)
    a0, a1, a3, a5 = (T(alpha[:, i])[:, None] for i in range(4))
    decayT, betaT, residT, nuT = (T(x)[:, None] for x in (decay, beta, resid, nu))
    sq = float(np.sqrt(dt))

    gen = torch.Generator(device=device if device != "mps" else "mps").manual_seed(seed)
    half = n_paths // 2
    X = torch.zeros(B, n_paths, dtype=dtype, device=device)
    A = torch.zeros_like(X)
    V = torch.zeros_like(X)
    rec = {}
    want = set(steps.tolist())
    for j in range(n_steps):
        z = torch.randn(2, B, half, generator=gen, dtype=dtype, device=device)
        z = torch.cat([z, -z], dim=2)
        dW = sq * z[0]
        x2 = X * X
        p = a0 + X * (a1 + x2 * (a3 + a5 * x2))
        dp = a1 + x2 * (3 * a3 + 5 * a5 * x2)
        Xn = decayT * X + betaT * dW + residT * z[1]
        xn2 = Xn * Xn
        pn = a0 + Xn * (a1 + xn2 * (a3 + a5 * xn2))
        dpn = a1 + xn2 * (3 * a3 + 5 * a5 * xn2)
        s0 = gT[j][:, None] * p
        s1 = grT[j][:, None] * pn
        A = A + 0.5 * (s0 + s1) * dW - 0.25 * nuT * dt * gmT[j][:, None] * (dp + dpn)
        V = V + 0.5 * (s0 * s0 + s1 * s1) * dt
        X = Xn
        if j + 1 in want:
            rec[j + 1] = (A, V)

    # Payoff mixture in float64 on CPU: OTM Black prices K N(-d2) - S N(-d1) cancel
    # catastrophically in float32 in the wings (measured: 0.5 vol pt median bias).
    rec = {s: (a.cpu().double(), v.cpu().double()) for s, (a, v) in rec.items()}
    device, dtype = "cpu", torch.float64
    rhoT = T(rho)[:, None]
    nT, nZ = log_strikes.shape[1], log_strikes.shape[2]
    price = np.empty((B, nT, nZ))
    se = np.empty_like(price)
    ferr = np.empty((B, nT))
    ndtr = torch.special.ndtr
    for i, s in enumerate(steps):
        A_, V_ = rec[int(s)]
        S = torch.exp(rhoT * A_ - 0.5 * rhoT**2 * V_)
        m = S.mean(dim=1, keepdim=True)
        ferr[:, i] = (m[:, 0] - 1.0).cpu().double().numpy()
        S = (S / m)[:, :, None]
        v = ((1 - rhoT**2) * V_).clamp(min=1e-30)[:, :, None]
        K = torch.exp(T(log_strikes[:, i, :]))[:, None, :]
        sv = torch.sqrt(v)
        d1 = (torch.log(S / K) + 0.5 * v) / sv
        d2 = d1 - sv
        is_call = K >= 1.0
        pay = torch.where(is_call, S * ndtr(d1) - K * ndtr(d2), K * ndtr(-d2) - S * ndtr(-d1))
        price[:, i] = pay.mean(dim=1).cpu().double().numpy()
        se[:, i] = (pay.std(dim=1) / np.sqrt(n_paths)).cpu().double().numpy()
    return price, se, ferr
