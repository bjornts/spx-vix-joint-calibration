"""Batched simulator and surrogate plumbing."""

import numpy as np
import torch

from spxvix.data.black import implied_vol
from spxvix.models.batched import price_grid_batch
from spxvix.models.forward_variance import ForwardVariance
from spxvix.models.quintic_ou import QuinticParams, price_spx, simulate_paths
from spxvix.surrogate import grid as G

XI = np.linspace(0.02, 0.04, G.N_XI)


def _iv(price, ks):
    T = G.TAUS[None, :, None] * np.ones_like(ks)
    return implied_vol(price, 1.0, np.exp(ks), T, ks >= 0)


def test_batched_matches_single_pricer():
    B = 32
    alpha = np.tile([0.05, 1.0, 0.2, 0.05], (B, 1))
    xi = np.tile(XI, (B, 1))
    ks = G.log_strike_grid(xi)
    p, se, _ = price_grid_batch(np.full(B, -0.7), np.full(B, -0.1), np.full(B, 1 / 52), alpha,
                                G.XI_KNOTS, xi, G.TAUS, ks, n_paths=8192, seed=1)
    iv = _iv(p, ks)[:, 3]  # tau = 30d; k identical across the batch (same xi)
    ref = price_spx(QuinticParams(-0.7, -0.1, 1 / 52, (0.05, 1.0, 0.2, 0.05)), G.to_forward_variance(XI),
                    np.array([G.TAUS[3]]), ks[0, 3], n_paths=200_000, seed=2)
    noise = np.sqrt(iv.var(axis=0) / B + ref.iv_stderr[0] ** 2)
    assert np.all(np.abs(iv.mean(axis=0) - ref.iv[0]) < 4 * noise + 1e-3)


def test_tiny_a0_has_no_spurious_ito_drift():
    """Regression: with a0 -> 0, g_0(0) = sqrt(xi)/a0; a left-point Ito correction
    produced raw forward errors of up to 38,600%."""
    p = QuinticParams(rho=-0.5, H=-0.25, eps=np.exp(-4.4), alpha=(np.exp(-8.5), 1.0, np.exp(3.0), np.exp(-0.2)))
    r = price_spx(p, G.to_forward_variance(XI), G.TAUS[[0, 3, 9]], np.array([0.0]), n_paths=20_000)
    assert np.abs(r.forward_err).max() < 0.05


def test_endpoint_g_keeps_variance_unbiased_at_short_maturity():
    """Regression: midpoint g_0 for sigma biased E[int sigma^2] low by 14% at 7 days."""
    p = QuinticParams(-0.65, -0.1, 1 / 52, (0.01, 1.0, 0.214, 0.227))
    fv = G.to_forward_variance(XI)
    V = simulate_paths(p, fv, np.array([7 / 365]), n_paths=200_000, seed=3)["V"].numpy()[0]
    target = fv.integral(0.0, 7 / 365)
    assert abs(V.mean() - target) < 4 * V.std() / np.sqrt(V.size) + 5e-3 * target


def test_project_xi_preserves_total_variance():
    fv = ForwardVariance(np.array([0.03, 0.1, 0.3, 1.0]), np.array([0.02, 0.05, 0.03, 0.04]))
    xi = G.project_xi(fv)
    np.testing.assert_allclose(G.total_var(xi[None], G.XI_KNOTS)[0], fv.integral(0.0, G.XI_KNOTS), rtol=1e-12)


def test_strike_grid_is_standardised():
    ks = G.log_strike_grid(np.tile(XI, (3, 1)))
    assert ks.shape == (3, len(G.TAUS), len(G.Z))
    w = G.total_var(XI[None])[0]
    np.testing.assert_allclose(ks[0, :, -1], G.Z[-1] * np.sqrt(w))
