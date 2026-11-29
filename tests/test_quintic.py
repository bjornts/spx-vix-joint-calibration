"""Validation of the quintic OU simulator and VIX quadrature.

Each test checks an exact identity or a known limit, so a failure means a bug,
not a modelling disagreement.
"""

import numpy as np
import pandas as pd
import pytest

from spxvix.data.vix_replication import slice_variance
from spxvix.models.forward_variance import ForwardVariance
from spxvix.models.quintic_ou import (VIX_WINDOW, QuinticParams, mean_p2, price_spx, price_vix,
                                      simulate_paths, std_normal_moments, vix2_poly)

# Close to the parameters reported in the quintic OU paper (from memory); used as a
# realistic test point, not as a calibration.
P = QuinticParams(rho=-0.65, H=-0.1, eps=1 / 52, alpha=(0.01, 1.0, 0.214, 0.227))
XI = ForwardVariance(np.array([0.1, 0.5, 2.0]), np.array([0.02, 0.03, 0.04]))  # upward term structure
MATS = np.array([7, 30, 91, 182]) / 365


def _central(r, n_sd):
    sd = 0.2 * np.sqrt(r.maturities)[:, None]
    return np.abs(r.log_strikes)[None, :] < n_sd * sd


def test_constant_p_is_black_scholes_exact_at_zero_rho():
    """p = const => sigma_t = sqrt(xi_0) deterministic. With rho = 0, S_eff = 1 on every
    path, so conditional MC is exact: a flat 20% smile to machine precision."""
    p = QuinticParams(rho=0.0, H=0.1, eps=0.05, alpha=(1.0, 0.0, 0.0, 0.0))
    r = price_spx(p, ForwardVariance.flat(0.04), MATS, np.linspace(-0.5, 0.3, 33), n_paths=2_000)
    m = _central(r, 5.0)
    np.testing.assert_allclose(r.iv[m], 0.2, atol=1e-9)


def test_constant_p_is_black_scholes_within_mc_error():
    """Same with rho = -0.7: now S_eff is random, so flat only up to MC error."""
    p = QuinticParams(rho=-0.7, H=0.1, eps=0.05, alpha=(1.0, 0.0, 0.0, 0.0))
    r = price_spx(p, ForwardVariance.flat(0.04), MATS, np.linspace(-0.5, 0.3, 33), n_paths=200_000)
    m = _central(r, 2.5)
    assert np.all(np.abs(r.iv[m] - 0.2) < 4 * r.iv_stderr[m] + 1e-4)


def test_martingale_and_variance_normalisation():
    """Euler: E[S_T] = F exactly in discrete time. Both schemes: E[int sigma^2] = int xi_0."""
    sim = simulate_paths(P, XI, MATS, n_paths=200_000, seed=1, scheme="euler")
    S = np.exp(P.rho * sim["A"].numpy() - 0.5 * P.rho**2 * sim["V"].numpy())
    se = S.std(axis=1) / np.sqrt(S.shape[1])
    assert np.all(np.abs(S.mean(axis=1) - 1.0) < 4 * se)
    for scheme in ("euler", "trapezoid"):
        V = simulate_paths(P, XI, MATS, n_paths=200_000, seed=2, scheme=scheme)["V"].numpy()
        target = XI.integral(0.0, MATS)
        se_v = V.std(axis=1) / np.sqrt(V.shape[1])
        assert np.all(np.abs(V.mean(axis=1) - target) < 4 * se_v + 5e-3 * target)


def test_trapezoid_forward_error_is_first_order():
    """The trapezoid scheme trades exact martingality for accuracy; its raw forward
    error must shrink ~linearly in dt (it is removed by moment matching)."""
    k = np.array([0.0])
    e = [np.abs(price_spx(P, XI, MATS[1:2], k, n_paths=200_000, steps_per_year=365 * s, seed=4)
                .forward_err).max() for s in (1, 4)]
    assert e[1] < 0.5 * e[0]


def test_zero_correlation_symmetric_smile():
    p = QuinticParams(rho=0.0, H=P.H, eps=P.eps, alpha=P.alpha)
    k = np.linspace(-0.3, 0.3, 13)
    r = price_spx(p, XI, MATS, k, n_paths=20_000)
    np.testing.assert_allclose(r.iv, r.iv[:, ::-1], atol=1e-9)


def test_skew_sign_follows_rho_and_mc_error_small():
    k = np.array([-0.05, 0.0, 0.05])
    for rho, sign in ((-0.65, -1), (0.65, 1)):
        p = QuinticParams(rho=rho, H=P.H, eps=P.eps, alpha=P.alpha)
        r = price_spx(p, XI, MATS[1:], k, n_paths=50_000)
        assert np.all(sign * (r.iv[:, 2] - r.iv[:, 0]) > 0)
        assert np.nanmax(r.iv_stderr) < 3e-3  # conditional MC: < 0.3 vol pts at 50k paths


def test_time_step_convergence():
    """Default (trapezoid, 4 steps/day) vs 16 steps/day: within MC noise."""
    k = np.linspace(-0.2, 0.1, 7)
    a = price_spx(P, XI, MATS[1:], k, n_paths=300_000, seed=3)
    b = price_spx(P, XI, MATS[1:], k, n_paths=300_000, steps_per_year=365 * 16, seed=3)
    d = np.abs(a.iv - b.iv)
    noise = np.sqrt(a.iv_stderr**2 + b.iv_stderr**2)
    assert np.nanmean(d) < 2e-3 and np.all(d[np.isfinite(d)] < 4 * noise[np.isfinite(d)] + 1e-3)


def test_vix2_tower_property():
    """E[VIX_T^2] = (1/window) int_T^{T+window} xi_0: exact, by polynomial moments."""
    for T in (0.02, 0.1, 0.4):
        b = vix2_poly(P, XI, T)
        mom = std_normal_moments(10) * P.x_var(T) ** (np.arange(11) / 2)
        lhs = float(b @ mom)
        rhs = float(XI.integral(T, T + VIX_WINDOW)) / VIX_WINDOW
        assert abs(lhs / rhs - 1) < 1e-10


def test_vix2_poly_against_conditional_mc():
    """Closed-form conditional expectation vs brute-force sampling of X_t | X_T = x."""
    rng = np.random.default_rng(7)
    T, x = 0.1, 0.8
    b = vix2_poly(P, XI, T)
    z, w = np.polynomial.legendre.leggauss(40)
    t = T + 0.5 * VIX_WINDOW * (z + 1)
    w = 0.5 * VIX_WINDOW * w
    u = t - T
    m = x * np.exp(-P.kappa * u)
    Y = m[:, None] + np.sqrt(P.x_var(u))[:, None] * rng.standard_normal((len(t), 400_000))
    pY = P.alpha[0] + P.alpha[1] * Y + P.alpha[2] * Y**3 + P.alpha[3] * Y**5
    g2 = XI(t) / mean_p2(P.alpha, P.x_var(t))
    per_node = w * g2 / VIX_WINDOW
    mc = float(np.sum(per_node * (pY**2).mean(axis=1)))
    se = float(np.sqrt(np.sum((per_node * (pY**2).std(axis=1)) ** 2) / pY.shape[1]))
    exact = float(np.polynomial.polynomial.polyval(x, b))
    assert abs(mc - exact) < 4 * se


def test_vix_future_quadrature_vs_simulated_state():
    T = 30 / 365
    r = price_vix(P, XI, T, np.array([20.0]))
    sim = simulate_paths(P, XI, np.array([T]), n_paths=400_000, seed=11)
    vix = 100 * np.sqrt(np.maximum(np.polynomial.polynomial.polyval(sim["X"].numpy()[0], vix2_poly(P, XI, T)), 0))
    assert abs(vix.mean() - r.future) < 4 * vix.std() / np.sqrt(vix.size)
    assert r.future < 100 * np.sqrt(XI.integral(T, T + VIX_WINDOW) / VIX_WINDOW)  # Jensen


def test_vix_smile_slopes_up():
    T = 30 / 365
    f = price_vix(P, XI, T, np.array([15.0])).future
    r = price_vix(P, XI, T, f * np.array([0.9, 1.0, 1.3, 1.6]))
    assert np.all(np.diff(r.iv) > 0)


def test_spx_strip_reproduces_vix0():
    """Cross-module identity, exact per sample: the Cboe strip of the model's own SPX
    prices equals E_sample[-2 ln S_T]/T from the *same* paths, which is
    mean(-2 rho A + V)/T + 2 ln(mean S_eff)/T. Ties the MC pricer to the data code
    with no Monte Carlo noise; the population check (E[V] = int xi_0) is in the
    normalisation test."""
    T = 30 / 365
    k = np.arange(-3.0, 1.5, 0.0025)
    for scheme in ("euler", "trapezoid"):
        r = price_spx(P, XI, np.array([T]), k, n_paths=100_000, seed=5, scheme=scheme)
        sim = simulate_paths(P, XI, np.array([T]), n_paths=100_000, seed=5, scheme=scheme)
        A, V = sim["A"].numpy()[0], sim["V"].numpy()[0]
        m = np.mean(np.exp(P.rho * A - 0.5 * P.rho**2 * V))
        target = (np.mean(-2 * P.rho * A + V) + 2 * np.log(m)) / T
        K = np.exp(k)
        otm = pd.DataFrame({"strike": K, "cp": np.where(K >= 1.0, "C", "P"), "mid": r.price[0]})
        v = slice_variance(otm, 1.0, 1.0, T)
        assert abs(100 * np.sqrt(v) - 100 * np.sqrt(target)) < 0.01  # vol points
