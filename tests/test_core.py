"""Unit tests for the numerical core: IV solver, parity forwards, VIX replication.

All tests use synthetic Black prices with known F, DF and vol, so any error is ours.
"""

import numpy as np
import pandas as pd
import pytest

from spxvix.data.black import black_price, greeks, implied_vol
from spxvix.data.forwards import implied_forward
from spxvix.data.vix_replication import slice_variance

RNG = np.random.default_rng(0)


def test_iv_round_trip_wide_grid():
    n = 20_000
    F = RNG.uniform(500, 6000, n)
    k = RNG.uniform(-1.0, 0.5, n)            # log-moneyness, deep put wing included
    K = F * np.exp(k)
    tau = RNG.uniform(2 / 365, 3.0, n)
    vol = RNG.uniform(0.05, 1.5, n)
    is_call = K >= F                          # OTM side, as in the pipeline
    df = np.exp(-0.05 * tau)
    px = black_price(F, K, tau, vol, is_call, df)
    iv = implied_vol(px, F, K, tau, is_call, df)
    # Only where the price carries information above double precision noise.
    _, vega = greeks(F, K, tau, vol, is_call)
    informative = (px > 1e-6 * F) & (vega > 1e-8 * F)
    assert informative.mean() > 0.9
    np.testing.assert_allclose(iv[informative], vol[informative], rtol=0, atol=1e-8)


def test_iv_nan_outside_arbitrage_bounds():
    F, K, tau = 100.0, 90.0, 0.5
    assert np.isnan(implied_vol(9.0, F, K, tau, True))     # below intrinsic
    assert np.isnan(implied_vol(100.0, F, K, tau, True))   # at upper bound
    assert np.isnan(implied_vol(0.0, F, K, tau, False))    # zero OTM put
    assert np.isfinite(implied_vol(1.0, F, K, tau, False))


def _synthetic_slice(F, DF, tau, vol, strikes, half_spread=0.05):
    rows = []
    for cp, is_call in (("C", True), ("P", False)):
        px = black_price(F, strikes, tau, vol, is_call, DF)
        for K, p in zip(strikes, px):
            rows.append({"strike": K, "cp": cp, "bid": max(p - half_spread, 0.0), "ask": p + half_spread})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("tau,expect", [(0.02, "zero_curve"), (1.0, "box")])
def test_parity_forward_recovers_truth(tau, expect):
    F_true, r_true = 4123.45, 0.045
    DF_true = np.exp(-r_true * tau)
    sl = _synthetic_slice(F_true, DF_true, tau, 0.2, np.arange(3500, 4800, 25.0))
    # Curve DF deliberately off by 50bp: the box method must ignore it.
    res = implied_forward(sl, tau, df_curve=np.exp(-(r_true + 0.005) * tau))
    assert res.method == expect
    assert res.band_ok and res.F_lo <= F_true <= res.F_hi
    tol = 0.05 if expect == "box" else 0.6  # zero-curve case carries the 50bp DF error
    assert abs(res.F - F_true) < tol
    if expect == "box":
        assert abs(res.implied_rate - r_true) < 1e-4


def test_vix_replication_flat_vol():
    """Under flat Black vol the model-free variance equals vol^2 (up to strike truncation)."""
    F, DF, tau, vol = 4000.0, np.exp(-0.04 * 30 / 365), 30 / 365, 0.20
    strikes = np.arange(1500, 6000, 5.0)
    is_call = strikes >= F
    mid = black_price(F, strikes, tau, vol, is_call, DF)
    otm = pd.DataFrame({"strike": strikes, "cp": np.where(is_call, "C", "P"), "mid": mid})
    v = slice_variance(otm, F, DF, tau)
    assert abs(np.sqrt(v) - vol) < 5e-4
