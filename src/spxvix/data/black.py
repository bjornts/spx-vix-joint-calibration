"""Black-76 pricing and a robust vectorised implied-vol solver.

Everything works on *undiscounted* forward prices: price_undisc = price / DF.
Inputs broadcast; outputs are float arrays with NaN where the price is outside
static no-arbitrage bounds (no implied vol exists).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _undisc_price(F, K, s, is_call):
    """Undiscounted Black price for total stdev s = vol*sqrt(tau) > 0.

    Calls and puts are evaluated directly (not via parity) so OTM wings keep full
    relative precision.
    """
    d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    call = F * ndtr(d1) - K * ndtr(d2)
    put = K * ndtr(-d2) - F * ndtr(-d1)
    return np.where(is_call, call, put)


def black_price(F, K, tau, vol, is_call, df=1.0):
    """Discounted Black-76 price. tau in years, vol annualised."""
    F, K, tau, vol, is_call, df = np.broadcast_arrays(
        np.asarray(F, float), np.asarray(K, float), np.asarray(tau, float),
        np.asarray(vol, float), np.asarray(is_call, bool), np.asarray(df, float),
    )
    s = vol * np.sqrt(np.maximum(tau, 0.0))
    intrinsic = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = _undisc_price(F, K, np.where(s > 0, s, 1.0), is_call)
    return df * np.where(s > 0, p, intrinsic)


def implied_vol(price, F, K, tau, is_call, df=1.0, s_max=8.0, n_iter=52):
    """Implied Black vol by vectorised bisection on total stdev s in (0, s_max].

    Bisection is unconditionally convergent because the price is strictly
    increasing in s; 52 halvings of [0, 8] give |ds| < 2e-15 (machine precision).
    Returns NaN when the undiscounted price is not strictly inside
    (intrinsic, upper bound), i.e. when no implied vol exists.
    """
    price, F, K, tau, is_call, df = np.broadcast_arrays(
        np.asarray(price, float), np.asarray(F, float), np.asarray(K, float),
        np.asarray(tau, float), np.asarray(is_call, bool), np.asarray(df, float),
    )
    p = price / df
    intrinsic = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    upper = np.where(is_call, F, K)
    ok = np.isfinite(p) & (tau > 0) & (p > intrinsic) & (p < upper) & (F > 0) & (K > 0)

    # Work only on valid entries; dummy-safe values elsewhere.
    Fv, Kv, pv, cv = (np.where(ok, x, y) for x, y in ((F, 1.0), (K, 1.0), (p, 0.1), (is_call, True)))
    lo = np.zeros(p.shape)
    hi = np.full(p.shape, s_max)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            above = _undisc_price(Fv, Kv, mid, cv) > pv
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid)
    s = 0.5 * (lo + hi)
    ok &= s < s_max * (1.0 - 1e-9)  # pinned at the upper bracket => no solution
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, s / np.sqrt(np.where(tau > 0, tau, 1.0)), np.nan)


def greeks(F, K, tau, vol, is_call):
    """Forward delta (dPrice_undisc/dF) and undiscounted vega (per 1.00 of vol)."""
    F, K, tau, vol, is_call = np.broadcast_arrays(
        np.asarray(F, float), np.asarray(K, float), np.asarray(tau, float),
        np.asarray(vol, float), np.asarray(is_call, bool),
    )
    sq = np.sqrt(np.maximum(tau, 0.0))
    s = vol * sq
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / s + 0.5 * s
        delta = np.where(is_call, ndtr(d1), ndtr(d1) - 1.0)
        vega = F * np.exp(-0.5 * d1 * d1) / _SQRT_2PI * sq
    return delta, vega
