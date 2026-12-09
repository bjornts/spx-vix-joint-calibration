"""Rebuild the VIX from our own SPX surface and compare it with the official close.

This is the end-to-end test of the pipeline: if forwards, discount factors,
maturities or quotes are wrong, the replicated VIX misses the published index.

Cboe methodology (white paper), per expiry T:
    sigma^2(T) = (2/T) * sum_i dK_i / K_i^2 * Q(K_i) / DF  -  (1/T) * (F/K0 - 1)^2
with Q = OTM mid (average of call and put at K0, the first strike <= F),
then linear interpolation of total variance sigma^2*T to 30 days.

Simplifications versus Cboe, both second-order: we use the strikes that survive
our cleaning (Cboe stops after two consecutive zero bids), and calendar-day
maturities with our settlement clock rather than minutes-to-expiry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

THIRTY_DAYS = 30.0 / 365.0


def slice_variance(sl: pd.DataFrame, F: float, DF: float, tau: float) -> float:
    """Model-free variance for one expiry. sl: OTM-side quotes with strike, cp, mid."""
    if not (np.isfinite(F) and np.isfinite(DF) and tau > 0):
        return np.nan
    below = sl.strike[sl.strike <= F]
    if below.empty:
        return np.nan
    K0 = below.max()
    puts = sl[(sl.cp == "P") & (sl.strike <= K0)].set_index("strike").mid
    calls = sl[(sl.cp == "C") & (sl.strike >= K0)].set_index("strike").mid
    q = pd.concat([puts[puts.index < K0], calls[calls.index > K0]])
    at = [x for x in (puts.get(K0), calls.get(K0)) if x is not None and np.isfinite(x)]
    if not at or len(q) < 4:
        return np.nan
    q.loc[K0] = float(np.mean(at))
    q = q[~q.index.duplicated()].sort_index()
    K = q.index.to_numpy(float)
    dK = np.empty_like(K)
    dK[1:-1] = 0.5 * (K[2:] - K[:-2])
    dK[0], dK[-1] = K[1] - K[0], K[-1] - K[-2]
    var = (2.0 / tau) * np.sum(dK / K**2 * q.to_numpy() / DF) - (F / K0 - 1.0) ** 2 / tau
    return float(var)


def cboe_expiry_mask(fwd: pd.DataFrame) -> pd.Series:
    """Expiries eligible for the VIX: AM-settled monthlies, plus PM weeklies that
    expire on the last trading day of their week (Friday, or Thursday when Friday
    is a holiday, detected as: no Friday expiry listed that week on that date).

    This matters: Mon/Wed/Thu dailies interpolated in calendar time across a
    weekend or holiday misallocate variance (12 Mar 2020: 3 vol pts of error).
    """
    ex = pd.to_datetime(fwd.expiry_key.str[:10])
    am = fwd.expiry_key.str.endswith("_AM")
    wd = ex.dt.day_of_week
    week = ex.dt.to_period("W-SUN")
    has_fri = (wd == 4).groupby([fwd.date, week]).transform("any")
    return am | (wd == 4) | ((wd == 3) & ~has_fri)


def replicate_vix(otm: pd.DataFrame, fwd: pd.DataFrame, min_days: float = 7.0,
                  cboe_expiries: bool = True) -> pd.DataFrame:
    """otm: SPX OTM quotes (date, expiry_key, strike, cp, mid).
    fwd: one row per (date, expiry_key) with F, DF, tau.
    Returns one row per date: vix_synth, plus the bracketing expiries used.
    """
    out = []
    groups = dict(tuple(otm.groupby(["date", "expiry_key"])))
    if cboe_expiries:
        fwd = fwd[cboe_expiry_mask(fwd)]
    for date, f in fwd.groupby("date"):
        f = f[f.tau * 365 >= min_days].sort_values("tau")
        rows = []
        for r in f.itertuples():
            sl = groups.get((date, r.expiry_key))
            if sl is None:
                continue
            v = slice_variance(sl, r.F, r.DF, r.tau)
            if np.isfinite(v) and v > 0:
                rows.append((r.tau, v * r.tau, r.expiry_key))
        if not rows:
            continue
        t = np.array([x[0] for x in rows])
        w = np.array([x[1] for x in rows])
        lo = np.where(t <= THIRTY_DAYS)[0]
        hi = np.where(t > THIRTY_DAYS)[0]
        if len(lo) and len(hi):
            i, j = lo[-1], hi[0]
            w30 = w[i] + (w[j] - w[i]) * (THIRTY_DAYS - t[i]) / (t[j] - t[i])
            used = (rows[i][2], rows[j][2])
        else:  # no bracket: nearest expiry, flat variance (flagged)
            i = int(np.argmin(np.abs(t - THIRTY_DAYS)))
            w30 = w[i] / t[i] * THIRTY_DAYS
            used = (rows[i][2], None)
        out.append({"date": date, "vix_synth": 100.0 * np.sqrt(w30 / THIRTY_DAYS),
                    "near": used[0], "next": used[1], "bracketed": used[1] is not None})
    return pd.DataFrame(out)
