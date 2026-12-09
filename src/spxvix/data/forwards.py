"""Forward and discount-factor extraction from put-call parity.

Never trust the vendor forward. For each (date, expiry) slice:

    C_mid(K) - P_mid(K) = DF * (F - K)

* "box": for longer expiries, weighted least squares of (C - P) on K across
  near-ATM strikes gives both DF (minus the slope) and F. This is the rate the
  options themselves imply (the box rate), which is what the desk actually funds at.
* "zero_curve": for short expiries the slope is too noisy to identify DF, and DF
  barely matters there, so we take DF from the zero curve and F as the median of
  K + (C - P)/DF over the strikes nearest the money.

We also report a no-arbitrage band for F: from each pair,
    K + (C_bid - P_ask)/DF  <=  F  <=  K + (C_ask - P_bid)/DF,
intersected across pairs. An empty band means the quotes are mutually
inconsistent (stale quote or bad DF) and the slice is flagged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ForwardResult:
    F: float
    DF: float
    method: str          # "box" | "zero_curve" | "none"
    n_pairs: int
    F_lo: float          # no-arb band, NaN if empty
    F_hi: float
    band_ok: bool
    implied_rate: float  # continuously compounded, from DF


NO_FORWARD = ForwardResult(np.nan, np.nan, "none", 0, np.nan, np.nan, False, np.nan)


def parity_pairs(slice_df: pd.DataFrame) -> pd.DataFrame:
    """Strikes quoted with a valid two-sided market on both the call and the put."""
    good = slice_df[(slice_df.bid > 0) & (slice_df.ask > slice_df.bid)]
    c = good[good.cp == "C"].set_index("strike")[["bid", "ask"]]
    p = good[good.cp == "P"].set_index("strike")[["bid", "ask"]]
    c = c[~c.index.duplicated()]
    p = p[~p.index.duplicated()]
    pairs = c.merge(p, left_index=True, right_index=True, suffixes=("_c", "_p")).reset_index()
    pairs["m"] = 0.5 * (pairs.bid_c + pairs.ask_c) - 0.5 * (pairs.bid_p + pairs.ask_p)
    pairs["spr"] = (pairs.ask_c - pairs.bid_c) + (pairs.ask_p - pairs.bid_p)
    return pairs


def implied_forward(
    slice_df: pd.DataFrame,
    tau: float,
    df_curve: float,
    *,
    n_near: int = 12,
    min_box_pairs: int = 6,
    min_box_tau: float = 60 / 365,
    max_rate_gap: float = 0.03,
    allow_box: bool = True,
) -> ForwardResult:
    pairs = parity_pairs(slice_df)
    if len(pairs) < 2 or not np.isfinite(df_curve):
        return NO_FORWARD

    # Near-the-money pairs: smallest |C - P|.
    near = pairs.reindex(pairs.m.abs().sort_values().index).head(n_near)

    method, DF, F = "zero_curve", df_curve, np.nan
    if allow_box and tau >= min_box_tau and len(near) >= min_box_pairs:
        w = 1.0 / np.maximum(near.spr.to_numpy(), 1e-6) ** 2
        X = np.column_stack([np.ones(len(near)), -near.strike.to_numpy()])
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], near.m.to_numpy() * sw, rcond=None)
        a, b = coef
        if b > 0:
            r_box = -np.log(b) / tau
            r_curve = -np.log(df_curve) / tau
            if abs(r_box - r_curve) <= max_rate_gap:
                method, DF, F = "box", b, a / b

    if method == "zero_curve":
        k3 = near.head(3)
        F = float(np.median(k3.strike + k3.m / DF))

    lo = (near.strike + (near.bid_c - near.ask_p) / DF).max()
    hi = (near.strike + (near.ask_c - near.bid_p) / DF).min()
    band_ok = bool(lo <= hi)
    return ForwardResult(
        F=float(F), DF=float(DF), method=method, n_pairs=int(len(near)),
        F_lo=float(lo) if band_ok else np.nan, F_hi=float(hi) if band_ok else np.nan,
        band_ok=band_ok, implied_rate=float(-np.log(DF) / tau),
    )


def zero_curve_df(curve: pd.DataFrame, days: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """DF from an OptionMetrics zero curve for one date.

    curve: columns ['days', 'rate'] with rate in percent, continuously compounded
    (OptionMetrics convention). Linear in days, flat extrapolation.
    """
    c = curve.sort_values("days")
    r = np.interp(days, c.days.to_numpy(float), c.rate.to_numpy(float)) / 100.0
    return np.exp(-r * tau)
