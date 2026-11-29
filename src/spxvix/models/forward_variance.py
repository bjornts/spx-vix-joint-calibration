"""Forward variance curve xi_0(t): the model's only input from the term structure.

xi_0(t) = d/dT [ total implied variance of a variance swap to T ].
We read it off the market model-free: for each SPX expiry the Cboe/variance-swap
strip gives total variance w(T); xi_0 is piecewise constant between expiries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ForwardVariance:
    """Piecewise-constant xi_0: value xi[i] on (t[i-1], t[i]], t[-1] = 0; flat beyond t[-1]."""

    t: np.ndarray    # increasing knot times (years), t[0] > 0
    xi: np.ndarray   # forward variances (annualised, variance units, > 0)

    @staticmethod
    def flat(var: float) -> "ForwardVariance":
        return ForwardVariance(np.array([100.0]), np.array([var]))

    def __call__(self, s) -> np.ndarray:
        i = np.searchsorted(self.t, np.asarray(s, float), side="left")
        return self.xi[np.minimum(i, len(self.xi) - 1)]

    def integral(self, a, b) -> np.ndarray:
        """int_a^b xi_0(s) ds, vectorised in a and b."""
        knots = np.concatenate([[0.0], self.t])
        cum = np.concatenate([[0.0], np.cumsum(self.xi * np.diff(knots))])

        def W(x):
            x = np.asarray(x, float)
            i = np.minimum(np.searchsorted(self.t, x, side="left"), len(self.xi) - 1)
            return cum[i] + self.xi[i] * (x - knots[i])

        return W(b) - W(a)

    @staticmethod
    def from_total_variance(tau: np.ndarray, w: np.ndarray, floor: float = 1e-4) -> "ForwardVariance":
        """Bootstrap from total variances w(tau). Calendar arbitrage (decreasing w) is
        removed by a running maximum; xi is floored to stay strictly positive."""
        o = np.argsort(tau)
        tau, w = np.asarray(tau, float)[o], np.maximum.accumulate(np.asarray(w, float)[o])
        knots = np.concatenate([[0.0], tau])
        dw = np.diff(np.concatenate([[0.0], w]))
        xi = np.maximum(dw / np.diff(knots), floor)
        return ForwardVariance(tau, xi)


def market_forward_variance(spx_strip: pd.DataFrame, spx_fwd: pd.DataFrame, date,
                            min_days: float = 5.0, max_years: float = 2.0,
                            min_gap_days: float = 3.0) -> ForwardVariance:
    """xi_0 for one date from the cleaned SPX data (variance-swap strip per expiry).

    spx_strip: OTM quotes (date, expiry_key, strike, cp, mid); spx_fwd: forwards table.
    Uses AM monthlies and Friday PM expiries only (see vix_replication.cboe_expiry_mask).
    """
    from ..data.vix_replication import cboe_expiry_mask, slice_variance

    date = pd.Timestamp(date)
    f = spx_fwd[(spx_fwd.date == date) & (spx_fwd.method != "none")]
    f = f[cboe_expiry_mask(f) & (f.tau * 365 >= min_days) & (f.tau <= max_years)].sort_values("tau")
    s = spx_strip[spx_strip.date == date]
    groups = dict(tuple(s.groupby("expiry_key")))
    taus, ws = [], []
    for r in f.itertuples():
        sl = groups.get(r.expiry_key)
        if sl is None:
            continue
        v = slice_variance(sl, r.F, r.DF, r.tau)
        if np.isfinite(v) and v > 0:
            taus.append(r.tau)
            ws.append(v * r.tau)
    if len(taus) < 2:
        raise ValueError(f"not enough expiries to build xi_0 on {date.date()}")
    # Knots closer than min_gap make xi_0 = dw/dtau explode on quote noise (an AM and
    # a PM expiry on the same day are 0.27 days apart). Walk back from the longest
    # expiry and keep a knot only if it is >= min_gap before the last kept one; this
    # keeps the PM (later, more liquid) expiry of each such pair.
    df = pd.DataFrame({"tau": taus, "w": ws}).sort_values("tau")
    keep, last = [], np.inf
    for i in range(len(df) - 1, -1, -1):
        if last - df.tau.iloc[i] >= min_gap_days / 365:
            keep.append(i)
            last = df.tau.iloc[i]
    df = df.iloc[sorted(keep)]
    return ForwardVariance.from_total_variance(df.tau.to_numpy(), df.w.to_numpy())
