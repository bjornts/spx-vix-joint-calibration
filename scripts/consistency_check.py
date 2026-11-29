"""Model-free consistency of the two markets: do SPX and VIX options agree on E[VIX_T^2]?

    uv run python scripts/consistency_check.py

For a VIX expiry T, two model-free prices of the same quantity:

  SPX side:  E[VIX_T^2] = (1/D) int_T^{T+D} xi_0(t) dt      (forward variance from SPX strips)
  VIX side:  E[VIX_T^2] = F^2 + 2 int_0^F P(K) dK + 2 int_F^inf C(K) dK   (Carr-Madan on VIX options)

Any arbitrage-free model with continuous paths reproduces the SPX side by construction (xi_0 is
its input). If the VIX side differs, no such model can match the VIX future and the VIX smile
together: the gap is a floor on VIX fit quality that has nothing to do with the model.

The VIX side integrates quoted OTM prices over the listed strikes only (no tail extrapolation),
at bid, mid and ask. Writes reports/consistency.csv and prints a summary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from spxvix.data.config import CLEAN, ROOT
from spxvix.models import calibrate_mc as cm
from spxvix.models.quintic_ou import VIX_WINDOW


def second_moment(g: pd.DataFrame, F: float, col: str) -> float:
    g = g.sort_values("strike")
    return float(np.sqrt(F**2 + 2 * np.trapezoid((g[col] / g.DF).to_numpy(), g.strike.to_numpy())))


def one_date(d) -> list[dict]:
    m = cm.load_market_day(CLEAN, d, n_vix_expiries=4)
    v = pd.read_parquet(CLEAN / "vix_surface.parquet", filters=[("date", "==", pd.Timestamp(d))])
    v = v[v.root == "VIX"]
    rows = []
    for j, r in enumerate(m.vix_fut.itertuples()):
        g = v[v.expiry_key == r.expiry_key]
        if len(g) < 8:
            continue
        spx = 100 * np.sqrt(m.xi0.integral(r.tau, r.tau + VIX_WINDOW) / VIX_WINDOW)
        rows.append({"date": d, "expiry": r.expiry_key, "rank": j + 1, "days": r.tau * 365, "F": r.F, "spx": spx,
                     **{f"vix_{c}": second_moment(g, r.F, c) for c in ("bid", "mid", "ask")},
                     "n_strikes": len(g), "k_max_over_F": g.strike.max() / r.F})
    return rows


if __name__ == "__main__":
    f = pd.read_parquet(CLEAN / "date_flags.parquet")
    rows = []
    for d in f.loc[~f.any_flag, "date"].sort_values():
        try:
            rows += one_date(d)
        except Exception as e:  # noqa: BLE001
            print(f"{d.date()}: skipped ({type(e).__name__}: {e})")
    df = pd.DataFrame(rows)
    df["gap"] = df.spx - df.vix_mid                  # < 0: VIX options price more variance of VIX than SPX allows
    df["below_bid"] = df.spx < df.vix_bid
    df["above_ask"] = df.spx > df.vix_ask
    df.to_csv(ROOT / "reports" / "consistency.csv", index=False)
    print(f"{df.date.nunique()} dates, {len(df)} date-expiry pairs")
    print(f"SPX side below VIX bid: {100 * df.below_bid.mean():.0f}%   inside bid-ask: "
          f"{100 * (~df.below_bid & ~df.above_ask).mean():.0f}%   above ask: {100 * df.above_ask.mean():.0f}%")
    print("gap (SPX - VIX mid, vol pts) by expiry rank:")
    print(df.groupby("rank").agg(days=("days", "median"), gap_p10=("gap", lambda x: x.quantile(0.1)),
                                 gap_med=("gap", "median"), gap_p90=("gap", lambda x: x.quantile(0.9)),
                                 below_bid=("below_bid", "mean"), above_ask=("above_ask", "mean")).round(2))
    print("median gap by year:")
    print(df.assign(year=pd.to_datetime(df.date).dt.year).groupby("year").gap.median().round(2))
