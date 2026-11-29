"""Is the SPX-vs-VIX gap in E[VIX_T^2] real, or an artefact of how we build the SPX side?

    uv run python scripts/gap_investigation.py            # every 6th clean date (~64 dates)
    uv run python scripts/gap_investigation.py --every 1  # all dates

The SPX side of consistency_check.py is a difference of two model-free total variances,
E[VIX_T^2] = (w(T + D) - w(T)) / D, each from an option strip. This script rebuilds the strips
from the raw quotes in several ways and asks which, if any, closes the gap to the VIX side:

  base      what the pipeline uses: mid prices, quotes with a positive bid
  bid, ask  the same strikes priced at bid and at ask; the no-arbitrage band for the forward
            variance is [(w_bid(T+D) - w_ask(T)) / D, (w_ask(T+D) - w_bid(T)) / D]
  zero_bid  adds OTM quotes with a zero bid at half their ask (the Cboe rule drops them)
  tails     adds flat-vol extrapolation beyond the last quoted strike on both sides
  dense     replaces the discrete Cboe sum by a fine integral of interpolated implied vols
            (strike-discretisation check), plus the flat-vol tails

Writes reports/gap_investigation.csv and prints a summary by VIX expiry rank.
"""

from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd

pd.set_option("display.width", 250, "display.max_columns", 30)

from spxvix.data.black import black_price, implied_vol
from spxvix.data.clean import clean
from spxvix.data.config import CLEAN, RAW, ROOT, SPECS
from spxvix.data.vix_replication import cboe_expiry_mask, slice_variance
from spxvix.models.quintic_ou import VIX_WINDOW

MIN_GAP = 3.0 / 365


def tail_variance(F, DF, tau, K_edge, iv_edge, side: str, n: int = 4000) -> float:
    """(2/tau) int price(K)/K^2 dK beyond the last quoted strike, at that strike's implied vol."""
    if not np.isfinite(iv_edge) or iv_edge <= 0:
        return 0.0
    K = np.geomspace(F * 1e-4, K_edge, n) if side == "put" else np.geomspace(K_edge, F * 20, n)
    p = black_price(F, K, tau, np.full(n, iv_edge), np.full(n, side == "call"))
    return float(2.0 / tau * np.trapezoid(p / K**2, K))


def dense_variance(sl, F, DF, tau) -> float:
    """Log-contract variance from implied vols interpolated linearly in log-strike, integrated
    on a fine grid, with flat-vol tails. sl: OTM quotes with strike, cp, mid."""
    sl = sl.sort_values("strike")
    K = sl.strike.to_numpy()
    is_call = (sl.cp == "C").to_numpy()
    iv = implied_vol(sl.mid.to_numpy(), F, K, np.full(len(K), tau), is_call, DF)
    ok = np.isfinite(iv)
    if ok.sum() < 6:
        return np.nan
    K, iv = K[ok], iv[ok]
    Kd = np.geomspace(F * 1e-4, F * 20, 20000)
    ivd = np.interp(np.log(Kd), np.log(K), iv)             # flat beyond the ends
    p = black_price(F, Kd, tau, ivd, Kd >= F)              # undiscounted OTM price
    return float(2.0 / tau * np.trapezoid(p / Kd**2, Kd))


def strips(rows: pd.DataFrame, fwd: pd.DataFrame) -> pd.DataFrame:
    """Total variance w = sigma^2 * tau per eligible expiry, under every construction."""
    out = []
    is_call = rows.cp == "C"
    otm = np.where(is_call, rows.strike >= rows.F, rows.strike < rows.F)
    rows = rows[otm & (rows.reason != "duplicate")]
    groups = dict(tuple(rows.groupby("expiry_key")))
    f = fwd[(fwd.method != "none") & cboe_expiry_mask(fwd) & (fwd.tau * 365 >= 5) & (fwd.tau <= 2.0)]
    for r in f.sort_values("tau").itertuples():
        g = groups.get(r.expiry_key)
        if g is None:
            continue
        base = g[g.reason.isin(["", "wide_spread", "deep_otm"])]
        if len(base) < 8:
            continue
        v = {"base": slice_variance(base, r.F, r.DF, r.tau)}
        for col in ("bid", "ask"):
            v[col] = slice_variance(base.assign(mid=base[col]), r.F, r.DF, r.tau)
        zb = g[(g.reason == "no_bid") & (g.ask > 0)]
        both = pd.concat([base, zb.assign(mid=0.5 * zb.ask)])
        v["zero_bid"] = slice_variance(both, r.F, r.DF, r.tau)
        b = base.sort_values("strike")
        lo, hi = b.iloc[0], b.iloc[-1]
        iv_lo = implied_vol(np.array([lo.mid]), r.F, np.array([lo.strike]), np.array([r.tau]), np.array([False]), r.DF)[0]
        iv_hi = implied_vol(np.array([hi.mid]), r.F, np.array([hi.strike]), np.array([r.tau]), np.array([True]), r.DF)[0]
        v["tails"] = v["base"] + tail_variance(r.F, r.DF, r.tau, lo.strike, iv_lo, "put") \
            + tail_variance(r.F, r.DF, r.tau, hi.strike, iv_hi, "call")
        v["dense"] = dense_variance(base, r.F, r.DF, r.tau)
        out.append({"expiry_key": r.expiry_key, "tau": r.tau, "n": len(base), "n_zero_bid": len(zb),
                    "kmin": lo.strike / r.F, "kmax": hi.strike / r.F, **{k: x * r.tau for k, x in v.items()}})
    return pd.DataFrame(out)


def knots(st: pd.DataFrame) -> pd.DataFrame:
    """Same knot thinning as market_forward_variance: keep expiries >= 3 days apart, walking back."""
    st = st[np.isfinite(st.base) & (st.base > 0)].sort_values("tau")
    keep, last = [], np.inf
    for i in range(len(st) - 1, -1, -1):
        if last - st.tau.iloc[i] >= MIN_GAP:
            keep.append(i)
            last = st.tau.iloc[i]
    return st.iloc[sorted(keep)]


def xi0_variant(date, col: str = "zero_bid"):
    """Forward variance curve for one date from the raw quotes, under one strip construction.
    col="base" reproduces the pipeline's curve; col="zero_bid" also values SPX options that show
    no bid, at half their ask. Uses SPX quotes only: no VIX price enters."""
    from spxvix.models.forward_variance import ForwardVariance

    d = pd.Timestamp(date)
    raw = pd.read_parquet(RAW / f"spx_options_{d.year}.parquet")
    zero = pd.read_parquet(RAW / "zero_curve.parquet")
    zero["date"] = pd.to_datetime(zero["date"])
    all_rows, _, fwd = clean(raw[raw.date == d], zero[zero.date == d], SPECS["SPX"])
    st = knots(strips(all_rows, fwd))
    st = st[np.isfinite(st[col]) & (st[col] > 0)]
    return ForwardVariance.from_total_variance(st.tau.to_numpy(), st[col].to_numpy())


def w_at(st: pd.DataFrame, col: str, t: float) -> float:
    return float(np.interp(t, np.concatenate([[0.0], st.tau]), np.concatenate([[0.0], st[col]])))


def one_date(d, raw, zero, cons) -> list[dict]:
    all_rows, _, fwd = clean(raw[raw.date == d], zero[zero.date == d], SPECS["SPX"])
    st = knots(strips(all_rows, fwd))
    rows = []
    for c in cons[cons.date == d].itertuples():
        T = c.days / 365
        vol = lambda a, b: 100 * np.sqrt(max((w_at(st, a, T + VIX_WINDOW) - w_at(st, b, T)) / VIX_WINDOW, 0))  # noqa: E731
        rows.append({"date": d, "rank": c.rank, "days": c.days, "F": c.F, "pipeline": c.spx,
                     "vix_bid": c.vix_bid, "vix_mid": c.vix_mid, "vix_ask": c.vix_ask,
                     **{k: vol(k, k) for k in ("base", "zero_bid", "tails", "dense")},
                     "band_lo": vol("bid", "ask"), "band_hi": vol("ask", "bid")})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=6)
    a = ap.parse_args()
    cons = pd.read_csv(ROOT / "reports" / "consistency.csv", parse_dates=["date"])
    dates = sorted(cons.date.unique())[:: a.every]
    zero = pd.read_parquet(RAW / "zero_curve.parquet")
    zero["date"] = pd.to_datetime(zero["date"])
    rows, year, raw = [], None, None
    for d in dates:
        d = pd.Timestamp(d)
        if d.year != year:
            year = d.year
            raw = pd.concat([pd.read_parquet(f) for f in glob.glob(str(RAW / f"spx_options_{year}.parquet"))])
        rows += one_date(d, raw, zero, cons)
        print(d.date(), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "reports" / "gap_investigation.csv", index=False)
    for k in ("pipeline", "base", "zero_bid", "tails", "dense"):
        df[f"gap_{k}"] = df[k] - df.vix_mid
    df["vix_inside_spx_band"] = (df.vix_mid >= df.band_lo) & (df.vix_mid <= df.band_hi)
    df["band_width"] = df.band_hi - df.band_lo
    print(f"\n{df.date.nunique()} dates, {len(df)} date-expiry pairs. Median gap to VIX mid (vol pts), by expiry rank:")
    print(df.groupby("rank").agg(days=("days", "median"), **{k: (f"gap_{k}", "median") for k in
                                                              ("pipeline", "base", "zero_bid", "tails", "dense")},
                                 spx_band_width=("band_width", "median"),
                                 vix_inside_spx_band=("vix_inside_spx_band", "mean")).round(2))
    print("\nshare of pairs with the SPX side still below the VIX bid:")
    print({k: round(float((df[k] < df.vix_bid).mean()), 2) for k in ("base", "zero_bid", "tails", "dense")})
