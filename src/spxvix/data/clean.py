"""Turn raw OptionMetrics rows into a calibration-ready OTM implied-vol surface.

Principles:
1. Recompute everything that matters (forward, DF, maturity, IVs) from quotes;
   vendor fields are kept only for cross-checks.
2. Every dropped row gets exactly one reason code (the first rule it fails),
   so the QA report accounts for 100% of the raw data.
3. Static-arbitrage problems are *flagged*, not silently removed: whether to
   drop them is a modelling decision.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .black import greeks, implied_vol
from .config import (AM_SETTLE_HOUR_ET, DAYS_PER_YEAR, PM_SETTLE_HOUR_ET,
                     QUOTE_HOUR_ET, UnderlyingSpec)
from .forwards import implied_forward, zero_curve_df

REASONS = ["duplicate", "no_bid", "crossed_locked", "too_short", "too_long",
           "no_forward", "itm", "wide_spread", "iv_fail", "deep_otm"]


def standardize(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    df = pd.DataFrame({
        "underlying": name,
        "date": pd.to_datetime(raw["date"]),
        "exdate": pd.to_datetime(raw["exdate"]),
        "cp": raw["cp_flag"].str.upper(),
        "strike": raw["strike_price"].astype(float) / 1000.0,  # OptionMetrics stores K x 1000
        "bid": raw["best_bid"].astype(float),
        "ask": raw["best_offer"].astype(float),
    })
    for c in ("optionid", "volume", "open_interest", "impl_volatility", "symbol", "expiry_indicator"):
        if c in raw:
            df[c] = raw[c].to_numpy()
    df["root"] = df["symbol"].str.split().str[0] if "symbol" in df else name

    am = raw["am_settlement"].fillna(0).astype(int).to_numpy() == 1 if "am_settlement" in raw \
        else np.zeros(len(df), bool)
    # Pre-2015 AM SPX expiries are dated Saturday; the settlement print is Friday's open.
    sat = df.exdate.dt.day_of_week.to_numpy() == 5
    settle_date = df.exdate.where(~(am & sat), df.exdate - pd.Timedelta(days=1))
    hour = np.where(am, AM_SETTLE_HOUR_ET, PM_SETTLE_HOUR_ET)
    df["settle"] = np.where(am, "AM", "PM")
    df["days"] = (settle_date - df.date).dt.days.astype(float)
    df["tau"] = (df.days + (hour - QUOTE_HOUR_ET) / 24.0) / DAYS_PER_YEAR
    df["expiry_key"] = settle_date.dt.strftime("%Y-%m-%d") + "_" + df.settle
    df["mid"] = 0.5 * (df.bid + df.ask)
    return df


def _mark(reason: pd.Series, mask, code: str) -> None:
    m = (reason == "") & np.asarray(mask, bool)
    reason[m] = code


def compute_forwards(df: pd.DataFrame, zero: pd.DataFrame, spec: UnderlyingSpec) -> pd.DataFrame:
    curves = dict(tuple(zero.groupby("date")))
    rows = []
    for (date, key), sl in df.groupby(["date", "expiry_key"], sort=False):
        tau, days = float(sl.tau.iloc[0]), float(sl.days.iloc[0])
        curve = curves.get(date)
        df_curve = float(zero_curve_df(curve, np.array([days]), np.array([tau]))[0]) \
            if curve is not None and tau > 0 else np.nan
        r = implied_forward(sl, tau, df_curve, allow_box=spec.allow_box_rate)
        roots = sl["root"].dropna().unique()
        rows.append({"underlying": spec.name, "date": date, "expiry_key": key,
                     "root": roots[0] if len(roots) == 1 else "/".join(sorted(roots)),
                     "tau": tau, "days": days, "DF_curve": df_curve, **r.__dict__})
    return pd.DataFrame(rows)


def flag_static_arbitrage(out: pd.DataFrame) -> pd.Series:
    """Tradable vertical/butterfly arbitrage on bid/ask, per slice, in call space.

    Puts are mapped to calls by parity (C = P + DF*(F-K)); the affine term
    cancels inside butterflies, so F/DF errors cannot create false positives there.
    """
    flag = pd.Series(False, index=out.index)
    adj = np.where(out.cp == "P", out.DF * (out.F - out.strike), 0.0)
    cb, ca = out.bid + adj, out.ask + adj
    for _, idx in out.groupby(["date", "expiry_key"]).groups.items():
        o = out.loc[idx].sort_values("strike")
        if len(o) < 3:
            continue
        K = o.strike.to_numpy()
        b, a = cb[o.index].to_numpy(), ca[o.index].to_numpy()
        ii = o.index.to_numpy()
        # Vertical: buying C(K_i) at ask must cost >= selling C(K_{i+1}) at bid.
        v = a[:-1] < b[1:] - 1e-9
        flag[ii[:-1][v]] = True
        flag[ii[1:][v]] = True
        # Butterfly: lam*C(K1) + (1-lam)*C(K3) - C(K2) >= 0 with lam=(K3-K2)/(K3-K1).
        lam = (K[2:] - K[1:-1]) / (K[2:] - K[:-2])
        cost = lam * a[:-2] + (1 - lam) * a[2:] - b[1:-1]
        flag[ii[1:-1][cost < -1e-9]] = True
    return flag


def clean(raw: pd.DataFrame, zero: pd.DataFrame, spec: UnderlyingSpec):
    """Returns (all_rows_with_reason, clean_rows, forwards)."""
    df = standardize(raw, spec.name).reset_index(drop=True)
    reason = pd.Series("", index=df.index, dtype=object)

    key = ["date", "exdate", "cp", "strike", "root"]
    _mark(reason, df.duplicated(key, keep="first"), "duplicate")
    _mark(reason, ~(df.bid > 0), "no_bid")
    _mark(reason, ~(df.ask > df.bid), "crossed_locked")
    _mark(reason, df.days < spec.min_days, "too_short")
    _mark(reason, df.days > spec.max_days, "too_long")

    fwd = compute_forwards(df[reason == ""], zero, spec)
    df = df.merge(fwd[["date", "expiry_key", "F", "DF", "method", "band_ok"]],
                  on=["date", "expiry_key"], how="left")
    reason.index = df.index
    _mark(reason, ~np.isfinite(df.F) | ~np.isfinite(df.DF), "no_forward")

    is_call = (df.cp == "C").to_numpy()
    otm = np.where(is_call, df.strike >= df.F, df.strike < df.F)
    _mark(reason, ~otm, "itm")
    _mark(reason, (df.ask - df.bid) / df.mid > spec.max_rel_spread, "wide_spread")

    live = (reason == "").to_numpy()
    for col, px in (("iv_bid", df.bid), ("iv_mid", df.mid), ("iv_ask", df.ask)):
        df[col] = np.nan
        df.loc[live, col] = implied_vol(px[live], df.F[live], df.strike[live], df.tau[live],
                                        is_call[live], df.DF[live])
    _mark(reason, live & ~np.isfinite(df.iv_mid), "iv_fail")

    delta, vega = greeks(df.F, df.strike, df.tau, df.iv_mid, is_call)
    df["delta"], df["vega"] = delta, vega
    _mark(reason, (reason == "") & (np.abs(delta) < spec.min_abs_delta), "deep_otm")

    df["k"] = np.log(df.strike / df.F)
    df["iv_spread"] = df.iv_ask - df.iv_bid  # NaN when bid IV undefined
    df["reason"] = reason.to_numpy()

    out = df[df.reason == ""].copy()
    out["arb_flag"] = flag_static_arbitrage(out)
    cols = ["underlying", "date", "root", "exdate", "settle", "expiry_key", "days", "tau",
            "cp", "strike", "k", "bid", "ask", "mid", "F", "DF", "method", "band_ok",
            "iv_bid", "iv_mid", "iv_ask", "iv_spread", "delta", "vega", "arb_flag",
            "volume", "open_interest", "impl_volatility", "optionid"]
    out = out[[c for c in cols if c in out]].sort_values(["date", "tau", "strike"]).reset_index(drop=True)
    return df, out, fwd
