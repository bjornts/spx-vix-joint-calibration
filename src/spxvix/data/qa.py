"""Data-quality report: every number here is a test the data must pass.

Checks:
* Accounting: raw rows -> reason codes -> clean rows, per underlying.
* Forwards: method mix, parity-band failures, box rate vs zero curve.
* Vendor cross-checks: our IV vs OptionMetrics IV; our F vs OptionMetrics F.
* End-to-end: VIX rebuilt from our SPX surface vs the official VIX close.
* Static arbitrage: flagged quotes; ATM calendar (total variance) violations.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .clean import REASONS
from .vix_replication import replicate_vix


def _q(x, qs=(0.5, 0.95)):
    x = pd.Series(x).dropna()
    return {f"p{int(q * 100)}": float(x.quantile(q)) for q in qs} | {"n": int(len(x))} if len(x) else {"n": 0}


def accounting(all_rows: pd.DataFrame) -> pd.DataFrame:
    t = all_rows.assign(reason=all_rows.reason.replace("", "kept")).groupby(["underlying", "reason"]).size()
    t = t.unstack(0).reindex(["kept"] + REASONS).fillna(0).astype(int)
    t.loc["total"] = t.sum()
    return t


def atm_calendar_violations(clean: pd.DataFrame) -> dict:
    """ATM total variance w = iv^2 * tau must be non-decreasing in tau (same settlement style).
    A violation counts only if it exceeds the bid-ask uncertainty in w."""
    res = []
    for (u, d), g in clean.groupby(["underlying", "date"]):
        pts = []
        for key, sl in g.groupby("expiry_key"):
            sl = sl.sort_values("k")
            if sl.k.min() > 0 or sl.k.max() < 0 or len(sl) < 2:
                continue
            iv = np.interp(0.0, sl.k, sl.iv_mid)
            spr = np.interp(0.0, sl.k, sl.iv_spread.fillna(sl.iv_spread.median()))
            t = sl.tau.iloc[0]
            pts.append((t, iv * iv * t, 2 * iv * spr * t / 2))  # dw ~ 2 iv d(iv) t, half spread
        pts.sort()
        for (t1, w1, e1), (t2, w2, e2) in zip(pts, pts[1:]):
            if w2 < w1 - (e1 + e2):
                res.append({"underlying": u, "date": d, "tau1": t1, "tau2": t2, "dw": w2 - w1})
    return {"n_violations": len(res), "examples": res[:10]}


def build_report(results: dict, closes: pd.DataFrame, vendor_fwd: pd.DataFrame | None,
                 snapshot_tol_bps: float = 50.0, vix_tol: float = 1.5) -> dict:
    """results: {name: (all_rows, clean, fwd)}; closes: date, spx_close, vix_close."""
    vix_close = closes[["date", "vix_close"]].dropna()
    rep: dict = {}
    all_rows = pd.concat([r[0] for r in results.values()], ignore_index=True)
    rep["accounting"] = accounting(all_rows).to_dict()

    rep["forwards"] = {}
    for name, (_, clean, fwd) in results.items():
        f = fwd[fwd.method != "none"]
        box = f[f.method == "box"]
        rep["forwards"][name] = {
            "slices": int(len(fwd)),
            "method_mix": fwd.method.value_counts().to_dict(),
            "parity_band_ok_pct": float(100 * f.band_ok.mean()) if len(f) else None,
            "band_width_bps": _q(1e4 * (f.F_hi - f.F_lo) / f.F),
            "box_minus_curve_rate_bps": _q(1e4 * (box.implied_rate + np.log(box.DF_curve) / box.tau)),
        }
        diff = 100 * (clean.iv_mid - clean.impl_volatility) if "impl_volatility" in clean else pd.Series(dtype=float)
        rep.setdefault("vendor_iv_diff_volpts", {})[name] = _q(diff.abs())
        rep.setdefault("arb_flag_pct", {})[name] = float(100 * clean.arb_flag.mean()) if len(clean) else None

    if vendor_fwd is not None and "SPX" in results and len(vendor_fwd):
        fwd = results["SPX"][2]
        v = vendor_fwd.rename(columns={"expiration": "exdate_v", "forwardprice": "F_vendor"})
        f = fwd.assign(exdate_v=pd.to_datetime(fwd.expiry_key.str[:10]))
        m = f.merge(v[["date", "exdate_v", "F_vendor"]], on=["date", "exdate_v"], how="inner")
        rep["vendor_fwd_diff_bps"] = _q((1e4 * (m.F / m.F_vendor - 1)).abs())

    if "SPX" in results:
        all_spx, clean_spx, fwd_spx = results["SPX"]
        # Replicate from OTM two-sided quotes before the wing/IV filters (closer to Cboe's strip).
        strip = all_spx[all_spx.reason.isin(["", "wide_spread", "deep_otm"])]
        synth = replicate_vix(strip[["date", "expiry_key", "strike", "cp", "mid"]],
                              fwd_spx[fwd_spx.method != "none"])
        cmp_ = synth.merge(vix_close, on="date", how="inner")
        cmp_["err"] = cmp_.vix_synth - cmp_.vix_close
        rep["vix_replication_volpts"] = {
            "abs_err": _q(cmp_.err.abs()), "mean_err": float(cmp_.err.mean()) if len(cmp_) else None,
            "worst": cmp_.reindex(cmp_.err.abs().sort_values(ascending=False).index).head(5)
                         [["date", "vix_close", "vix_synth", "err"]].astype({"date": str}).to_dict("records"),
        }
        rep["vix_replication_series"] = cmp_

        # Snapshot timing: spot implied by the nearest expiry's parity forward vs the
        # official 16:00 close. Large gaps = quotes and close taken at different times
        # (e.g. 13 Mar 2020); never use the index close as spot on those dates.
        near = fwd_spx[fwd_spx.method != "none"].sort_values("tau").groupby("date").first()
        spx = closes.set_index("date").spx_close
        flags = pd.DataFrame({"near_expiry": near.expiry_key, "F_near": near.F,
                              "spx_close": spx.reindex(near.index)})
        flags["snapshot_gap_bps"] = 1e4 * (flags.F_near / flags.spx_close - 1)
        flags["snapshot_flag"] = flags.snapshot_gap_bps.abs() > snapshot_tol_bps
        rep["snapshot_gap_bps"] = {"abs": _q(flags.snapshot_gap_bps.abs()),
                                   "tolerance_bps": snapshot_tol_bps,
                                   "flagged_dates": [str(d.date()) for d in flags.index[flags.snapshot_flag]]}
        # Vol can move into the close while spot does not (27 Jan 2021, 18 Dec 2024):
        # flag dates where our VIX misses the official close by more than vix_tol.
        vx = cmp_.set_index("date")
        flags["vix_synth"] = vx.vix_synth.reindex(flags.index)
        flags["vix_close"] = vx.vix_close.reindex(flags.index)
        flags["vix_err"] = flags.vix_synth - flags.vix_close
        flags["vix_flag"] = flags.vix_err.abs() > vix_tol
        flags["any_flag"] = flags.snapshot_flag | flags.vix_flag
        rep["vix_mismatch_flag"] = {"tolerance_volpts": vix_tol,
                                    "flagged_dates": [str(d.date()) for d in flags.index[flags.vix_flag]]}
        rep["date_flags"] = flags.reset_index()

    # Calendar no-arbitrage holds per underlying; each VIX expiry has its own
    # underlying (its future), so VIX total variance may legitimately decrease in T.
    if "SPX" in results:
        rep["atm_calendar_spx"] = atm_calendar_violations(results["SPX"][1])
    return rep


def write_report(rep: dict, path_md, path_json) -> pd.DataFrame | None:
    series = rep.pop("vix_replication_series", None)
    flags = rep.pop("date_flags", None)
    lines = ["# Data QA report", ""]
    acc = pd.DataFrame(rep["accounting"])
    lines += ["## Row accounting (raw rows -> reason)", "", "```", acc.to_string(), "```", ""]
    lines += ["## Forwards", "", "```json", json.dumps(rep["forwards"], indent=2, default=str), "```", ""]
    for k in ("vix_replication_volpts", "snapshot_gap_bps", "vix_mismatch_flag", "vendor_iv_diff_volpts",
              "vendor_fwd_diff_bps", "arb_flag_pct", "atm_calendar_spx"):
        if k in rep:
            lines += [f"## {k}", "", "```json", json.dumps(rep[k], indent=2, default=str), "```", ""]
    path_md.write_text("\n".join(lines))
    path_json.write_text(json.dumps(rep, indent=2, default=str))
    if series is not None:
        series.to_csv(path_md.with_name("vix_replication.csv"), index=False)
    return flags
