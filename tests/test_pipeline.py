"""End-to-end test on synthetic OptionMetrics-shaped rows with planted defects."""

import numpy as np
import pandas as pd

from spxvix.data.black import black_price
from spxvix.data.clean import clean
from spxvix.data.config import SPECS
from spxvix.data.qa import build_report

R = 0.04
VOL = 0.20


def _raw(name, dates, spot, exp_offsets, strikes_fn, am):
    rows, oid = [], 0
    for d in dates:
        for off in exp_offsets:
            ex = d + pd.Timedelta(days=off)
            tau = (off + ((9.5 if am else 16.0) - 16.0) / 24) / 365
            F = spot * np.exp(R * tau)
            DF = np.exp(-R * tau)
            for K in strikes_fn(spot):
                for cp in "CP":
                    px = float(black_price(F, K, tau, VOL, cp == "C", DF))
                    hs = max(0.025, 0.01 * px)
                    oid += 1
                    rows.append(dict(secid=1, date=d, exdate=ex, cp_flag=cp, strike_price=K * 1000,
                                     best_bid=round(max(px - hs, 0.0), 4), best_offer=round(px + hs, 4),
                                     am_settlement=int(am), symbol=f"{name} x", optionid=oid,
                                     impl_volatility=VOL, volume=1, open_interest=1))
    return pd.DataFrame(rows)


def test_pipeline_end_to_end():
    dates = [pd.Timestamp("2021-03-03"), pd.Timestamp("2021-03-10")]
    spx = _raw("SPXW", dates, 3900.0, [9, 23, 37, 65, 120, 400],
               lambda s: np.arange(0.5 * s, 1.5 * s, 5.0).round(), am=False)
    # Plant defects on the first date's 37-day expiry.
    junk = spx.iloc[:4].copy()
    junk["best_bid"], junk["strike_price"] = 0.0, junk.strike_price + 1  # zero bid, unique strike
    crossed = spx.iloc[4:6].copy()
    crossed["best_bid"], crossed["strike_price"] = crossed.best_offer + 1.0, crossed.strike_price + 2
    dup = spx.iloc[10:11].copy()                           # exact duplicate
    spx = pd.concat([spx, junk, crossed, dup], ignore_index=True)

    vix = _raw("VIX", dates, 22.0, [14, 42, 70], lambda s: np.arange(12, 60, 1.0), am=True)
    zero = pd.DataFrame([dict(date=d, days=t, rate=100 * R) for d in dates for t in (1, 30, 365, 1000)])

    res = {n: clean(raw, zero, SPECS[n]) for n, raw in (("SPX", spx), ("VIX", vix))}
    all_spx, clean_spx, fwd_spx = res["SPX"]

    counts = all_spx.reason.value_counts()
    assert counts.get("no_bid", 0) >= 4 and counts.get("crossed_locked", 0) >= 2
    assert counts.get("duplicate", 0) >= 1
    assert len(all_spx) == len(spx)                       # every raw row accounted for

    # Forwards: exact F, and the box rate recovers 4% on long expiries.
    f = fwd_spx[fwd_spx.method != "none"].copy()
    F_true = 3900.0 * np.exp(R * f.tau)
    assert (np.abs(f.F / F_true - 1) < 2e-5).all()
    box = f[f.method == "box"]
    assert len(box) and (np.abs(box.implied_rate - R) < 2e-4).all()

    # Recovered IVs equal the true flat vol; no arbitrage flags in clean synthetic data.
    assert np.abs(clean_spx.iv_mid - VOL).max() < 1e-4
    assert not clean_spx.arb_flag.any()
    assert (clean_spx.k[clean_spx.cp == "C"] >= -1e-12).all()  # OTM only

    # VIX options: implied future equals the planted forward.
    fv = res["VIX"][2]
    assert (np.abs(fv.F / (22.0 * np.exp(R * fv.tau)) - 1) < 1e-4).all()

    closes = pd.DataFrame({"date": dates, "vix_close": [100 * VOL] * 2, "spx_close": [3900.0] * 2})
    rep = build_report(res, closes, None)
    assert rep["snapshot_gap_bps"]["flagged_dates"] == []
    assert rep["vix_replication_volpts"]["abs_err"]["p95"] < 0.15
    assert rep["atm_calendar_spx"]["n_violations"] == 0
    assert rep["vix_mismatch_flag"]["flagged_dates"] == []
