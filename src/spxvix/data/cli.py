"""Command line: `uv run spxvix-pull ...` then `uv run spxvix-clean`."""

from __future__ import annotations

import argparse
import glob
import time

import pandas as pd

from .config import CLEAN, DEFAULT_DENSE_WINDOWS, QA, RAW, SPECS


def _windows(vals):
    out = []
    for v in vals or []:
        a, b = v.split(":")
        out.append((a, b))
    return tuple(out)


def pull_main(argv=None):
    from . import wrds_pull as wp

    ap = argparse.ArgumentParser(description="Pull SPX/VIX options from OptionMetrics (WRDS).")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=None, help="default: last year available in your subscription")
    ap.add_argument("--freq", choices=["weekly", "daily"], default="weekly")
    ap.add_argument("--dense", action="append",
                    help="extra daily window START:END (repeatable); default 2020-02-18:2020-04-30")
    ap.add_argument("--no-default-dense", action="store_true")
    a = ap.parse_args(argv)

    t0 = time.time()
    db = wp.connect()
    try:
        years = wp.option_years(db)
        if not years:
            raise SystemExit("No optionm.opprcdYYYY tables visible: check your OptionMetrics subscription.")
        end = a.end or f"{years[-1]}-12-31"
        print(f"OptionMetrics option tables: {years[0]}-{years[-1]}")
        secids = wp.resolve_secids(db)
        print(f"secids: {secids}")
        dense = _windows(a.dense) + (() if a.no_default_dense else DEFAULT_DENSE_WINDOWS)
        lo = min([a.start] + [w[0] for w in dense])
        hi = max([end] + [w[1] for w in dense])
        all_dates = wp.trading_dates(db, secids["SPX"], lo, hi)
        dates = wp.sample_dates(all_dates, a.freq, dense, a.start, end)
        print(f"{len(dates)} dates from {dates.min().date()} to {dates.max().date()}")

        wp.pull_zero_curve(db, dates)
        wp.pull_security_prices(db, secids, dates)
        wp.pull_forwards(db, "SPX", secids["SPX"], dates)
        for name in ("SPX", "VIX"):
            wp.pull_options(db, name, secids[name], dates)
        (RAW / "secids.json").write_text(pd.Series(secids).to_json())
    finally:
        db.close()
    print(f"done in {time.time() - t0:.0f}s -> {RAW}")


def _read(pattern):
    files = sorted(glob.glob(str(RAW / pattern)))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None


def clean_main(argv=None):
    from .clean import clean
    from .qa import build_report, write_report

    ap = argparse.ArgumentParser(description="Clean raw OptionMetrics data into OTM IV surfaces.")
    ap.parse_args(argv)
    t0 = time.time()
    zero = _read("zero_curve.parquet")
    secprd = _read("secprd_*.parquet")
    secids = pd.read_json(RAW / "secids.json", typ="series").to_dict()
    vendor_fwd = _read("spx_vendor_fwd_*.parquet")
    for df in (zero, secprd, vendor_fwd):
        if df is not None:
            df["date"] = pd.to_datetime(df["date"])
    if vendor_fwd is not None:
        vendor_fwd["expiration"] = pd.to_datetime(vendor_fwd["expiration"])

    CLEAN.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, spec in SPECS.items():
        raw = _read(f"{name.lower()}_options_*.parquet")
        if raw is None:
            print(f"{name}: no raw data, skipped")
            continue
        all_rows, out, fwd = clean(raw, zero, spec)
        out.to_parquet(CLEAN / f"{name.lower()}_surface.parquet", index=False)
        if name == "SPX":  # wider OTM strip (wings kept) for model-free variance / xi_0
            strip = all_rows[all_rows.reason.isin(["", "wide_spread", "deep_otm"])]
            strip[["date", "expiry_key", "tau", "strike", "cp", "mid"]].to_parquet(
                CLEAN / "spx_strip.parquet", index=False)
        fwd.to_parquet(CLEAN / f"{name.lower()}_forwards.parquet", index=False)
        results[name] = (all_rows, out, fwd)
        print(f"{name}: {len(raw):,} raw -> {len(out):,} clean quotes, {fwd.date.nunique()} dates")

    vix = secprd[secprd.secid == secids["VIX"]][["date", "close"]].rename(columns={"close": "vix_close"})
    spx = secprd[secprd.secid == secids["SPX"]][["date", "close"]].rename(columns={"close": "spx_close"})
    closes = vix.merge(spx, on="date", how="outer")
    closes.to_parquet(CLEAN / "index_closes.parquet", index=False)
    if "VIX" in results:  # VIX futures implied by VIX option parity = the VIX options' underlying
        results["VIX"][2].query("method != 'none'")[["date", "expiry_key", "tau", "F", "F_lo", "F_hi"]] \
            .to_parquet(CLEAN / "vix_futures_implied.parquet", index=False)

    rep = build_report(results, closes, vendor_fwd)
    flags = write_report(rep, QA / "report.md", QA / "report.json")
    if flags is not None:
        flags.to_parquet(CLEAN / "date_flags.parquet", index=False)
    print(f"done in {time.time() - t0:.0f}s -> {CLEAN}, QA in {QA / 'report.md'}")
