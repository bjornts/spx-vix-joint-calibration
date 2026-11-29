"""Surrogate calibration of every clean date, each re-priced with full Monte Carlo.

    export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1          # one thread per process, or they fight
    for i in 0 1 2 3; do uv run python scripts/calibrate_all.py --shard $i --of 4 & done; wait
    uv run python scripts/calibrate_all.py --summarise

Each date is calibrated independently from 32 Sobol starts (no warm start from the previous
date, so day-to-day parameter stability is a finding, not an artefact). Dates that fail the
snapshot / VIX-replication flags are skipped. One JSON per date in reports/all_dates/, so the
run is resumable. --summarise writes summary.csv and the time-series figures.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback

import numpy as np
import pandas as pd
import torch

from spxvix.data.config import CLEAN, ROOT
from spxvix.models import calibrate_mc as cm
from spxvix.surrogate.calibrate import calibrate
from spxvix.surrogate.train import load_model

OUT = ROOT / "reports" / "all_dates"
NAMES = ["rho", "H", "log_eps", "log_a0", "log_a3", "log_a5"]
STARTS = 32
MC_PATHS = 100_000  # paths for the re-price (the four benchmark dates in the paper use 200k)


def clean_dates() -> list[str]:
    f = pd.read_parquet(CLEAN / "date_flags.parquet")
    return [d.strftime("%Y-%m-%d") for d in f.loc[~f.any_flag, "date"].sort_values()]


def one_date(d: str, model) -> dict:
    m = cm.load_market_day(CLEAN, d)
    sols, obj, secs = calibrate(m, model, STARTS)
    best = sols[0]
    costs = np.array([s.cost for s in sols])
    t0 = time.time()
    rep = cm.fit_report(best.x, m, n_paths=MC_PATHS)
    sur = obj.spx_iv(best.x)
    span = cm.UPPER - cm.LOWER
    at_bound = ((best.x - cm.LOWER) < 1e-3 * span) | ((cm.UPPER - best.x) < 1e-3 * span)
    return {
        "date": d, "mc_paths": MC_PATHS, "calib_seconds": secs, "mc_seconds": time.time() - t0,
        "theta": dict(zip(NAMES, best.x.tolist())),
        "at_bound": [n for n, b in zip(NAMES, at_bound) if b],
        "cost": float(best.cost), "starts_within_5pct": int(np.sum(costs < 1.05 * best.cost)),
        "top5_cost": costs[:5].tolist(), "top5_theta": [s.x.tolist() for s in sols[:5]],
        "n_spx": int(obj.in_domain.sum()), "n_spx_out_of_domain": int((~obj.in_domain).sum()),
        "n_vix": len(m.vix), "n_fut": len(m.vix_fut),
        "spx_rmse": rep["spx_rmse_volpts"], "spx_in_ba": rep["spx_inside_bidask_pct"],
        "vix_rmse": rep["vix_rmse_volpts"], "vix_in_ba": rep["vix_inside_bidask_pct"],
        "vix_bias": float(100 * np.nanmean(rep["vix_model_iv"] - m.vix.iv_mid.to_numpy())),
        "fut_err": rep["vix_future_err"], "fut_mkt": m.vix_fut.F.tolist(),
        "atm_vol_30d": float(np.sqrt(obj.xi[3])),
        "surrogate_vs_mc": float(100 * np.sqrt(np.nanmean((sur - rep["spx_model_iv"])[obj.in_domain] ** 2))),
    }


def run(shard: int, of: int, kind: str):
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model(kind)
    for d in clean_dates()[shard::of]:
        path = OUT / f"{d}.json"
        if path.exists():
            continue
        try:
            row = one_date(d, model)
            print(f"{d}: {row['calib_seconds']:4.0f}s  SPX {row['spx_rmse']:.2f} ({row['spx_in_ba']:.0f}%)  "
                  f"VIX {row['vix_rmse']:.2f} ({row['vix_in_ba']:.0f}%)  sur-vs-MC {row['surrogate_vs_mc']:.2f}",
                  flush=True)
        except Exception as e:  # noqa: BLE001  a bad date must not stop the sweep; it is recorded
            row = {"date": d, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-600:]}
            print(f"{d}: FAILED {row['error']}", flush=True)
        path.write_text(json.dumps(row, default=float))


def load_all() -> tuple[pd.DataFrame, list[dict]]:
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("20*.json"))]
    bad = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    df = pd.DataFrame([{**{k: v for k, v in r.items() if k not in ("theta", "top5_theta", "top5_cost", "fut_err",
                                                                    "fut_mkt", "at_bound")},
                        **r["theta"], "eps": float(np.exp(r["theta"]["log_eps"])),
                        "fut_abs_err": float(np.mean(np.abs(r["fut_err"]))), "fut_mean_err": float(np.mean(r["fut_err"])),
                        "fut_front": r["fut_mkt"][0],
                        "n_at_bound": len(r["at_bound"]),
                        "second_basin_gap": float(np.max(np.abs(np.array(r["top5_theta"])[:, 1] - r["theta"]["H"])))}
                       for r in ok])
    df["date"] = pd.to_datetime(df.date)
    cons = ROOT / "reports" / "consistency.csv"          # model-free SPX-vs-VIX gap (consistency_check.py)
    if cons.exists():
        c = pd.read_csv(cons, parse_dates=["date"])
        gap = c[c["rank"] <= 3].groupby("date").gap.mean().rename("consistency_gap")
        df = df.merge(gap, left_on="date", right_index=True, how="left")
    return df.sort_values("date").reset_index(drop=True), bad


def summarise():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df, bad = load_all()
    df.to_csv(OUT / "summary.csv", index=False)
    q = lambda s: [round(float(x), 3) for x in s.quantile([0.1, 0.5, 0.9])]  # noqa: E731
    stats = {
        "n_ok": len(df), "n_failed": len(bad), "failed": [(b["date"], b["error"]) for b in bad],
        "hours_calibration": float(df.calib_seconds.sum() / 3600), "hours_mc_reprice": float(df.mc_seconds.sum() / 3600),
        "median_calib_seconds": float(df.calib_seconds.median()),
        "spx_rmse_p10_50_90": q(df.spx_rmse), "vix_rmse_p10_50_90": q(df.vix_rmse),
        "spx_in_ba_p10_50_90": q(df.spx_in_ba), "vix_in_ba_p10_50_90": q(df.vix_in_ba),
        "share_spx_rmse_below_1": float((df.spx_rmse < 1).mean()),
        "share_vix_rmse_below_5": float((df.vix_rmse < 5).mean()),
        "share_vix_majority_in_ba": float((df.vix_in_ba > 50).mean()),
        "share_spx_majority_in_ba": float((df.spx_in_ba > 50).mean()),
        "vix_bias_p10_50_90": q(df.vix_bias), "share_vix_bias_negative": float((df.vix_bias < 0).mean()),
        "fut_abs_err_p10_50_90": q(df.fut_abs_err),
        "surrogate_vs_mc_p10_50_90": q(df.surrogate_vs_mc), "surrogate_vs_mc_p99": float(df.surrogate_vs_mc.quantile(0.99)),
        "params_p10_50_90": {n: q(df[n]) for n in ["rho", "H", "eps", "log_a0", "log_a3", "log_a5"]},
        "weekly_abs_change_median": {n: float(df.loc[df.date.diff().dt.days.between(5, 9), n].sub(
            df[n].shift(1)).abs().median()) for n in ["rho", "H", "log_eps"]},
        "share_any_param_at_bound": float((df.n_at_bound > 0).mean()),
        "corr_vix_rmse_with_front_future": float(np.corrcoef(df.vix_rmse, df.fut_front)[0, 1]),
        "corr_spx_rmse_with_front_future": float(np.corrcoef(df.spx_rmse, df.fut_front)[0, 1]),
        "corr_vix_bias_with_front_future": float(np.corrcoef(df.vix_bias, df.fut_front)[0, 1]),
        "consistency_gap_p10_50_90": q(df.consistency_gap.dropna()),
        "corr_future_error_with_consistency_gap": float(df[["fut_mean_err", "consistency_gap"]].corr().iloc[0, 1]),
        "corr_vix_rmse_with_consistency_gap": float(df[["vix_rmse", "consistency_gap"]].corr().iloc[0, 1]),
        "future_error_mean_p10_50_90": q(df.fut_mean_err),
        "ols_future_error_on_gap": np.polyfit(df.consistency_gap.fillna(df.consistency_gap.median()), df.fut_mean_err, 1).round(3).tolist(),
        "by_year_median": df.assign(year=df.date.dt.year).groupby("year")[
            ["spx_rmse", "vix_rmse", "vix_bias", "spx_in_ba", "vix_in_ba"]].median().round(2).to_dict("index"),
        "worst_vix_dates": df.nlargest(5, "vix_rmse")[["date", "vix_rmse", "vix_bias", "fut_front"]].assign(
            date=lambda x: x.date.dt.strftime("%Y-%m-%d")).to_dict("records"),
    }
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2, default=float))
    print(json.dumps(stats, indent=1, default=float))

    B, O, G = "#2a78d6", "#eb6834", "#555555"
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.6), sharex=True)
    ax[0].plot(df.date, df.fut_front, color=G, lw=0.9)
    ax[0].set_ylabel("front VIX future")
    ax[1].semilogy(df.date, df.spx_rmse, ".", ms=3, color=B, label="SPX")
    ax[1].semilogy(df.date, df.vix_rmse, ".", ms=3, color=O, label="VIX")
    ax[1].set_ylabel("fit RMSE (vol pts)")
    ax[1].legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    ax[2].axhline(0, color=G, lw=0.6)
    ax[2].plot(df.date, df.fut_mean_err, ".", ms=3, color=O, label="VIX future: model − market")
    ax[2].plot(df.date, df.consistency_gap, ".", ms=3, color=B, label="model-free gap: SPX − VIX side")
    ax[2].set_ylabel("vol points")
    ax[2].set_ylim(-4, 2)
    ax[2].legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
    ax[3].plot(df.date, df.rho, ".", ms=3, color=B, label="ρ")
    ax[3].plot(df.date, df.H, ".", ms=3, color=O, label="H")
    ax[3].set_ylabel("calibrated value")
    ax[3].legend(fontsize=7, frameon=False, ncol=2, loc="center left")
    for a in ax:
        a.tick_params(labelsize=7)
        a.yaxis.label.set_size(8)
        a.grid(alpha=0.2, lw=0.4)
    fig.tight_layout()
    fig.savefig(OUT / "timeseries.png", dpi=170)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--model", default="grid_mlp", choices=["grid_mlp", "deeponet"])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    summarise() if a.summarise else run(a.shard, a.of, a.model)
