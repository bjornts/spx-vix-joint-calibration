"""Direct-MC joint SPX/VIX calibration of the quintic OU model for one date.

    uv run python scripts/calibrate_day.py 2025-06-04            # multi-start calibration + plot
    uv run python scripts/calibrate_day.py 2025-06-04 --theta reports/theta_2025-06-04.npy  # plot only

Writes reports/fit_<date>.png, reports/theta_<date>.npy and reports/fit_<date>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from spxvix.data.config import CLEAN, ROOT  # noqa: E402
from spxvix.models import calibrate_mc as cm  # noqa: E402

L = np.log
STARTS = {
    "paper-region": [-0.68, -0.1, L(1 / 52), L(0.01), L(0.214), L(0.227)],
    "rough-ish": [-0.8, 0.05, L(1 / 100), L(0.05), L(0.3), L(0.1)],
    "slow-OU": [-0.6, 0.2, L(1 / 8), L(0.5), L(0.1), L(0.02)],
}


def plot_fit(m: cm.MarketDay, rep: dict, path: Path) -> None:
    spx = m.spx.assign(model=rep["spx_model_iv"])
    vix = m.vix.assign(model=rep["vix_model_iv"])
    ks = sorted(spx.expiry_key.unique())
    kv = sorted(vix.expiry_key.unique())
    fig, axes = plt.subplots(2, max(len(ks), len(kv)), figsize=(3.2 * max(len(ks), len(kv)), 6.4))
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, key in zip(axes[0], ks):
        g = spx[spx.expiry_key == key].sort_values("k")
        ax.set_visible(True)
        ax.errorbar(g.k, 100 * g.iv_mid, yerr=100 * g.half_spread, fmt="o", ms=3, color="#2a78d6",
                    elinewidth=1, label="market bid-ask")
        ax.plot(g.k, 100 * g.model, color="#eb6834", lw=2, label="model")
        ax.set_title(f"SPX {key[:10]} ({g.tau.iloc[0] * 365:.0f}d)", fontsize=9)
        ax.set_xlabel("log-moneyness k", fontsize=8)
    for ax, key in zip(axes[1], kv):
        g = vix[vix.expiry_key == key].sort_values("strike")
        ax.set_visible(True)
        ax.errorbar(g.strike, 100 * g.iv_mid, yerr=100 * g.half_spread, fmt="o", ms=3, color="#2a78d6",
                    elinewidth=1)
        ax.plot(g.strike, 100 * g.model, color="#eb6834", lw=2)
        F = g.F.iloc[0]
        j = list(m.vix_fut.expiry_key).index(key)
        ax.axvline(F, color="#2a78d6", ls=":", lw=1)
        ax.axvline(rep["vix_model_fut"][j], color="#eb6834", ls=":", lw=1)
        ax.set_title(f"VIX {key[:10]} ({g.tau.iloc[0] * 365:.0f}d)", fontsize=9)
        ax.set_xlabel("VIX strike (dotted: futures)", fontsize=8)
    axes[0][0].set_ylabel("implied vol (%)")
    axes[1][0].set_ylabel("implied vol (%)")
    axes[0][0].legend(fontsize=7, frameon=False)
    p = rep["params"]
    fig.suptitle(
        f"Quintic OU joint fit, {m.date.date()}  |  rho={p['rho']:.2f} H={p['H']:.2f} eps=1/{1 / p['eps']:.0f} "
        f"alpha={[float(f'{a:.3g}') for a in p['alpha']]}\n"
        f"SPX RMSE {rep['spx_rmse_volpts']:.2f} vol pts ({rep['spx_inside_bidask_pct']:.0f}% in bid-ask)  |  "
        f"VIX RMSE {rep['vix_rmse_volpts']:.2f} vol pts ({rep['vix_inside_bidask_pct']:.0f}% in bid-ask)",
        fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--theta", help="skip calibration, plot this saved theta (.npy)")
    ap.add_argument("--paths", type=int, default=20_000)
    a = ap.parse_args()
    torch.set_num_threads(8)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    m = cm.load_market_day(CLEAN, a.date)

    if a.theta:
        theta = np.load(a.theta)
    else:
        best = None
        for name, t0 in STARTS.items():
            sol, secs = cm.calibrate(m, theta0=np.array(t0), n_paths=a.paths, max_nfev=150)
            print(f"{name:>13}: cost {sol.cost:8.0f}  ({sol.nfev} evals, {secs:.0f}s)", flush=True)
            if best is None or sol.cost < best.cost:
                best = sol
        theta = best.x
        np.save(out / f"theta_{a.date}.npy", theta)

    rep = cm.fit_report(theta, m)
    plot_fit(m, rep, out / f"fit_{a.date}.png")
    summary = {k: v for k, v in rep.items() if not k.endswith(("_iv", "_fut"))}
    (out / f"fit_{a.date}.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
