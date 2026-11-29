"""Surrogate calibration across dates, every result re-priced with full Monte Carlo.

    uv run python scripts/surrogate_vs_mc.py 2025-06-04 2020-03-12 2023-03-15 2024-08-07

For each date: surrogate multi-start calibration (DeepONet for SPX, quadrature for
VIX), then MC re-pricing of the winner. Reports calibration time, true (MC) fit
quality, and the surrogate's own error at the calibrated point.
Writes reports/surrogate_vs_mc.json and a fit plot per date.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from calibrate_day import plot_fit  # noqa: E402

from spxvix.data.config import CLEAN, ROOT  # noqa: E402
from spxvix.models import calibrate_mc as cm  # noqa: E402
from spxvix.surrogate.calibrate import calibrate  # noqa: E402
from spxvix.surrogate.train import load_model  # noqa: E402


def main(dates, kind="deeponet", starts=32):
    torch.set_num_threads(4)
    model = load_model(kind)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    rows = {}
    for d in dates:
        m = cm.load_market_day(CLEAN, d)
        sols, obj, secs = calibrate(m, model, starts)
        best = sols[0]
        t0 = time.time()
        rep = cm.fit_report(best.x, m)
        mc_secs = time.time() - t0
        sur = obj.spx_iv(best.x)
        rows[d] = {
            "calib_seconds_total": secs, "ms_per_local_solve": 1e3 * secs / starts,
            "mc_reprice_seconds": mc_secs,
            "spx_rmse_volpts": rep["spx_rmse_volpts"], "spx_inside_bidask_pct": rep["spx_inside_bidask_pct"],
            "vix_rmse_volpts": rep["vix_rmse_volpts"], "vix_inside_bidask_pct": rep["vix_inside_bidask_pct"],
            "vix_future_err": rep["vix_future_err"],
            "surrogate_vs_mc_spx_rmse_volpts": float(100 * np.sqrt(np.nanmean((sur - rep["spx_model_iv"]) ** 2))),
            "params": rep["params"],
        }
        plot_fit(m, rep, out / f"fit_surrogate_{d}.png")
        r = rows[d]
        print(f"{d}: calib {secs:5.1f}s ({r['ms_per_local_solve']:.0f} ms/start) | SPX {r['spx_rmse_volpts']:.2f} "
              f"({r['spx_inside_bidask_pct']:.0f}% in b/a) | VIX {r['vix_rmse_volpts']:.2f} "
              f"({r['vix_inside_bidask_pct']:.0f}%) | fut {r['vix_future_err']} | surrogate-vs-MC "
              f"{r['surrogate_vs_mc_spx_rmse_volpts']:.2f} vol pts", flush=True)
    (out / "surrogate_vs_mc.json").write_text(json.dumps(rows, indent=2, default=float))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("dates", nargs="*", default=["2025-06-04"])
    ap.add_argument("--model", default="grid_mlp", choices=["grid_mlp", "deeponet"])
    ap.add_argument("--starts", type=int, default=32)
    a = ap.parse_args()
    main(a.dates, a.model, a.starts)
