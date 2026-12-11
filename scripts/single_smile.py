"""Can a learned volatility function fit a VIX smile that no quintic can? One expiry at a time.

    uv run python scripts/single_smile.py 2025-06-04 0 --seeds 0 1 2 3 4 5 6 7   # front VIX expiry, ~40 min
    for d in 2020-03-12 2023-03-15 2024-08-07; do uv run python scripts/single_smile.py $d 0 & done; wait
    uv run python scripts/single_smile.py --summarise

The network inside the model (models/neural_vol.py) barely changes the joint fit. That could mean
the polynomial is not the constraint, or that the training cannot find a better function. This
script asks the question where both can be settled exactly:

  * one VIX expiry, VIX options and future only. VIX prices are exact quadrature, so there is no
    Monte Carlo noise anywhere: the objective and its gradients are deterministic;
  * the input xi_0 is rescaled to agree with the VIX market (neural_vol_experiment.vix_consistent_xi),
    so the future can be matched and only the shape of the smile is at stake;
  * the quintic is fitted by a deterministic 32-start search, so "best quintic" means best;
  * the network is then added to that best quintic and trained by gradient descent.

Writes reports/single_smile/<date>_<expiry>.json and, with --summarise, single_smile.png.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent))
from neural_vol_experiment import vix_consistent_xi  # noqa: E402

from spxvix.data.config import CLEAN, ROOT  # noqa: E402
from spxvix.models import calibrate_mc as cm  # noqa: E402
from spxvix.models.neural_vol import GH_W, GH_X, NeuralVol, train  # noqa: E402
from spxvix.models.quintic_ou import price_vix  # noqa: E402

OUT = ROOT / "reports" / "single_smile"
U_PLOT = np.linspace(-4, 4, 161)
RHO = -0.7          # rho does not enter VIX prices; any value will do


def one_expiry_day(date: str, j: int) -> cm.MarketDay:
    m = cm.load_market_day(CLEAN, date)
    m = dataclasses.replace(m, xi0=vix_consistent_xi(date, m))
    k = m.vix_fut.expiry_key.iloc[j]
    return dataclasses.replace(m, vix=m.vix[m.vix.expiry_key == k].reset_index(drop=True),
                               vix_fut=m.vix_fut[m.vix_fut.expiry_key == k].reset_index(drop=True))


def best_quintic(m: cm.MarketDay, n_starts: int = 32):
    """Deterministic multi-start least squares over (H, log eps, log a0, log a3, log a5)."""
    mid, hs, K = m.vix.iv_mid.to_numpy(), m.vix.half_spread.to_numpy(), m.vix.strike.to_numpy()
    tau, F = float(m.vix_fut.tau.iloc[0]), float(m.vix_fut.F.iloc[0])

    def res(th5):
        v = price_vix(cm.theta_to_params(np.r_[RHO, th5]), m.xi0, tau, K, n_grid=1201)
        r = np.r_[(v.iv - mid) / hs, (v.future - F) / cm.FUTURE_TICK]
        return np.where(np.isfinite(r), r, 50.0)

    lo, hi = cm.LOWER[1:], cm.UPPER[1:]
    starts = qmc.scale(qmc.Sobol(5, seed=0).random(n_starts), lo, hi)
    sols = sorted((least_squares(res, s, bounds=(lo, hi), x_scale="jac", diff_step=1e-3, max_nfev=300)
                   for s in starts), key=lambda s: s.cost)
    return np.r_[RHO, sols[0].x], [float(s.cost) for s in sols[:5]]


def score(model: NeuralVol, m: cm.MarketDay) -> dict:
    with torch.no_grad():
        r, (_, iv, fut) = model.residuals(m, 8, seed=0, w_spx=0.0)
    r, n = r.numpy(), len(m.vix)
    return {"cost": float(0.5 * np.sum(r**2)), "in_bidask_pct": float(100 * np.mean(np.abs(r[:n]) <= 1)),
            "rmse_volpts": float(100 * np.sqrt(np.nanmean((iv.numpy() - m.vix.iv_mid.to_numpy()) ** 2))),
            "future_err": float(fut.numpy()[0] - m.vix_fut.F.iloc[0]), "iv": iv.numpy().tolist()}


def f_curve(model) -> list:
    with torch.no_grad():
        norm = torch.sqrt((model.f(GH_X) ** 2 * GH_W).sum())
        return (model.f(torch.tensor(U_PLOT)) / norm).tolist()


def run(date: str, j: int, steps: int, lr: float = 1e-3, net_lr_scale: float = 10.0, seeds=(0,)):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = one_expiry_day(date, j)
    theta, top = best_quintic(m)
    poly = NeuralVol(theta, use_net=False)
    # Small steps for the quintic's parameters (already at their best) and larger ones for the network.
    # At train()'s default rates (1e-2 and 3e-3) the first steps throw the quintic out of its basin and
    # the fit settles at a worse point than it started from. Even then the outcome depends on the
    # network's random initial weights, so we train from several and keep the best (all are reported).
    restarts, net, hist = [], None, None
    for sd in seeds:
        torch.manual_seed(sd)
        cand = NeuralVol(theta, use_net=True)          # quintic at its best fit, network output zero
        h = train(cand, m, steps=steps, w_spx=0.0, verbose=False, fast=False, lr=lr, net_lr_scale=net_lr_scale)
        c = score(cand, m)["cost"]
        restarts.append({"seed": sd, "cost": c})
        print(f"  {date} expiry {j} seed {sd}: cost {c:.0f}", flush=True)
        if net is None or c < score(net, m)["cost"]:
            net, hist = cand, h
    rep = {"date": date, "expiry": m.vix_fut.expiry_key.iloc[0], "days": float(m.vix_fut.tau.iloc[0] * 365),
           "F": float(m.vix_fut.F.iloc[0]), "strike": m.vix.strike.tolist(), "iv_mid": m.vix.iv_mid.tolist(),
           "half_spread": m.vix.half_spread.tolist(), "theta_quintic": theta.tolist(), "quintic_top5_cost": top,
           "quintic": {**score(poly, m), "f": f_curve(poly)}, "network": {**score(net, m), "f": f_curve(net)},
           "val_history": hist, "restarts": restarts, "steps": steps, "lr": lr, "net_lr_scale": net_lr_scale, "u": U_PLOT.tolist(), "seconds": time.time() - t0}
    q, n = rep["quintic"], rep["network"]
    print(f"{date} expiry {j} ({rep['days']:.0f} d): best quintic cost {q['cost']:.0f} ({q['in_bidask_pct']:.0f}% in "
          f"bid-ask, RMSE {q['rmse_volpts']:.1f})  ->  with network {n['cost']:.0f} ({n['in_bidask_pct']:.0f}%, "
          f"RMSE {n['rmse_volpts']:.1f})  [{rep['seconds']:.0f} s]", flush=True)
    (OUT / f"{date}_{j}.json").write_text(json.dumps(rep, default=float))


def summarise():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reps = [json.loads(p.read_text()) for p in sorted(OUT.glob("20*.json"))]
    rows = [{"date": r["date"], "days": round(r["days"]), **{f"{k}_{s}": round(r[k][s], 1) for k in ("quintic", "network")
                                                             for s in ("cost", "in_bidask_pct", "rmse_volpts")}}
            for r in reps]
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=1))
    fig, ax = plt.subplots(2, len(reps), figsize=(3.2 * len(reps), 5.4), squeeze=False)
    for c, r in enumerate(reps):
        K, mid, hs = map(np.array, (r["strike"], r["iv_mid"], r["half_spread"]))
        a = ax[0][c]
        a.errorbar(K, 100 * mid, yerr=100 * hs, fmt="o", ms=2.5, color="#2a78d6", elinewidth=0.8, label="market")
        a.plot(K, 100 * np.array(r["quintic"]["iv"]), color="#14213d", lw=1.3, ls="--", label="best quintic")
        a.plot(K, 100 * np.array(r["network"]["iv"]), color="#eb6834", lw=1.5, label="quintic + network")
        a.axvline(r["F"], color="grey", lw=0.5, ls=":")
        a.set_title(f"{r['date']}, {r['days']:.0f}-day VIX\nin bid–ask: {r['quintic']['in_bidask_pct']:.0f}% → "
                    f"{r['network']['in_bidask_pct']:.0f}%", fontsize=8)
        a.set_xlabel("VIX strike", fontsize=7)
        b = ax[1][c]
        u = np.array(r["u"])
        b.plot(u, r["quintic"]["f"], color="#14213d", lw=1.3, ls="--")
        b.plot(u, r["network"]["f"], color="#eb6834", lw=1.5)
        b.set_ylim(-4, 8)
        b.set_xlabel("driver u = X/s", fontsize=7)
        for x in (a, b):
            x.tick_params(labelsize=6)
            x.grid(alpha=0.2, lw=0.4)
    ax[0][0].set_ylabel("implied vol (%)", fontsize=7)
    ax[1][0].set_ylabel("volatility function f(u)", fontsize=7)
    ax[0][0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "single_smile.png", dpi=170)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("date", nargs="?")
    ap.add_argument("expiry", nargs="?", type=int, default=0, help="0 = front VIX monthly")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--net-lr-scale", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="network initialisations to try")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    summarise() if a.summarise else run(a.date, a.expiry, a.steps, a.lr, a.net_lr_scale, a.seeds)
