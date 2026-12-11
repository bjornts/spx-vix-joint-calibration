"""Is the quintic polynomial the binding constraint? Replace it with a neural network and see.

    export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    for d in 2025-06-04 2020-03-12 2023-03-15 2024-08-07; do uv run python scripts/neural_vol_experiment.py $d & done; wait
    uv run python scripts/neural_vol_experiment.py --summarise

Per date, starting from the quintic surrogate optimum, we train by back-propagating through
the simulator (models/neural_vol.py):

  * "poly":   the quintic itself (rho, H, eps and the four coefficients);
  * "neural": the quintic plus an MLP correction, warm-started from the trained "poly".

Each is fitted three ways: both markets (the calibration objective), SPX only, VIX only. The
single-market fits show what each model family can do when the other market is ignored; the
joint fit shows what the trade-off costs. Joint fits are also scored on expiries that were never
in the objective (three other SPX expiries and the fourth VIX monthly).

Writes reports/neural_vol/<date>.json and, with --summarise, summary.json and a figure.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spxvix.data.config import CLEAN, ROOT
from spxvix.models import calibrate_mc as cm
from spxvix.models.forward_variance import ForwardVariance
from spxvix.models.neural_vol import GH_W, GH_X, NeuralVol, evaluate, train
from spxvix.models.quintic_ou import VIX_WINDOW

OUT = ROOT / "reports" / "neural_vol"
OBJECTIVES = {"joint": dict(w_spx=1.0, w_vix=1.0, steps=400), "spx_only": dict(w_spx=1.0, w_vix=0.0, steps=300),
              "vix_only": dict(w_spx=0.0, w_vix=1.0, steps=1200)}
EVAL_PATHS = 200_000
TEST_SPX_DAYS = (21, 45, 121)


def test_day(date, train_m: cm.MarketDay) -> cm.MarketDay:
    """Quotes that were never in the objective: other SPX expiries and the 4th VIX monthly."""
    old = cm.SPX_TARGET_DAYS
    try:
        cm.SPX_TARGET_DAYS = TEST_SPX_DAYS
        t = cm.load_market_day(CLEAN, date, n_vix_expiries=4)
    finally:
        cm.SPX_TARGET_DAYS = old
    spx = t.spx[~t.spx.expiry_key.isin(set(train_m.spx.expiry_key))].reset_index(drop=True)
    new_vix = [k for k in t.vix_fut.expiry_key if k not in set(train_m.vix_fut.expiry_key)]
    return dataclasses.replace(t, xi0=train_m.xi0, spx=spx,
                               vix=t.vix[t.vix.expiry_key.isin(new_vix)].reset_index(drop=True),
                               vix_fut=t.vix_fut[t.vix_fut.expiry_key.isin(new_vix)].reset_index(drop=True))


def vix_consistent_xi(date, m: cm.MarketDay) -> ForwardVariance:
    """xi_0 rescaled on each VIX window [T, T + 30d] so that the SPX-side E[VIX_T^2] equals the
    one implied by VIX options (Carr-Madan on all listed strikes, mid). See consistency_check.py.
    Windows are handled in expiry order; where two overlap, only the new part is rescaled."""
    v = pd.read_parquet(CLEAN / "vix_surface.parquet", filters=[("date", "==", pd.Timestamp(date))])
    v = v[v.root == "VIX"]
    t, xi = m.xi0.t.copy(), m.xi0.xi.copy()
    done = 0.0
    for r in m.vix_fut.sort_values("tau").itertuples():
        g = v[v.expiry_key == r.expiry_key].sort_values("strike")
        target = (r.F**2 + 2 * np.trapezoid((g.mid / g.DF).to_numpy(), g.strike.to_numpy())) / 1e4 * VIX_WINDOW
        a, b = max(r.tau, done), r.tau + VIX_WINDOW
        cur = ForwardVariance(t, xi)
        new_t = np.unique(np.concatenate([t, [a, b]]))
        new_xi = cur(new_t - 1e-12)                       # value on (prev knot, knot]
        fixed = float(cur.integral(r.tau, a))             # part of the window already rescaled
        scale = (target - fixed) / float(cur.integral(a, b))
        new_xi[(new_t > a + 1e-12) & (new_t <= b + 1e-12)] *= max(scale, 0.05)
        t, xi, done = new_t, new_xi, b
    return ForwardVariance(t, xi)


def scores(model, m) -> dict:
    e = evaluate(model, m, n_paths=EVAL_PATHS)
    return {k: v for k, v in e.items() if not k.endswith(("_iv", "_fut"))}


def f_curve(model) -> list:
    """f on u in [-4, 4], scaled so that E[f(Z)^2] = 1 (g_0 absorbs the scale anyway)."""
    with torch.no_grad():
        u = torch.linspace(-4, 4, 161, dtype=torch.float64)
        norm = torch.sqrt((model.f(GH_X) ** 2 * GH_W).sum())
        return (model.f(u) / norm).tolist()


def run(date: str, theta0=None, xi_mode: str = "market", only_joint: bool = False, net_steps: int | None = None,
        net_lr: float = 1e-2, net_lr_scale: float = 0.3, suffix: str = ""):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    m = cm.load_market_day(CLEAN, date)
    if xi_mode != "market":   # same quotes, different forward variance curve
        if xi_mode == "vix":            # rescaled to agree with the VIX market (uses VIX prices)
            xi_adj = vix_consistent_xi(date, m)
        else:                           # zero-bid SPX wings valued at half their ask (SPX quotes only)
            sys.path.insert(0, str(Path(__file__).parent))
            from gap_investigation import xi0_variant

            xi_adj = xi0_variant(date, "zero_bid")
        taus = np.sort(m.spx.tau.unique())
        shift = 100 * (np.sqrt(xi_adj.integral(0, taus) / taus) - np.sqrt(m.xi0.integral(0, taus) / taus))
        print(f"{date} xi {xi_mode}: SPX variance-swap vol shifts by {np.round(shift, 2).tolist()} at "
              f"{np.round(taus * 365).tolist()} days", flush=True)
        m = dataclasses.replace(m, xi0=xi_adj)
    mt = test_day(date, m)
    objectives = {k: v for k, v in OBJECTIVES.items() if xi_mode == "market" or k != "spx_only"}
    if only_joint:
        objectives = {"joint": OBJECTIVES["joint"]}
    stem = {"market": f"{date}", "vix": f"{date}_xiadj", "zero_bid": f"{date}_xizb"}[xi_mode]
    out_path = OUT / f"{stem}{suffix}.json"
    if theta0 is None:
        theta0 = np.load(ROOT / "reports" / "uq" / f"chain_{date}.npz")["map"]
    start = NeuralVol(theta0, use_net=False)
    rep = {"date": date, "xi_mode": xi_mode, "theta0": np.asarray(theta0).tolist(),
           "n_train": {"spx": len(m.spx), "vix": len(m.vix), "fut": len(m.vix_fut)},
           "n_test": {"spx": len(mt.spx), "vix": len(mt.vix), "fut": len(mt.vix_fut)},
           "quintic_start": {"train": scores(start, m), "test": scores(start, mt), "f": f_curve(start)}}
    print(f"{date} start: cost {rep['quintic_start']['train']['cost']:.0f}", flush=True)
    for obj, cfg in objectives.items():
        cfg = dict(cfg)
        steps = cfg.pop("steps")
        poly = NeuralVol(theta0, use_net=False)
        t0 = time.time()
        h_poly = train(poly, m, steps=steps, verbose=False, **cfg)
        net = NeuralVol(theta0, use_net=True)
        net.load_state_dict(copy.deepcopy(poly.state_dict()))       # nested: start at the trained polynomial
        h_net = train(net, m, steps=net_steps or steps, verbose=False, seed=1, lr=net_lr, net_lr_scale=net_lr_scale, **cfg)
        rep[obj] = {"seconds": time.time() - t0, "net_steps": net_steps or steps, "net_lr": net_lr,
                    "net_lr_scale": net_lr_scale}
        for name, mod, hist in (("poly", poly, h_poly), ("neural", net, h_net)):
            rep[obj][name] = {"train": scores(mod, m), "val_history": hist, "f": f_curve(mod),
                              "rho": float(mod.rho), "H": float(mod.H), "eps": float(mod.eps)}
            if obj == "joint":
                rep[obj][name]["test"] = scores(mod, mt)
            tr = rep[obj][name]["train"]
            print(f"{date} {obj:>8} {name:>6}: cost {tr['cost']:8.0f} (spx {tr['cost_spx']:7.0f}, vix {tr['cost_vix']:7.0f})  "
                  f"SPX {tr['spx_rmse_volpts']:.2f}  VIX {tr['vix_rmse_volpts']:.2f}", flush=True)
        out_path.write_text(json.dumps(rep, default=float))


def summarise():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reps = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("20*.json")) if len(p.stem) == 10}
    v2 = {p.stem[:10]: json.loads(p.read_text()) for p in sorted(OUT.glob("20*_v2.json")) if len(p.stem) == 13}
    v2xi = {p.stem[:10]: json.loads(p.read_text()) for p in sorted(OUT.glob("20*_xiadj_v2.json"))}
    rows = {}
    for d, r in reps.items():
        g = lambda o, n, s="train": r[o][n][s]  # noqa: E731
        rows[d] = {
            "quintic_start": {k: r["quintic_start"]["train"][k] for k in ("cost", "spx_rmse_volpts", "vix_rmse_volpts")},
            **{f"{o}_{n}": {k: g(o, n)[k] for k in ("cost", "cost_spx", "cost_vix", "spx_rmse_volpts", "vix_rmse_volpts",
                                                    "spx_inside_bidask_pct", "vix_inside_bidask_pct")}
               for o in OBJECTIVES for n in ("poly", "neural") if o in r},
            "test": {n: {k: g("joint", n, "test")[k] for k in ("cost", "spx_rmse_volpts", "vix_rmse_volpts")}
                     for n in ("poly", "neural")} if "joint" in r else None,
            "test_quintic_start": {k: r["quintic_start"]["test"][k] for k in ("cost", "spx_rmse_volpts", "vix_rmse_volpts")},
            "joint_gain_pct": 100 * (1 - g("joint", "neural")["cost"] / g("joint", "poly")["cost"]) if "joint" in r else None,
        }
        for key, src in (("v2", v2), ("v2_xiadj", v2xi)):   # retrained with the step sizes that work (--v2)
            if d not in src:
                continue
            n2, p2 = src[d]["joint"]["neural"], src[d]["joint"]["poly"]
            rows[d][key] = {"poly": {k: p2["train"][k] for k in ("cost", "spx_rmse_volpts", "vix_rmse_volpts")},
                             "neural": {k: n2["train"][k] for k in ("cost", "spx_rmse_volpts", "vix_rmse_volpts")},
                             "test_poly_cost": p2["test"]["cost"], "test_neural_cost": n2["test"]["cost"],
                             "gain_pct": 100 * (1 - n2["train"]["cost"] / p2["train"]["cost"]),
                             "net_steps": src[d]["joint"]["net_steps"], "net_lr": src[d]["joint"]["net_lr"],
                             "net_lr_scale": src[d]["joint"]["net_lr_scale"]}
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=1))

    B, O = "#2a78d6", "#eb6834"
    dates = list(reps)
    fig, ax = plt.subplots(2, len(dates), figsize=(2.6 * len(dates), 4.8))
    u = np.linspace(-4, 4, 161)
    for j, d in enumerate(dates):
        r = reps[d]
        a = ax[0][j]
        for n, c, mk in (("poly", B, "o"), ("neural", O, "s")):
            for o, fill in (("spx_only", "none"), ("vix_only", "none"), ("joint", c)):
                if o in r:
                    t = r[o][n]["train"]
                    a.plot(t["spx_rmse_volpts"], t["vix_rmse_volpts"], mk, color=c, mfc=fill, ms=6)
                    a.annotate({"spx_only": "SPX only", "vix_only": "VIX only", "joint": "joint"}[o],
                               (t["spx_rmse_volpts"], t["vix_rmse_volpts"]), fontsize=5.5, xytext=(4, 3),
                               textcoords="offset points", color=c)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_title(d, fontsize=8)
        a.set_xlabel("SPX RMSE (vol pts)", fontsize=7)
        a.tick_params(labelsize=6)
        b = ax[1][j]
        if "joint" in r:
            b.plot(u, r["joint"]["poly"]["f"], color=B, lw=1.4, label="quintic")
            b.plot(u, r["joint"]["neural"]["f"], color=O, lw=1.4, label="quintic + network")
        b.set_ylim(-4, 8)
        b.set_xlabel("driver u = X/s", fontsize=7)
        b.tick_params(labelsize=6)
        b.grid(alpha=0.2, lw=0.4)
    ax[0][0].set_ylabel("VIX RMSE (vol pts)", fontsize=7)
    ax[1][0].set_ylabel("volatility function f(u)", fontsize=7)
    ax[1][0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "neural_vol.png", dpi=170)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("date", nargs="?")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--xi", default="market", choices=["market", "vix", "zero_bid"],
                    help="forward variance curve: the pipeline's, rescaled to the VIX market, or with zero-bid SPX wings")
    ap.add_argument("--v2", action="store_true",
                    help="joint objective only; the network trained 800 steps with lr 1e-3 for the quintic and 1e-2 "
                         "for the network (the step sizes that work in single_smile.py); writes <date>_v2.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.summarise:
        summarise()
    elif a.v2:
        run(a.date, xi_mode=a.xi, only_joint=True, net_steps=800, net_lr=1e-3, net_lr_scale=10.0, suffix="_v2")
    else:
        run(a.date, xi_mode=a.xi)
