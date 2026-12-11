"""Known-answer test for the network inside the model: can it find a volatility function we planted?

    uv run python scripts/planted_truth.py --lam 0.25 --tag even          # ~25 min
    uv run python scripts/planted_truth.py --lam 0.25 --tag even --full   # trained at full resolution
    uv run python scripts/planted_truth.py --summarise

On real quotes the network inside the model (models/neural_vol.py) lowers the objective by at
most 1.5%. That is only evidence that the quintic is not the constraint if the same training
would have found a better function had one existed. So we plant one:

  * take a real day's quote layout (maturities, strikes, half-spreads, xi_0);
  * replace every quote by the price under a "true" model whose volatility function is
        f_true(u) = quintic(u) + lam * u^2,
    with the quintic of that day's best fit. The quintic has only odd powers and a constant,
    so the even term is something it cannot express;
  * fit the polynomial alone, then polynomial + network warm-started from it, with exactly the
    training loop used on real data.

If the network closes most of the gap the polynomial leaves, the real-data result means what it
says. If it does not, the real-data result says nothing about the polynomial. Writes
reports/planted/<tag>.json and, with --summarise, reports/planted/planted.png.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import time

import numpy as np
import torch

from spxvix.data.config import CLEAN, ROOT
from spxvix.models import calibrate_mc as cm
from spxvix.models.neural_vol import GH_W, GH_X, NeuralVol, evaluate, train

OUT = ROOT / "reports" / "planted"
LAYOUT_DATE = "2023-03-15"
TRUTH_PATHS = 400_000
U_PLOT = np.linspace(-4, 4, 161)


class PlantedVol(NeuralVol):
    """The quintic plus lam * u^2: a fixed, known, non-quintic volatility function."""

    def __init__(self, theta, lam: float):
        super().__init__(theta, use_net=False)
        self.lam = lam

    def f(self, u):
        return super().f(u) + self.lam * u**2


def planted_day(truth: NeuralVol, m: cm.MarketDay) -> cm.MarketDay:
    """m with every quote replaced by the truth model's price (quotes it cannot price are dropped)."""
    e = evaluate(truth, m, n_paths=TRUTH_PATHS, seed=777)
    ok_s, ok_v = np.isfinite(e["spx_model_iv"]), np.isfinite(e["vix_model_iv"])
    spx = m.spx.assign(iv_mid=e["spx_model_iv"])[ok_s].reset_index(drop=True)
    vix = m.vix.assign(iv_mid=e["vix_model_iv"])[ok_v].reset_index(drop=True)
    fut = m.vix_fut.assign(F=e["vix_model_fut"])
    return dataclasses.replace(m, spx=spx, vix=vix, vix_fut=fut)


def f_curve(model) -> list:
    """f on U_PLOT, scaled so E[f(Z)^2] = 1 (g_0 absorbs the scale, so only the shape matters)."""
    with torch.no_grad():
        norm = torch.sqrt((model.f(GH_X) ** 2 * GH_W).sum())
        return (model.f(torch.tensor(U_PLOT)) / norm).tolist()


def scores(model, m) -> dict:
    e = evaluate(model, m, n_paths=200_000)
    return {k: v for k, v in e.items() if not k.endswith(("_iv", "_fut"))}


def run(lam: float, tag: str, steps: int, full: bool, net_lr_scale: float):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    theta0 = np.load(ROOT / "reports" / "uq" / f"chain_{LAYOUT_DATE}.npz")["map"]
    m_real = cm.load_market_day(CLEAN, LAYOUT_DATE)
    truth = PlantedVol(theta0, lam)
    t0 = time.time()
    m = planted_day(truth, m_real)
    rep = {"lam": lam, "layout_date": LAYOUT_DATE, "theta0": theta0.tolist(), "steps": steps, "full": full,
           "net_lr_scale": net_lr_scale, "n": {"spx": len(m.spx), "vix": len(m.vix), "fut": len(m.vix_fut)},
           "u": U_PLOT.tolist(), "f_true": f_curve(truth),
           # Noise floor: the truth itself re-priced with fresh paths. No fit can do better.
           "truth": scores(truth, m)}
    print(f"planted {tag}: truth re-priced cost {rep['truth']['cost']:.1f}", flush=True)
    kw = dict(steps=steps, verbose=False, fast=not full, net_lr_scale=net_lr_scale)
    poly = NeuralVol(theta0, use_net=False)
    rep["start"] = scores(poly, m)
    h_poly = train(poly, m, **kw)
    net = NeuralVol(theta0, use_net=True)
    net.load_state_dict(copy.deepcopy(poly.state_dict()))
    h_net = train(net, m, seed=1, **kw)
    for name, mod, h in (("poly", poly, h_poly), ("neural", net, h_net)):
        rep[name] = {"scores": scores(mod, m), "val_history": h, "f": f_curve(mod),
                     "rho": float(mod.rho), "H": float(mod.H), "eps": float(mod.eps)}
        s = rep[name]["scores"]
        print(f"planted {tag} {name:>6}: cost {s['cost']:8.1f}  SPX {s['spx_rmse_volpts']:.2f}  "
              f"VIX {s['vix_rmse_volpts']:.2f}", flush=True)
    c0, ct = rep["start"]["cost"], rep["truth"]["cost"]
    cp, cn = rep["poly"]["scores"]["cost"], rep["neural"]["scores"]["cost"]
    rep["gap_closed_pct"] = float(100 * (cp - cn) / max(cp - ct, 1e-9))
    rep["seconds"] = time.time() - t0
    print(f"planted {tag}: start {c0:.0f}, poly {cp:.0f}, neural {cn:.0f}, floor {ct:.0f}; "
          f"network closes {rep['gap_closed_pct']:.0f}% of the gap the polynomial leaves", flush=True)
    (OUT / f"{tag}.json").write_text(json.dumps(rep, default=float))


def summarise():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reps = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if p.stem != "summary"}
    rows = {t: {"lam": r["lam"], "full": r["full"], "steps": r["steps"], "floor": r["truth"]["cost"],
                "start": r["start"]["cost"], "poly": r["poly"]["scores"]["cost"],
                "neural": r["neural"]["scores"]["cost"], "gap_closed_pct": r["gap_closed_pct"]}
            for t, r in reps.items()}
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=1))
    fig, ax = plt.subplots(1, len(reps), figsize=(3.4 * len(reps), 3.0), squeeze=False)
    for a, (t, r) in zip(ax[0], reps.items()):
        u = np.array(r["u"])
        a.plot(u, r["f_true"], color="#14213d", lw=2.2, label="planted truth")
        a.plot(u, r["poly"]["f"], color="#2a78d6", lw=1.4, ls="--", label="best quintic")
        a.plot(u, r["neural"]["f"], color="#eb6834", lw=1.4, label="quintic + network")
        a.set_title(f"{t}: network closes {r['gap_closed_pct']:.0f}% of the gap", fontsize=8)
        a.set_xlabel("driver u = X/s", fontsize=8)
        a.set_ylim(-4, 8)
        a.grid(alpha=0.2, lw=0.4)
        a.tick_params(labelsize=7)
    ax[0][0].set_ylabel("volatility function f(u)", fontsize=8)
    ax[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "planted.png", dpi=170)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.25)
    ap.add_argument("--tag", default="even")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--full", action="store_true", help="train on the full-resolution pricer")
    ap.add_argument("--net-lr-scale", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    summarise() if a.summarise else run(a.lam, a.tag, a.steps, a.full, a.net_lr_scale)
