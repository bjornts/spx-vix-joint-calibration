"""Posterior uncertainty bands for the joint calibration, checked three ways.

    uv run python scripts/uq_bands.py 2025-06-04 2020-03-12 2023-03-15 2024-08-07

Per date:
1. Surrogate multi-start MAP (as in surrogate_vs_mc.py).
2. Posterior by ensemble MCMC, "naive" (n_b quotes) and "adjusted" (AR(1) n_eff) likelihoods,
   plus the Gauss-Newton Laplace approximation for comparison.
3. Bands: epistemic (smile under theta draws) and predictive (+ block noise s_b * half-spread).
4. MC check: re-price N_MC posterior draws with full Monte Carlo and compare the per-quote
   posterior spread with the surrogate's (does the surrogate carry the uncertainty, not just
   the point?).
5. Coverage check: leave each SPX expiry out in turn, refit MAP and posterior without it, and
   count how many held-out mids land inside the 50% / 90% predictive intervals (pooled).

Dates are independent: run one process per date in parallel, then `--summarise`.

Writes reports/uq/<date>.json, reports/uq/chain_<date>.npz, reports/uq/bands_<date>.png and
reports/uq/summary.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

from spxvix.data.config import CLEAN, ROOT  # noqa: E402
from spxvix.models import calibrate_mc as cm  # noqa: E402
from spxvix.surrogate.calibrate import SurrogateObjective, calibrate  # noqa: E402
from spxvix.surrogate.posterior import Posterior, ensemble_sample, init_walkers  # noqa: E402
from spxvix.surrogate.train import load_model  # noqa: E402

NAMES = ["rho", "H", "log_eps", "log_a0", "log_a3", "log_a5"]
WALKERS, STEPS, BURN = 32, 1600, 600
COV_STEPS, COV_BURN = 700, 250
N_DRAWS = 200          # posterior draws pushed through the surrogate for bands
N_MC = 12              # of which re-priced with full MC
MC_PATHS = 60_000


def run_chain(obj, theta_map, jac, adjust, seed=0, steps=STEPS, burn=BURN):
    post = Posterior(obj, theta_map, adjust=adjust)
    cov = post.laplace_cov(theta_map, jac)
    p0 = init_walkers(theta_map, cov, WALKERS, cm.LOWER, cm.UPPER, seed=seed)
    t0 = time.time()
    ch = ensemble_sample(post.log_prob, p0, steps, burn, seed=seed)
    return post, cov, ch, time.time() - t0


def draws(ch, n, seed=0):
    rng = np.random.default_rng(seed)
    return ch.samples[rng.choice(len(ch.samples), n, replace=False)]


def predict(obj, post, thetas, seed=0):
    """Epistemic draws (model quotes) and predictive draws (+ noise) for every quote."""
    rng = np.random.default_rng(seed)
    spx, vix, fut, spx_p, vix_p, fut_p = [], [], [], [], [], []
    for th in thetas:
        s_iv = obj.spx_iv(th)
        v_iv, f = obj.vix(th)
        s = post.scale_draw(th, rng)
        spx.append(s_iv)
        vix.append(v_iv)
        fut.append(f)
        spx_p.append(s_iv + s["spx"] * obj.spx_hs * rng.standard_normal(len(s_iv)))
        vix_p.append(v_iv + s["vix"] * obj.vix_hs * rng.standard_normal(len(v_iv)))
        fut_p.append(f + s["fut"] * cm.FUTURE_TICK * rng.standard_normal(len(f)))
    return {k: np.array(v) for k, v in
            dict(spx=spx, vix=vix, fut=fut, spx_pred=spx_p, vix_pred=vix_p, fut_pred=fut_p).items()}


def param_summary(ch):
    q = np.percentile(ch.samples, [5, 50, 95], axis=0)
    return {n: {"p05": float(q[0, i]), "p50": float(q[1, i]), "p95": float(q[2, i])} for i, n in enumerate(NAMES)}


def coverage(m, model, theta_map, seed=0):
    """Leave each SPX expiry out in turn: MAP (warm-started at the full-data MAP) and posterior
    on the rest, predictive intervals for the held-out mids. Hits are pooled over expiries."""
    tags = ("naive", "adjusted")
    hits = {t: {50: [], 90: []} for t in tags}
    width = {t: {50: [], 90: []} for t in tags}
    model_hits = {t: [] for t in tags}
    per_expiry = []
    for hold in sorted(m.spx.expiry_key.unique()):
        fit_m = dataclasses.replace(m, spx=m.spx[m.spx.expiry_key != hold].reset_index(drop=True))
        test_m = dataclasses.replace(m, spx=m.spx[m.spx.expiry_key == hold].reset_index(drop=True))
        test_obj = SurrogateObjective(test_m, model)
        if test_obj.in_domain.sum() == 0:
            continue
        obj = SurrogateObjective(fit_m, model)
        sol = least_squares(obj.residuals, theta_map, bounds=(cm.LOWER, cm.UPPER), x_scale="jac",
                            diff_step=1e-3, max_nfev=200)
        mid = test_obj.spx_mid[test_obj.in_domain]
        row = {"expiry": hold, "n": int(len(mid))}
        for adjust in (False, True):
            tag = "adjusted" if adjust else "naive"
            post, _, ch, _ = run_chain(obj, sol.x, sol.jac, adjust, seed, COV_STEPS, COV_BURN)
            rng = np.random.default_rng(seed)
            ivs, pred = [], []
            for th in draws(ch, N_DRAWS, seed):
                s = post.scale_draw(th, rng)["spx"]
                iv = test_obj.spx_iv(th)
                ivs.append(iv)
                pred.append(iv + s * test_obj.spx_hs * rng.standard_normal(len(iv)))
            ivs = np.array(ivs)[:, test_obj.in_domain]
            pred = np.array(pred)[:, test_obj.in_domain]
            lo_m, hi_m = np.nanpercentile(ivs, [5, 95], axis=0)
            model_hits[tag] += ((mid >= lo_m) & (mid <= hi_m)).tolist()
            for lvl in (50, 90):
                lo, hi = np.nanpercentile(pred, [50 - lvl / 2, 50 + lvl / 2], axis=0)
                h = (mid >= lo) & (mid <= hi)
                hits[tag][lvl] += h.tolist()
                width[tag][lvl] += (100 * (hi - lo)).tolist()
                row[f"{tag}_cover_{lvl}"] = float(h.mean())
        per_expiry.append(row)
        print(f"   held out {hold[:10]}: " + ", ".join(f"{k} {v:.2f}" for k, v in row.items() if "cover" in k),
              flush=True)
    out = {"per_expiry": per_expiry, "n_quotes": len(hits["naive"][50])}
    for t in tags:
        out[t] = {"model_band_cover_90": float(np.mean(model_hits[t])),
                  **{f"cover_{lvl}": float(np.mean(hits[t][lvl])) for lvl in (50, 90)},
                  **{f"width_{lvl}_volpts": float(np.median(width[t][lvl])) for lvl in (50, 90)}}
    return out


def plot_bands(m, obj, pred_adj, pred_naive, theta_map, path):
    """Shaded: naive posterior (dark = 90% model band, light = 90% predictive).
    Dashed: the 90% model band under the AR(1)-adjusted likelihood."""
    spx = m.spx.assign(i=np.arange(len(m.spx)))
    vix = m.vix.assign(i=np.arange(len(m.vix)))
    ks = [k for k in sorted(spx.expiry_key.unique()) if obj.in_domain[spx.expiry_key == k].any()]
    kv = sorted(vix.expiry_key.unique())
    ncol = max(len(ks), len(kv))
    fig, axes = plt.subplots(2, ncol, figsize=(2.9 * ncol, 5.6))
    for ax in axes.ravel():
        ax.set_visible(False)
    map_s, (map_v, _) = obj.spx_iv(theta_map), obj.vix(theta_map)
    C, D = "#eb6834", "#7a3a1c"

    def q(pred, key, i, lvl=90):
        return 100 * np.nanpercentile(pred[key][:, i], [50 - lvl / 2, 50 + lvl / 2], axis=0)

    def panel(ax, g, x, key, mid, mapv, hs):
        ax.set_visible(True)
        lo, hi = q(pred_naive, f"{key}_pred", g.i)
        ax.fill_between(x, lo, hi, color=C, alpha=0.15, lw=0)
        lo, hi = q(pred_naive, key, g.i)
        ax.fill_between(x, lo, hi, color=C, alpha=0.5, lw=0)
        lo, hi = q(pred_adj, key, g.i)
        ax.plot(x, lo, color=D, lw=0.8, ls="--")
        ax.plot(x, hi, color=D, lw=0.8, ls="--")
        ax.plot(x, 100 * mapv[g.i], color=C, lw=1.3)
        ax.errorbar(x, 100 * mid, yerr=100 * hs, fmt="o", ms=2.2, color="#2a78d6", elinewidth=0.8)
        ax.tick_params(labelsize=7)

    for ax, key in zip(axes[0], ks):
        g = spx[(spx.expiry_key == key) & obj.in_domain].sort_values("k")
        panel(ax, g, g.k, "spx", g.iv_mid, map_s, g.half_spread)
        ax.set_title(f"SPX {g.tau.iloc[0] * 365:.0f}d", fontsize=8)
        ax.set_xlabel("log-moneyness k", fontsize=7)
    for ax, key in zip(axes[1], kv):
        g = vix[vix.expiry_key == key].sort_values("strike")
        panel(ax, g, g.strike, "vix", g.iv_mid, map_v, g.half_spread)
        ax.set_title(f"VIX {g.tau.iloc[0] * 365:.0f}d", fontsize=8)
        ax.set_xlabel("VIX strike", fontsize=7)
        lo, hi = ax.get_ylim()
        ax.set_ylim(max(lo, 0), hi)
    axes[0][0].set_ylabel("implied vol (%)", fontsize=8)
    axes[1][0].set_ylabel("implied vol (%)", fontsize=8)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Line2D([], [], color="#2a78d6", marker="o", ls="", ms=3, label="market bid-ask"),
                        Line2D([], [], color=C, lw=1.3, label="calibrated (MAP)"),
                        Patch(color=C, alpha=0.5, label="90% parameter band"),
                        Patch(color=C, alpha=0.15, label="90% predictive band"),
                        Line2D([], [], color=D, lw=0.8, ls="--", label="90% parameter band, AR(1)-adjusted")],
               loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def replot(d, kind="grid_mlp"):
    """Redraw a date's bands from its saved chains (no re-sampling)."""
    model = load_model(kind)
    m = cm.load_market_day(CLEAN, d)
    obj = SurrogateObjective(m, model)
    z = np.load(ROOT / "reports" / "uq" / f"chain_{d}.npz")
    preds = {}
    for tag, adjust in (("naive", False), ("adjusted", True)):
        post = Posterior(obj, z["map"], adjust=adjust)
        preds[tag] = predict(obj, post, z[tag][np.random.default_rng(0).choice(len(z[tag]), N_DRAWS, replace=False)])
    plot_bands(m, obj, preds["adjusted"], preds["naive"], z["map"], ROOT / "reports" / "uq" / f"bands_{d}.png")


def main(dates, kind="grid_mlp", do_coverage=True):
    model = load_model(kind)
    out = ROOT / "reports" / "uq"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for d in dates:
        m = cm.load_market_day(CLEAN, d)
        sols, obj, secs = calibrate(m, model, 32)
        best = sols[0]
        rep = {"date": d, "map_seconds": secs, "map": dict(zip(NAMES, best.x.tolist()))}
        chains = {}
        for adjust in (False, True):
            post, cov, ch, t = run_chain(obj, best.x, best.jac, adjust)
            tag = "adjusted" if adjust else "naive"
            chains[tag] = (post, ch)
            rep[tag] = {"seconds": t, "evals": WALKERS * STEPS, "acceptance": ch.acceptance,
                        "tau_int_max": float(ch.tau_int.max()), "n_eff_samples": ch.n_eff_samples,
                        "phi": post.phi, "n": post.n, "n_eff": post.n_eff,
                        "params": param_summary(ch),
                        "laplace_sd": dict(zip(NAMES, np.sqrt(np.clip(np.diag(cov), 0, None)).tolist())),
                        "mcmc_sd": dict(zip(NAMES, ch.samples.std(0).tolist()))}
            print(f"{d} {tag:>8}: {t:5.0f}s, acc {ch.acceptance:.2f}, tau {ch.tau_int.max():.0f}, "
                  f"ESS {ch.n_eff_samples:.0f}, phi {post.phi['spx']:.2f}/{post.phi['vix']:.2f}, "
                  f"n_eff {post.n_eff['spx']:.1f}/{post.n_eff['vix']:.1f}/{post.n_eff['fut']:.0f}", flush=True)
        post_a, ch_a = chains["adjusted"]
        post_n, ch_n = chains["naive"]
        th_a = draws(ch_a, N_DRAWS)
        pred_a = predict(obj, post_a, th_a)
        pred_n = predict(obj, post_n, draws(ch_n, N_DRAWS))
        for tag, pr in (("naive", pred_n), ("adjusted", pred_a)):
            w = lambda x: float(100 * np.nanmedian(np.diff(np.nanpercentile(x, [5, 95], axis=0), axis=0)))  # noqa: E731
            rep[tag]["band90_median_width"] = {
                "spx_model_volpts": w(pr["spx"][:, obj.in_domain]), "spx_pred_volpts": w(pr["spx_pred"][:, obj.in_domain]),
                "vix_model_volpts": w(pr["vix"]), "vix_pred_volpts": w(pr["vix_pred"]),
                "fut_model_dollars": w(pr["fut"]) / 100, "fut_pred_dollars": w(pr["fut_pred"]) / 100,
                "vix_nan_draw_pct": float(100 * np.mean(np.isnan(pr["vix"]).any(axis=1)))}
        # MC check of the epistemic band on SPX: same theta draws, surrogate vs full MC.
        t0 = time.time()
        th_mc = th_a[:N_MC]
        mc = np.array([cm.model_quotes(th, m, MC_PATHS, seed=7)[0] for th in th_mc])
        sur = np.array([obj.spx_iv(th) for th in th_mc])
        dom = obj.in_domain & np.all(np.isfinite(mc), axis=0)
        sd_mc, sd_sur = mc[:, dom].std(0), sur[:, dom].std(0)
        rep["mc_check"] = {"draws": N_MC, "paths": MC_PATHS, "seconds": time.time() - t0,
                           "median_sd_mc_volpts": float(100 * np.median(sd_mc)),
                           "median_sd_surrogate_volpts": float(100 * np.median(sd_sur)),
                           "corr_sd_across_quotes": float(np.corrcoef(sd_mc, sd_sur)[0, 1]),
                           "rmse_surrogate_vs_mc_volpts": float(100 * np.sqrt(np.mean((sur[:, dom] - mc[:, dom]) ** 2)))}
        print(f"{d} MC check: posterior sd MC {rep['mc_check']['median_sd_mc_volpts']:.2f} vs surrogate "
              f"{rep['mc_check']['median_sd_surrogate_volpts']:.2f} vol pts", flush=True)
        if do_coverage:
            rep["coverage"] = coverage(m, model, best.x)
            c = rep["coverage"]
            print(f"{d} coverage ({len(c['per_expiry'])} expiries, {c['n_quotes']} quotes): naive "
                  f"{c['naive']['cover_50']:.2f}/{c['naive']['cover_90']:.2f}, adjusted "
                  f"{c['adjusted']['cover_50']:.2f}/{c['adjusted']['cover_90']:.2f}", flush=True)
        plot_bands(m, obj, pred_a, pred_n, best.x, out / f"bands_{d}.png")
        np.savez_compressed(out / f"chain_{d}.npz", adjusted=ch_a.samples, naive=ch_n.samples, map=best.x)
        (out / f"{d}.json").write_text(json.dumps(rep, indent=2, default=float))
        summary[d] = rep


def summarise():
    out = ROOT / "reports" / "uq"
    s = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob("20*.json"))}
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    n = sum(r["coverage"]["n_quotes"] for r in s.values())
    for t in ("naive", "adjusted"):
        c = {key: sum(r["coverage"][t][key] * r["coverage"]["n_quotes"] for r in s.values()) / n
             for key in ("cover_50", "cover_90", "model_band_cover_90")}
        print(f"{t:>8}: pooled predictive coverage 50% -> {c['cover_50']:.2f}, 90% -> {c['cover_90']:.2f}; "
              f"model-only 90% band -> {c['model_band_cover_90']:.2f}  ({n} held-out quotes)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dates", nargs="*", default=["2025-06-04"])
    ap.add_argument("--model", default="grid_mlp", choices=["grid_mlp", "deeponet"])
    ap.add_argument("--no-coverage", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--replot", action="store_true", help="redraw bands from saved chains")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.summarise:
        summarise()
    elif a.replot:
        [replot(d, a.model) for d in a.dates]
    else:
        main(a.dates, a.model, not a.no_coverage)
