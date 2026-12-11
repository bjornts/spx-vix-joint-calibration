"""Plotting and table helpers for spxvix_showcase.ipynb, kept here so the notebook reads as a story.

Everything here only formats results: the computations live in src/spxvix and scripts/.
"""

from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from spxvix.data.config import ROOT
from spxvix.models import calibrate_mc as cm

REPORTS = ROOT / "reports"
DATES = ("2025-06-04", "2020-03-12", "2023-03-15", "2024-08-07")
LABELS = {"2025-06-04": "calm", "2020-03-12": "Covid crash", "2023-03-15": "bank stress", "2024-08-07": "after a VIX spike"}
B, O, INK, GREY = "#2a78d6", "#eb6834", "#14213d", "#8a8f98"


def style():
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.grid": True, "grid.alpha": 0.2, "grid.linewidth": 0.4})


# ---------------------------------------------------------------- 1. simulator
def plot_spx_smiles(ks, res):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for i, T in enumerate(res.maturities):
        ax.plot(ks, 100 * res.iv[i], label=f"{T * 365:.0f} days")
    ax.set_xlabel("log-strike  ln(K/F)")
    ax.set_ylabel("implied volatility (%)")
    ax.legend(frameon=False)
    ax.set_title("SPX smiles from the simulator", fontsize=10)


def scheme_comparison(params, xi0, price_spx, n_paths=400_000):
    """Error of Euler and of the trapezoid scheme against a fine reference, on a 30-day smile."""
    T, kk = np.array([30 / 365]), np.linspace(-0.12, 0.05, 10)
    ref = price_spx(params, xi0, T, kk, n_paths=n_paths, seed=1, steps_per_year=32 * 365)
    rows = []
    for per_day in (1, 4):
        for scheme in ("euler", "trapezoid"):
            iv = price_spx(params, xi0, T, kk, n_paths=n_paths, seed=2, steps_per_year=per_day * 365, scheme=scheme).iv[0]
            rows.append({"steps per day": per_day, "scheme": scheme,
                         "mean error (vol pts)": 100 * np.abs(iv - ref.iv[0]).mean(),
                         "max error (vol pts)": 100 * np.abs(iv - ref.iv[0]).max()})
    noise = 100 * np.sqrt(2) * ref.iv_stderr.mean()
    return pd.DataFrame(rows).round(2), noise


def plot_vix_smile(K, v):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(K, 100 * v.iv, color=O)
    ax.axvline(v.future, color=INK, ls=":", lw=1)
    ax.set_xlabel("VIX strike (dotted: model VIX future)")
    ax.set_ylabel("implied volatility (%)")
    ax.set_title("VIX smile from exact quadrature: no simulation", fontsize=10)


# ---------------------------------------------------------------- 2. surrogate
def surrogate_scores(T_, nets, te) -> pd.DataFrame:
    rows = []
    for kind, net in nets.items():
        m = T_.metrics(net, te)
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(200):
                T_.predict_grid(net, te["theta"][:1], te["xi"][:1])
            ms = (time.perf_counter() - t0) / 200 * 1e3
        rows.append({"network": {"grid_mlp": "grid network", "deeponet": "DeepONet"}[kind],
                     "parameters": sum(p.numel() for p in net.parameters()), "error (vol pts)": m["rmse_volpts"],
                     "noise in the labels": m["label_noise_volpts"], "network's own error": m["excess_rmse_volpts"],
                     "ms per surface": ms})
    return pd.DataFrame(rows).set_index("network").round(3)


def plot_surrogate_example(T_, G, net, te, i=7):
    with torch.no_grad():
        pred = torch.exp(T_.predict_grid(net, te["theta"][i:i + 1], te["xi"][i:i + 1]))[0].numpy()
    iv, se, ok = te["iv"][i].numpy(), te["se"][i].numpy(), te["mask"][i].numpy().astype(bool)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for a, j in zip(ax, (1, 3, 6)):
        a.errorbar(G.Z[ok[j]], 100 * iv[j][ok[j]], yerr=200 * se[j][ok[j]], fmt="o", ms=3, color=B,
                   label="simulator (±2 s.e.)")
        a.plot(G.Z, 100 * pred[j], color=O, label="surrogate")
        a.set_title(f"{G.TAU_DAYS[j]} days", fontsize=10)
        a.set_xlabel("standardised strike z")
    ax[0].set_ylabel("implied volatility (%)")
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("A surface the surrogate never saw", fontsize=10)


# ---------------------------------------------------------------- 3. calibration
def plot_fit(m, rep):
    spx, vix = m.spx.assign(model=rep["spx_model_iv"]), m.vix.assign(model=rep["vix_model_iv"])
    s_keys = spx.groupby("expiry_key").tau.first().sort_values().index
    v_keys = m.vix_fut.sort_values("tau").expiry_key
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.6))
    for a, key in zip(ax[0], s_keys[[0, 2, 4]]):
        g = spx[spx.expiry_key == key].sort_values("k")
        a.errorbar(g.k, 100 * g.iv_mid, yerr=100 * g.half_spread, fmt="o", ms=2.5, color=B, label="market (bid–ask)")
        a.plot(g.k, 100 * g.model, color=O, lw=2, label="model")
        a.set_title(f"SPX, {g.tau.iloc[0] * 365:.0f} days", fontsize=10)
        a.set_xlabel("log-strike")
    for a, key in zip(ax[1], v_keys):
        g = vix[vix.expiry_key == key].sort_values("strike")
        a.errorbar(g.strike, 100 * g.iv_mid, yerr=100 * g.half_spread, fmt="o", ms=2.5, color=B)
        a.plot(g.strike, 100 * g.model, color=O, lw=2)
        a.set_title(f"VIX, {g.tau.iloc[0] * 365:.0f} days", fontsize=10)
        a.set_xlabel("VIX strike")
    ax[0][0].set_ylabel("implied volatility (%)")
    ax[1][0].set_ylabel("implied volatility (%)")
    ax[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()


# ---------------------------------------------------------------- 4. six years
def load_all_dates() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "all_dates" / "summary.csv", parse_dates=["date"])


def all_dates_table(df) -> pd.DataFrame:
    q = lambda s: s.quantile([0.1, 0.5, 0.9]).round(2).tolist()  # noqa: E731
    t = {"SPX error (vol pts)": q(df.spx_rmse), "VIX error (vol pts)": q(df.vix_rmse),
         "SPX quotes inside bid–ask (%)": q(df.spx_in_ba), "VIX quotes inside bid–ask (%)": q(df.vix_in_ba),
         "VIX futures, mean error (points)": q(df.fut_mean_err),
         "surrogate vs simulator at the fit (vol pts)": q(df.surrogate_vs_mc)}
    return pd.DataFrame(t, index=["10th pct", "median", "90th pct"]).T


def plot_six_years(df):
    fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    ax[0].semilogy(df.date, df.vix_rmse, ".", ms=3, color=O, label="VIX options")
    ax[0].semilogy(df.date, df.spx_rmse, ".", ms=3, color=B, label="SPX options")
    ax[0].yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
    ax[0].yaxis.set_minor_locator(NullLocator())
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax[0].set_ylabel("fit error (vol pts)")
    ax[0].legend(frameon=False, ncol=2)
    ax[1].plot(df.date, df.rho, ".", ms=3, color=B, label="ρ (correlation)")
    ax[1].plot(df.date, df.H, ".", ms=3, color=O, label="H (roughness)")
    ax[1].set_ylabel("calibrated value")
    ax[1].legend(frameon=False, ncol=2)
    ax[2].axhline(0, color=GREY, lw=0.6)
    ax[2].plot(df.date, df.consistency_gap, ".", ms=3, color=B, label="gap between the markets (Section 7)")
    ax[2].plot(df.date, df.fut_mean_err, ".", ms=3, color=O, label="model's VIX futures error")
    ax[2].set_ylim(-3.5, 1.5)
    ax[2].set_ylabel("vol points")
    ax[2].legend(frameon=False)
    fig.tight_layout()


def weekly_moves(df) -> str:
    wk = df.date.diff().dt.days.between(5, 9)
    mv = lambda c: (df[c] - df[c].shift(1))[wk].abs().median()  # noqa: E731
    return (f"Median week-to-week move: ρ {mv('rho'):.2f}, H {mv('H'):.2f} (H's allowed range is 0.9 wide). "
            f"{100 * (df.n_at_bound > 0).mean():.0f}% of dates have a parameter on the edge of its range.")


# ---------------------------------------------------------------- 5. posterior
def plot_posterior(date):
    z = np.load(REPORTS / "uq" / f"chain_{date}.npz")
    ch = z["naive"]
    names = ["ρ", "H", "log ε", "log α₀", "log α₃", "log α₅"]
    fig, ax = plt.subplots(1, 6, figsize=(13, 2.4))
    for j, a in enumerate(ax):
        a.hist(ch[:, j], bins=50, color=B, alpha=0.85)
        a.axvline(z["map"][j], color=O, lw=2)
        a.set_xlim(cm.LOWER[j], cm.UPPER[j])
        a.set_title(names[j], fontsize=10)
        a.set_yticks([])
        a.grid(False)
    fig.suptitle(f"Posterior on {date}; each axis spans the parameter's allowed range (orange: best fit)", fontsize=10)
    fig.tight_layout()


def posterior_table() -> pd.DataFrame:
    uq = json.loads((REPORTS / "uq" / "summary.json").read_text())
    rows = {}
    for d in DATES:
        r = uq[d]
        p, cv = r["naive"]["params"], r["coverage"]
        cov = lambda k: round(100 * cv["naive"][k])  # noqa: E731
        rows[f"{d} ({LABELS[d]})"] = {
            "ρ, 90% interval": f"[{p['rho']['p05']:.2f}, {p['rho']['p95']:.2f}]",
            "ε, 90% interval": f"[1/{np.exp(-p['log_eps']['p05']):.0f}, 1/{np.exp(-p['log_eps']['p95']):.0f}]",
            "H, 90% interval": f"[{p['H']['p05']:.2f}, {p['H']['p95']:.2f}]",
            "held-out quotes in 50% / 90% band": f"{cov('cover_50')}% / {cov('cover_90')}%",
            "spread across draws, surrogate / simulator": f"{r['mc_check']['median_sd_surrogate_volpts']:.2f} / "
                                                          f"{r['mc_check']['median_sd_mc_volpts']:.2f}"}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- 6. network inside the model
def single_smile_table() -> pd.DataFrame:
    rows = {}
    for d in DATES:
        p = REPORTS / "single_smile" / f"{d}_0.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        rs = r.get("restarts", [])
        rows[f"{d}, {r['days']:.0f}-day VIX"] = {
            "best quintic: objective": round(r["quintic"]["cost"]), "in bid–ask (%)": round(r["quintic"]["in_bidask_pct"]),
            "with network: objective": round(r["network"]["cost"]), "in bid–ask (%) ": round(r["network"]["in_bidask_pct"]),
            "network starts that improved": (f"{sum(x['cost'] < 0.9 * r['quintic']['cost'] for x in rs)} of {len(rs)}"
                                             if rs else "")}
    return pd.DataFrame(rows).T


def plot_single_smile(date="2025-06-04"):
    r = json.loads((REPORTS / "single_smile" / f"{date}_0.json").read_text())
    K, mid, hs = map(np.array, (r["strike"], r["iv_mid"], r["half_spread"]))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].errorbar(K, 100 * mid, yerr=100 * hs, fmt="o", ms=3, color=B, label="market (bid–ask)")
    ax[0].plot(K, 100 * np.array(r["quintic"]["iv"]), color=INK, ls="--", lw=1.4, label="best quintic")
    ax[0].plot(K, 100 * np.array(r["network"]["iv"]), color=O, lw=2, label="quintic + network")
    ax[0].set_xlabel("VIX strike")
    ax[0].set_ylabel("implied volatility (%)")
    ax[0].set_title(f"{date}: the {r['days']:.0f}-day VIX smile, fitted on its own", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8)
    u = np.array(r["u"])
    ax[1].plot(u, r["quintic"]["f"], color=INK, ls="--", lw=1.4, label="best quintic")
    ax[1].plot(u, r["network"]["f"], color=O, lw=2, label="quintic + network")
    ax[1].set_ylim(-4, 8)
    ax[1].set_xlabel("stress factor u = X/s")
    ax[1].set_ylabel("volatility function f(u)")
    ax[1].set_title("The function the network learned", fontsize=10)
    fig.tight_layout()


def joint_table() -> pd.DataFrame:
    """The joint objective on four dates: quintic vs quintic + network, in sample and on held-out maturities."""
    rows = {}
    for d in DATES:
        v2 = REPORTS / "neural_vol" / f"{d}_v2.json"
        if not v2.exists():
            continue
        a = json.loads(v2.read_text())
        old = json.loads((REPORTS / "neural_vol" / f"{d}.json").read_text())
        j = a["joint"]
        cp, cn = j["poly"]["train"]["cost"], j["neural"]["train"]["cost"]
        tp, tn = j["poly"]["test"]["cost"], j["neural"]["test"]["cost"]
        row = {"surrogate search": round(a["quintic_start"]["train"]["cost"]), "quintic, polished": round(cp),
               "+ network": round(cn), "change (%)": round(100 * (cn / cp - 1), 1),
               "held out: quintic": round(tp), "held out: + network": round(tn),
               "held out: change (%)": round(100 * (tn / tp - 1), 1),
               "first attempt: change (%)":
                   round(100 * (old["joint"]["neural"]["train"]["cost"] / old["joint"]["poly"]["train"]["cost"] - 1), 1)}
        xi = REPORTS / "neural_vol" / f"{d}_xiadj_v2.json"
        if xi.exists():
            b = json.loads(xi.read_text())["joint"]
            row |= {"consistent ξ0: quintic": round(b["poly"]["train"]["cost"]),
                    "consistent ξ0: + network": round(b["neural"]["train"]["cost"]),
                    "consistent ξ0: held out change (%)":
                        round(100 * (b["neural"]["test"]["cost"] / b["poly"]["test"]["cost"] - 1), 1)}
        rows[f"{d} ({LABELS[d]})"] = row
    t = pd.DataFrame(rows).T
    for c in t:
        if "%" not in c:
            t[c] = t[c].astype("Int64")
    return t


# ---------------------------------------------------------------- 7. gap
def gap_summary() -> str:
    c = pd.read_csv(REPORTS / "consistency.csv", parse_dates=["date"])
    inside = (~c.below_bid & ~c.above_ask).mean()
    return (f"{len(c)} date–expiry pairs. The SPX figure (at mid) is below the VIX figure at bid on "
            f"{100 * c.below_bid.mean():.0f}% of them, inside the VIX bid–ask on {100 * inside:.0f}%.")


def gap_table() -> pd.DataFrame:
    gi = pd.read_csv(REPORTS / "gap_investigation.csv")
    t = gi.assign(**{k: gi[k] - gi.vix_mid for k in ("base", "zero_bid", "tails", "dense")},
                  band=gi.band_hi - gi.band_lo, inside=(gi.vix_mid >= gi.band_lo) & (gi.vix_mid <= gi.band_hi))
    t = t.groupby("rank").agg(days=("days", "median"), as_built=("base", "median"), fine_integral=("dense", "median"),
                              flat_vol_tails=("tails", "median"), zero_bids_at_half_ask=("zero_bid", "median"),
                              spx_bid_ask_band_width=("band", "median"), vix_inside_spx_band=("inside", "mean"))
    t["vix_inside_spx_band"] = (100 * t.vix_inside_spx_band).round(0)
    t.index.name = "VIX expiry"
    return t.round(2).rename(columns=lambda s: s.replace("_", " "))


def plot_gap_vs_futures(df):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(df.consistency_gap, df.fut_mean_err, ".", ms=4, color=B)
    ax.axhline(0, color=GREY, lw=0.5)
    ax.axvline(0, color=GREY, lw=0.5)
    ax.set_xlabel("gap between the markets (vol pts)")
    ax.set_ylabel("model's VIX futures error (points)")
    ax.set_xlim(-3.5, 1)
    ax.set_ylim(-3.5, 1)
    corr = df[["consistency_gap", "fut_mean_err"]].corr().iloc[0, 1]
    ax.set_title(f"381 dates: correlation {corr:.2f}", fontsize=10)
