"""Build notebook/spxvix_showcase.ipynb: the project's code as one notebook, for submission.

    uv run --with nbformat --with nbconvert --with ipykernel python scripts/build_notebook.py
    cd notebook && uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute --inplace spxvix_showcase.ipynb

The notebook walks through the pipeline in the order of the report. Cells marked "live" run the
real code in seconds. Steps that take minutes to hours (training data, all 381 dates, MCMC,
training the network inside the model) load the results saved by the scripts named beside them.
The last section prints the full source of the core modules, so the notebook is complete on its own.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# One Model, Two Markets: code walkthrough

**CEE 292 final project.** This notebook is the project's code in one file. It follows the report:

1. the model and its Monte Carlo simulator;
2. the neural surrogate that replaces the simulator inside a calibration;
3. calibration, where the network searches and the simulator grades;
4. six years of calibrations (381 dates);
5. Bayesian uncertainty;
6. a neural network inside the model, trained through the simulation;
7. the model-free gap between the two markets.

**How to read it.** Cells marked *live* run the real code and take seconds. Steps that take minutes
to hours load results saved by the script named in the text. Section 8 prints the full source of the
core modules. The option data are licensed (OptionMetrics via WRDS) and are not included; the live
cells that touch market data were run on a machine that has them, and their outputs are stored here.
""")

code(r"""
import inspect, json, time, warnings
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import Code, display

from spxvix.data.config import CLEAN, DATA, ROOT
from spxvix.data.black import implied_vol
from spxvix.models import calibrate_mc as cm
from spxvix.models.forward_variance import ForwardVariance
from spxvix.models.quintic_ou import QuinticParams, VIX_WINDOW, price_spx, price_vix, simulate_paths

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
B, O, INK = "#2a78d6", "#eb6834", "#14213d"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

def show(obj):
    "Print the source of a function or class."
    display(Code(inspect.getsource(obj), language="python"))
""")

# ---------------------------------------------------------------- 1
md(r"""
## 1. The model and its simulator

The quintic Ornstein–Uhlenbeck model turns a hidden factor $X_t$ into volatility through a polynomial:

$$\frac{dS_t}{S_t}=\sigma_t\big(\rho\,dW_t+\sqrt{1-\rho^2}\,dW_t^\perp\big),\qquad \sigma_t=g_0(t)\,p(X_t),\qquad p(x)=\alpha_0+x+\alpha_3x^3+\alpha_5x^5 .$$

$g_0$ rescales so that $\mathbb E[\sigma_t^2]=\xi_0(t)$, the forward variance curve read off SPX options.
SPX options have no formula. Conditional on the path of $W$ the index is log-normal, so an option price
is an average of Black–Scholes prices over simulated paths. The time stepping is the delicate part:
`simulate_paths` steps $X$ exactly and uses a trapezoid rule with an Itô correction for the integrals.
""")
code("show(simulate_paths)")

md("**Live.** Price SPX smiles at three maturities with 100,000 paths, and time it.")
code(r"""
params = QuinticParams(rho=-0.7, H=-0.1, eps=1/52, alpha=(0.01, 1.0, 0.214, 0.227))
xi0 = ForwardVariance.flat(0.04)                       # 20% volatility at every horizon
taus, ks = np.array([14, 30, 91]) / 365, np.linspace(-0.25, 0.08, 23)
t0 = time.time(); r = price_spx(params, xi0, taus, ks, n_paths=100_000, seed=0); secs = time.time() - t0
fig, ax = plt.subplots(figsize=(6, 3.4))
for i, T in enumerate(taus):
    ax.plot(ks, 100 * r.iv[i], label=f"{T*365:.0f} days")
ax.set_xlabel("log-strike"); ax.set_ylabel("implied volatility (%)"); ax.legend(frameon=False)
print(f"{secs:.1f} s for 3 maturities x {len(ks)} strikes; largest Monte Carlo standard error {100*np.nanmax(r.iv_stderr):.2f} vol points")
""")

md(r"""
**Live: the comparison with the standard scheme.** Error of each scheme against a fine reference
(32 steps per day) on a 30-day smile near the money, 400,000 paths. The trapezoid scheme with the Itô
correction is clearly more accurate than Euler at the same cost. Errors near the printed noise level
cannot be resolved by this quick test; the report's table uses 600,000 paths and maturities to three months.
""")
code(r"""
T, kk, N = np.array([30 / 365]), np.linspace(-0.12, 0.05, 10), 400_000
ref = price_spx(params, xi0, T, kk, n_paths=N, seed=1, steps_per_year=32 * 365)
rows = []
for per_day in (1, 4):
    for scheme in ("euler", "trapezoid"):
        iv = price_spx(params, xi0, T, kk, n_paths=N, seed=2, steps_per_year=per_day * 365, scheme=scheme).iv[0]
        rows.append({"steps per day": per_day, "scheme": scheme, "mean abs error (vol pts)": 100 * np.abs(iv - ref.iv[0]).mean(),
                     "max abs error (vol pts)": 100 * np.abs(iv - ref.iv[0]).max()})
print(f"Monte Carlo noise in each comparison: about {100 * np.sqrt(2) * ref.iv_stderr.mean():.2f} vol points")
pd.DataFrame(rows).round(3)
""")

md(r"""
**VIX needs no simulation.** $\mathrm{VIX}_T^2$ is a polynomial in $X_T$, so futures and options are
one-dimensional integrals. *Live:* a VIX smile, and a check that the model reproduces
$\mathbb E[\mathrm{VIX}_T^2]=\frac1\Delta\int_T^{T+\Delta}\xi_0$ exactly, which matters in Section 7.
""")
code(r"""
Tv, K = 30 / 365, np.linspace(14, 45, 32)
v = price_vix(params, xi0, Tv, K)
second_moment = np.sqrt(v.future**2 + 2 * np.trapezoid(price_vix(params, xi0, Tv, np.linspace(0.5, 400, 8000)).price, np.linspace(0.5, 400, 8000)))
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot(K, 100 * v.iv, color=O); ax.axvline(v.future, color=INK, ls=":", lw=1)
ax.set_xlabel("VIX strike (dotted: VIX future)"); ax.set_ylabel("implied volatility (%)")
print(f"VIX future {v.future:.3f};  sqrt E[VIX^2] from the model's own option prices {second_moment:.3f};  from xi_0 {100*np.sqrt(0.04):.3f}")
""")

# ---------------------------------------------------------------- 2
md(r"""
## 2. The neural surrogate

The simulator is a map from settings to a volatility surface. We learn it once:

$$\mathcal G:\ (\theta,\ \xi_0)\ \longmapsto\ \sigma_{BS}(\tau,z),\qquad z=k\Big/\sqrt{\textstyle\int_0^\tau\xi_0},$$

with $\theta=(\rho,H,\log\varepsilon,\log\alpha_0,\log\alpha_3,\log\alpha_5)$, $\xi_0$ on ten knots, and the output on
10 maturities × 17 standardised strikes. Two architectures are trained on the same 30,000 simulated
surfaces (`python -m spxvix.surrogate.data`, then `python -m spxvix.surrogate.train`): a plain network
that outputs the whole grid, and a DeepONet with a branch for $(\theta,\xi_0)$ and a trunk for $(\tau,z)$.
""")
code(r"""
from spxvix.surrogate import grid as G
from spxvix.surrogate.nets import DeepONet, GridMLP
from spxvix.surrogate import train as T_
show(GridMLP); show(DeepONet)
""")
md(r"""
Each label comes from Monte Carlo and has a known standard error $s$. The loss is the Gaussian
log-likelihood, so a precise label counts for more than a noisy one, and unreliable labels are masked.
""")
code("show(T_.loss_fn)")

md("**Live.** Load both trained networks and score them on the 2,048 held-out surfaces.")
code(r"""
te = T_.to_t(T_.load("test"), "cpu")
nets, rows = {}, []
for kind in ("grid_mlp", "deeponet"):
    net = T_.load_model(kind); nets[kind] = net
    m_ = T_.metrics(net, te)
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(200): T_.predict_grid(net, te["theta"][:1], te["xi"][:1])
        ms = (time.perf_counter() - t0) / 200 * 1e3
    rows.append({"network": kind, "parameters": sum(p.numel() for p in net.parameters()), "RMSE": m_["rmse_volpts"],
                 "label noise": m_["label_noise_volpts"], "excess over noise": m_["excess_rmse_volpts"],
                 "within 2 s.e. (%)": m_["within_2se_pct"], "ms per surface": ms})
pd.DataFrame(rows).round(3)
""")
code(r"""
i = 7                                                   # one held-out surface: network against its Monte Carlo label
with torch.no_grad():
    pred = torch.exp(T_.predict_grid(nets["grid_mlp"], te["theta"][i:i+1], te["xi"][i:i+1]))[0].numpy()
iv, se, ok = te["iv"][i].numpy(), te["se"][i].numpy(), te["mask"][i].numpy().astype(bool)
fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
for a, j in zip(ax, (1, 3, 6)):
    a.errorbar(G.Z[ok[j]], 100 * iv[j][ok[j]], yerr=200 * se[j][ok[j]], fmt="o", ms=3, color=B, label="Monte Carlo label (2 s.e.)")
    a.plot(G.Z, 100 * pred[j], color=O, label="surrogate"); a.set_title(f"{G.TAU_DAYS[j]} days", fontsize=10); a.set_xlabel("standardised strike z")
ax[0].set_ylabel("implied volatility (%)"); ax[0].legend(frameon=False, fontsize=8);
""")

# ---------------------------------------------------------------- 3
md(r"""
## 3. Calibration: the network searches, the simulator grades

Calibrating one day means minimising

$$J(\theta)=\tfrac12\Big[\sum_i\Big(\tfrac{\sigma^{\rm SPX}_i(\theta)-\sigma^{\rm mkt}_i}{h_i}\Big)^2+\sum_j\Big(\tfrac{\sigma^{\rm VIX}_j(\theta)-\sigma^{\rm mkt}_j}{h_j}\Big)^2+\sum_m\Big(\tfrac{F_m(\theta)-F^{\rm mkt}_m}{0.05}\Big)^2\Big],$$

with $h$ half the bid–ask spread. The surrogate supplies the SPX terms and the exact integrals supply
the VIX terms. The winner is then re-priced once with the simulator, so no reported number depends on
the surrogate.
""")
code(r"""
from spxvix.surrogate.calibrate import SurrogateObjective, calibrate
show(SurrogateObjective.residuals); show(calibrate)
""")
md("**Live.** Calibrate 15 March 2023 from 16 starting points, then re-price the winner with 100,000 paths.")
code(r"""
date = "2023-03-15"
m = cm.load_market_day(CLEAN, date)
sols, obj, secs = calibrate(m, nets["grid_mlp"], n_starts=16)
best = sols[0]
t0 = time.time(); rep = cm.fit_report(best.x, m, n_paths=100_000); mc_secs = time.time() - t0
print(f"surrogate search: {secs:.1f} s for 16 starts ({len(m.spx)} SPX quotes, {len(m.vix)} VIX quotes, {len(m.vix_fut)} futures)")
print(f"Monte Carlo re-price: {mc_secs:.1f} s")
print(f"SPX error {rep['spx_rmse_volpts']:.2f} vol pts ({rep['spx_inside_bidask_pct']:.0f}% of quotes inside bid-ask);  "
      f"VIX error {rep['vix_rmse_volpts']:.2f} ({rep['vix_inside_bidask_pct']:.0f}%);  futures errors {rep['vix_future_err']}")
print(f"surrogate against simulator at the optimum: {100*np.sqrt(np.nanmean((obj.spx_iv(best.x) - rep['spx_model_iv'])[obj.in_domain]**2)):.2f} vol pts")
""")
code(r"""
spx, vix = m.spx.assign(model=rep["spx_model_iv"]), m.vix.assign(model=rep["vix_model_iv"])
s = spx[spx.expiry_key == spx.groupby("expiry_key").tau.first().sort_values().index[1]].sort_values("k")
v = vix[vix.expiry_key == m.vix_fut.expiry_key.iloc[0]].sort_values("strike")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
for a, g, x, ttl in ((ax[0], s, "k", f"SPX, {s.tau.iloc[0]*365:.0f} days"), (ax[1], v, "strike", f"VIX, {v.tau.iloc[0]*365:.0f} days")):
    a.errorbar(g[x], 100 * g.iv_mid, yerr=100 * g.half_spread, fmt="o", ms=3, color=B, label="market"); a.plot(g[x], 100 * g.model, color=O, lw=2, label="model"); a.set_title(ttl, fontsize=10)
ax[0].set_xlabel("log-strike"); ax[1].set_xlabel("VIX strike"); ax[0].set_ylabel("implied volatility (%)"); ax[0].legend(frameon=False);
""")

# ---------------------------------------------------------------- 4
md(r"""
## 4. Six years of calibrations

`scripts/calibrate_all.py` repeats Section 3 on all 381 clean dates, each from 32 independent starting
points, and re-prices every winner with Monte Carlo. It takes about 80 minutes on a laptop; here we
load its output.
""")
code(r"""
df = pd.read_csv(ROOT / "reports" / "all_dates" / "summary.csv", parse_dates=["date"])
q = lambda s: s.quantile([0.1, 0.5, 0.9]).round(2).tolist()
print(f"{len(df)} dates, {df.date.min().date()} to {df.date.max().date()}")
pd.DataFrame({"10th pct / median / 90th pct": {
    "SPX error (vol pts)": q(df.spx_rmse), "VIX error (vol pts)": q(df.vix_rmse),
    "SPX quotes inside bid-ask (%)": q(df.spx_in_ba), "VIX quotes inside bid-ask (%)": q(df.vix_in_ba),
    "VIX futures, mean error (points)": q(df.fut_mean_err), "surrogate vs simulator at optimum (vol pts)": q(df.surrogate_vs_mc)}})
""")
code(r"""
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
ax[0].semilogy(df.date, df.vix_rmse, ".", ms=3, color=O, label="VIX options"); ax[0].semilogy(df.date, df.spx_rmse, ".", ms=3, color=B, label="SPX options")
ax[0].yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30])); ax[0].yaxis.set_minor_locator(NullLocator()); ax[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
ax[0].set_ylabel("fit error (vol pts)"); ax[0].legend(frameon=False, ncol=2)
ax[1].plot(df.date, df.rho, ".", ms=3, color=B, label="rho"); ax[1].plot(df.date, df.H, ".", ms=3, color=O, label="H"); ax[1].set_ylabel("calibrated value"); ax[1].legend(frameon=False, ncol=2)
ax[2].axhline(0, color="grey", lw=0.6); ax[2].plot(df.date, df.consistency_gap, ".", ms=3, color=B, label="gap between the markets (Section 7)")
ax[2].plot(df.date, df.fut_mean_err, ".", ms=3, color=O, label="model's VIX futures error"); ax[2].set_ylim(-3.5, 1.5); ax[2].set_ylabel("vol points"); ax[2].legend(frameon=False)
wk = df.date.diff().dt.days.between(5, 9)
print("median week-to-week move:  rho", round((df.rho - df.rho.shift(1))[wk].abs().median(), 3), "  H", round((df.H - df.H.shift(1))[wk].abs().median(), 3), " (H ranges over 0.9)")
""")

# ---------------------------------------------------------------- 5
md(r"""
## 5. Uncertainty: what does one day of quotes determine?

The model does not fit inside the bid–ask, so the spread cannot be the noise. Each market $b$ gets an
unknown error scale $s_b$ with prior $\propto 1/s_b$, which integrates out:

$$p(\theta\mid\text{quotes})\ \propto\ \prod_b\Big(\sum_{i\in b}r_i(\theta)^2\Big)^{-n_b/2}\quad\text{on the calibration box.}$$

It is sampled with a gradient-free ensemble sampler. A chain is 51,200 evaluations: about two minutes
with the surrogate, about six and a half hours with the simulator.
""")
code(r"""
from spxvix.surrogate.posterior import Posterior, ensemble_sample
show(Posterior.log_prob); show(ensemble_sample)
""")
md("Chains saved by `scripts/uq_bands.py` for 15 March 2023: the posterior of three parameters, with the best fit marked.")
code(r"""
z = np.load(ROOT / "reports" / "uq" / f"chain_{date}.npz")
ch, names = z["naive"], ["rho", "H", "log eps", "log a0", "log a3", "log a5"]
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
for a, j in zip(ax, (0, 1, 2)):
    a.hist(ch[:, j], bins=50, color=B, alpha=0.8); a.axvline(z["map"][j], color=O, lw=2); a.set_xlim(cm.LOWER[j], cm.UPPER[j]); a.set_title(names[j] + "  (axis = allowed range)", fontsize=9); a.set_yticks([])
pd.DataFrame({n: np.percentile(ch[:, j], [5, 50, 95]).round(3) for j, n in enumerate(names)}, index=["5%", "median", "95%"])
""")
md(r"""
**Are the bands honest?** Each SPX maturity was held out in turn, the posterior refitted, and the
held-out quotes scored against the predictive bands. The last column is the surrogate check: the spread
of SPX quotes across posterior draws, from the surrogate and from the simulator.
""")
code(r"""
uq = json.loads((ROOT / "reports" / "uq" / "summary.json").read_text())
pd.DataFrame({d: {"held-out quotes": r["coverage"]["n_quotes"],
                  "inside 50% band (%)": round(100 * r["coverage"]["naive"]["cover_50"]),
                  "inside 90% band (%)": round(100 * r["coverage"]["naive"]["cover_90"]),
                  "inside 90% band, parameters only (%)": round(100 * r["coverage"]["naive"]["model_band_cover_90"]),
                  "posterior s.d., surrogate / simulator (vol pts)": f"{r['mc_check']['median_sd_surrogate_volpts']:.2f} / {r['mc_check']['median_sd_mc_volpts']:.2f}"}
              for d, r in uq.items()}).T
""")

# ---------------------------------------------------------------- 6
md(r"""
## 6. A network inside the model

Is the polynomial too rigid? Replace it by a function that can take any smooth shape:

$$\sigma_t=g_0(t)\,f(X_t/s),\qquad f(u)=c_0+c_1u+c_3u^3+c_5u^5+\mathcal N_\phi(u),$$

with $\mathcal N_\phi$ a small network whose output starts at zero, so before training this *is* the quintic
model. Everything is trained by back-propagating through the simulation. Three things make that possible:
$f$ is tabulated once per step and interpolated along the paths (memory); implied volatility is solved
outside the graph with one Newton step inside (exact gradients); and VIX uses Gauss–Hermite quadrature.
""")
code(r"""
from spxvix.models.neural_vol import NeuralVol, iv_layer, train
show(NeuralVol.f); show(NeuralVol.table); show(NeuralVol.interp); show(NeuralVol.simulate); show(iv_layer)
""")
md("**Live.** With the network switched off, the new pricer must reproduce the original one.")
code(r"""
theta = best.x
poly, p_ = NeuralVol(theta, use_net=False), cm.theta_to_params(theta)
row = m.vix_fut.iloc[0]; Kv = m.vix.strike.to_numpy()[m.vix.expiry_key == row.expiry_key]
ref = price_vix(p_, m.xi0, row.tau, Kv, n_grid=1201)
with torch.no_grad(): fut, pr, _ = poly.vix(m.xi0, row.tau, Kv)
print(f"VIX future: original {ref.future:.6f}, differentiable {float(fut):.6f};  largest relative price difference {np.max(np.abs(pr.numpy() - ref.price) / ref.price):.1e}")
tt, kq = m.spx.tau.to_numpy(), m.spx.k.to_numpy()
with torch.no_grad(): p_new = torch.stack([poly.spx_prices(m.xi0, tt, kq, 25_000, 10 + i) for i in range(4)]).mean(0).numpy()
iv_new = implied_vol(p_new, 1.0, np.exp(kq), tt, kq >= 0)
print(f"SPX implied vols, differentiable against original pricer (both 100k paths): RMS difference {100*np.sqrt(np.nanmean((iv_new - rep['spx_model_iv'])**2)):.2f} vol pts")
""")
md("**Live.** One gradient of the full calibration objective with respect to every parameter, through 728 time steps.")
code(r"""
net = NeuralVol(theta, use_net=True)
t0 = time.time(); r_, _ = net.residuals(m, 8192, seed=1); J = 0.5 * (r_**2).sum(); J.backward(); secs = time.time() - t0
print(f"J = {float(J):.0f};  forward + backward in {secs:.1f} s;  {sum(p.numel() for p in net.parameters())} parameters, of which {sum(p.numel() for p in net.net.parameters())} in the network")
print("all gradients finite:", all(torch.isfinite(p.grad).all().item() for p in net.parameters() if p.grad is not None))
""")
md(r"""
**Live: the network can learn when there is something to learn.** Fit one VIX expiry alone, first with
the polynomial, then with the network added (800 optimiser steps each; no simulation is needed for VIX).
""")
code(r"""
import copy, dataclasses
key = m.vix_fut.expiry_key.iloc[0]
m1 = dataclasses.replace(m, vix=m.vix[m.vix.expiry_key == key].reset_index(drop=True), vix_fut=m.vix_fut[m.vix_fut.expiry_key == key].reset_index(drop=True))
poly1 = NeuralVol(theta, use_net=False); h_poly = train(poly1, m1, steps=800, w_spx=0.0, verbose=False, log_every=200)
net1 = NeuralVol(theta, use_net=True); net1.load_state_dict(copy.deepcopy(poly1.state_dict())); h_net = train(net1, m1, steps=800, w_spx=0.0, verbose=False, log_every=200)
print("objective on one VIX expiry:  start", round(h_poly[0][1]), " polynomial", round(min(v for _, v in h_poly)), " polynomial + network", round(min(v for _, v in h_net)))
""")
md(r"""
**The experiment** (`scripts/neural_vol_experiment.py`, about 35 minutes per date): the joint objective
on four dates, re-priced with 200,000 paths. "Consistent ξ0" is the input curve rescaled to agree with
the VIX market (Section 7). The network gains at most 1.5%: the polynomial is not the constraint.
""")
code(r"""
rows = {}
for d in ("2025-06-04", "2020-03-12", "2023-03-15", "2024-08-07"):
    a = json.loads((ROOT / "reports" / "neural_vol" / f"{d}.json").read_text()); b = json.loads((ROOT / "reports" / "neural_vol" / f"{d}_xiadj.json").read_text())
    c = lambda r_, o, n: r_[o][n]["train"]["cost"]
    rows[d] = {"surrogate search": a["quintic_start"]["train"]["cost"], "polynomial": c(a, "joint", "poly"), "with network": c(a, "joint", "neural"),
               "network gain (%)": 100 * (1 - c(a, "joint", "neural") / c(a, "joint", "poly")),
               "consistent xi0, polynomial": c(b, "joint", "poly"), "consistent xi0, with network": c(b, "joint", "neural"),
               "VIX alone: market xi0": a["vix_only"]["poly"]["train"]["cost_vix"], "VIX alone: consistent xi0": b["vix_only"]["poly"]["train"]["cost_vix"]}
pd.DataFrame(rows).T.round(1)
""")

# ---------------------------------------------------------------- 7
md(r"""
## 7. The model-free gap

The model takes $\mathbb E[\mathrm{VIX}_T^2]$ as an input from SPX options, through $\xi_0$. VIX options
price the same quantity directly (Carr–Madan on the payoff $\mathrm{VIX}_T^2$):

$$\mathbb E\big[\mathrm{VIX}_T^2\big]=F_T^2+2\int_0^{F_T}P(K)\,dK+2\int_{F_T}^{\infty}C(K)\,dK .$$

`scripts/consistency_check.py` compares the two on the four nearest VIX expiries of all 381 dates, and
`scripts/gap_investigation.py` rebuilds the SPX side from raw quotes in several ways to test whether
the gap is an artefact.
""")
code(r"""
cons = pd.read_csv(ROOT / "reports" / "consistency.csv", parse_dates=["date"])
print(f"{len(cons)} date-expiry pairs: SPX side below the VIX bid on {100*cons.below_bid.mean():.0f}%, inside the VIX bid-ask on {100*(~cons.below_bid & ~cons.above_ask).mean():.0f}%")
gi = pd.read_csv(ROOT / "reports" / "gap_investigation.csv")
tab = gi.assign(**{k: gi[k] - gi.vix_mid for k in ("base", "zero_bid", "tails", "dense")}, band=gi.band_hi - gi.band_lo,
                inside=(gi.vix_mid >= gi.band_lo) & (gi.vix_mid <= gi.band_hi)).groupby("rank").agg(
    days=("days", "median"), pipeline=("base", "median"), fine_integral=("dense", "median"), flat_vol_tails=("tails", "median"),
    zero_bid_at_half_ask=("zero_bid", "median"), spx_bid_ask_band=("band", "median"), vix_inside_spx_band=("inside", "mean")).round(2)
tab
""")
code(r"""
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot(df.consistency_gap, df.fut_mean_err, ".", ms=4, color=B); ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5)
ax.set_xlabel("gap between the markets (vol pts)"); ax.set_ylabel("model's VIX futures error (points)"); ax.set_xlim(-3.5, 1); ax.set_ylim(-3.5, 1)
print("correlation across 381 dates:", round(df[["consistency_gap", "fut_mean_err"]].corr().iloc[0, 1], 2))
""")

# ---------------------------------------------------------------- 8
md(r"""
## 8. Source of the core modules

The repository has 31 automated tests (`uv run pytest`) and a README that lists the command for every
result. The full source of the modules used above follows.
""")
for mod in ("models/quintic_ou.py", "models/forward_variance.py", "models/calibrate_mc.py", "models/neural_vol.py",
            "surrogate/grid.py", "surrogate/data.py", "surrogate/nets.py", "surrogate/train.py", "surrogate/calibrate.py",
            "surrogate/posterior.py", "data/black.py", "data/forwards.py", "data/vix_replication.py", "data/clean.py"):
    md(f"### `spxvix/{mod}`")
    code(f'display(Code((ROOT / "src" / "spxvix" / "{mod}").read_text(), language="python"))')

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                 "language_info": {"name": "python"}})
out = ROOT / "notebook"
out.mkdir(exist_ok=True)
nbf.write(nb, out / "spxvix_showcase.ipynb")
print(f"wrote notebook/spxvix_showcase.ipynb ({len(cells)} cells)")
