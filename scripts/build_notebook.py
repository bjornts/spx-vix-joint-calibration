"""Build notebook/spxvix_showcase.ipynb: the project told as one readable notebook, for submission.

    uv run --with nbformat --with nbconvert --with ipykernel python scripts/build_notebook.py
    cd notebook && uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute --inplace spxvix_showcase.ipynb

The notebook follows the project's argument. Cells marked "live" run the real code in seconds; steps that
take minutes to hours load the results saved by the scripts named beside them. Plotting and table code
lives in notebook/nb_helpers.py so the cells stay short; the computations live in src/spxvix.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/bjornts/spx-vix-joint-calibration"
cells = []


def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


def src(path: str) -> str:
    return f"[`{path}`]({REPO}/blob/main/{path})"


# ------------------------------------------------------------------ title
md(rf"""
# One Model, Two Markets

**Can one volatility model price both S&P 500 options and VIX options? A study with a neural surrogate,
a Bayesian posterior and a differentiable simulator.**

**Sondre Rogde and Björn Thor Stefánsson** · CEE 292 Scientific Machine Learning, final project

Code and full results: **[{REPO.removeprefix("https://")}]({REPO})**

---

### The project in five sentences

1. We test a published model built to fit both markets, the *quintic Ornstein–Uhlenbeck* model, on 381 days of real quotes from 2019 to 2025.
2. Its SPX prices must be simulated, which makes fitting slow, so we train a **neural surrogate** (operator learning) that stands in for the simulator and makes a calibration about 70 times faster. Every reported number is still re-checked by the simulator.
3. The model fits SPX options to a median 1.2 volatility points but VIX options only to 9.4, and a **Bayesian posterior** shows that a day of quotes pins down only two of its six parameters.
4. To ask whether the model's fixed polynomial is to blame, we put a **neural network inside the model** and train it through a differentiable simulator: it fits the quotes it is trained on up to 30% better, but its predictions for maturities it never saw are better on some dates and worse on others.
5. Part of the VIX error is not the model's at all: priced from SPX options, the quantity the model takes as an input sits below the same quantity priced from VIX options on 94% of the cases we checked.

### How to read this notebook

Cells marked **live** run the real code and take seconds. Steps that take minutes to hours (generating
training data, calibrating 381 dates, MCMC, training through the simulator) load results saved by the
script named in the text; every one is a single command in the repository's README. The option data are
licensed (OptionMetrics via WRDS) and not included in the repository, so the outputs stored in this
notebook are the record; the code runs anywhere the data are available.
""")

code(r"""
import time, warnings
import numpy as np, pandas as pd, torch
from IPython.display import display

from spxvix.data.config import CLEAN
from spxvix.models import calibrate_mc as cm
from spxvix.models.forward_variance import ForwardVariance
from spxvix.models.quintic_ou import QuinticParams, price_spx, price_vix
import nb_helpers as nb

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
nb.style()
""")

# ------------------------------------------------------------------ 1. problem
md(r"""
## 1. The problem

**Two markets, one quantity.** An SPX option is a bet on where the S&P 500 will be at some date; its price
reveals how volatile the market expects the index to be. The VIX is computed from a strip of SPX options:
it is the market's expected variance of the index over the next 30 days. With $dS_t/S_t=\sigma_t\,dW_t$
and $\Delta = 30$ days,

$$\mathrm{VIX}_T^2=\mathbb E_T\Big[\frac1\Delta\int_T^{T+\Delta}\sigma_t^2\,dt\Big]
\quad\Longrightarrow\quad
\mathbb E\big[\mathrm{VIX}_T^2\big]=\frac1\Delta\int_T^{T+\Delta}\xi_0(t)\,dt,$$

where $\xi_0(t)=\mathbb E[\sigma_t^2]$ is the *forward variance curve*, read off today's SPX options without
any model. VIX futures and VIX options are bets on $\mathrm{VIX}_T$. So any model of the index also prices
VIX derivatives, and that is where models fail: SPX options demand volatility that moves a lot when the
index falls, while VIX options say future volatility is uncertain, but not *that* uncertain. Fitting both
at once is the **joint SPX/VIX calibration puzzle**.

**The model we test** (Abi Jaber, Illand & Li, 2022) turns a hidden "stress" factor $X_t$, an
Ornstein–Uhlenbeck process, into volatility through a polynomial:

$$\frac{dS_t}{S_t}=\sigma_t\big(\rho\,dW_t+\sqrt{1-\rho^2}\,dW_t^\perp\big),\qquad
\sigma_t=g_0(t)\,p(X_t),\qquad p(x)=\alpha_0+x+\alpha_3x^3+\alpha_5x^5 .$$

$g_0$ rescales so that $\mathbb E[\sigma_t^2]=\xi_0(t)$: the volatility *level* is an input from SPX options,
not a parameter. Six parameters remain, $\theta=(\rho,H,\varepsilon,\alpha_0,\alpha_3,\alpha_5)$.

**Calibration is an inverse problem.** For one day of quotes we look for the $\theta$ that minimises

$$J(\theta)=\tfrac12\Big[\sum_i\Big(\tfrac{\sigma^{\rm SPX}_i(\theta)-\sigma^{\rm mkt}_i}{h_i}\Big)^2
+\sum_j\Big(\tfrac{\sigma^{\rm VIX}_j(\theta)-\sigma^{\rm mkt}_j}{h_j}\Big)^2
+\sum_m\Big(\tfrac{F_m(\theta)-F^{\rm mkt}_m}{0.05}\Big)^2\Big],$$

with $\sigma$ implied volatilities, $h$ half the bid–ask spread (so a term below one means "inside the
market") and $F$ the VIX futures. A day has about 125 SPX quotes at five maturities (two weeks to six
months), about 100 VIX quotes at three expiries, and three futures.
""")

# ------------------------------------------------------------------ 2. simulator
md(rf"""
## 2. The simulator, and why it is slow

VIX prices have exact formulas in this model: $\mathrm{{VIX}}_T^2$ is a polynomial in $X_T$, so futures
and options are one-dimensional integrals. SPX prices do not. Given the path of $W$ the index is
log-normal, so an option price is an average of Black–Scholes prices over simulated paths. The delicate
part is the time stepping, because $\sigma$ is a fifth power of a fast process. Code: {src("src/spxvix/models/quintic_ou.py")}.

**Live.** SPX smiles at three maturities from 100,000 simulated paths.
""")
code(r"""
params = QuinticParams(rho=-0.7, H=-0.1, eps=1/52, alpha=(0.01, 1.0, 0.214, 0.227))   # the published parameters
xi0 = ForwardVariance.flat(0.04)                                                       # 20% volatility at every horizon
ks = np.linspace(-0.25, 0.08, 23)
t0 = time.time(); res = price_spx(params, xi0, np.array([14, 30, 91]) / 365, ks, n_paths=100_000); secs = time.time() - t0
nb.plot_spx_smiles(ks, res)
print(f"{secs:.1f} s for one surface; Monte Carlo error at most {100 * np.nanmax(res.iv_stderr):.2f} vol points")
""")
md(r"""
**Live: the time-stepping scheme.** The standard Euler scheme freezes $\sigma$ over each step. Ours uses a
trapezoid rule with an Itô correction at the same cost. Error against a fine reference (32 steps per day)
on a 30-day smile:
""")
code(r"""
table, noise = nb.scheme_comparison(params, xi0, price_spx)
print(f"Monte Carlo noise in this comparison: about {noise:.2f} vol points")
table
""")
md(r"""
At four steps per day one evaluation of $J$ costs about half a second. A calibration needs thousands of
evaluations, from many starting points, so a thorough fit of one day takes the better part of an hour,
and a study of hundreds of days is out of reach. That is the job for the network.

**Live.** A VIX smile needs no simulation at all.
""")
code(r"""
K = np.linspace(14, 45, 32)
v = price_vix(params, xi0, 30 / 365, K)
nb.plot_vix_smile(K, v)
""")

# ------------------------------------------------------------------ 3. surrogate
md(rf"""
## 3. SciML tool 1: a neural surrogate for the simulator (operator learning)

The simulator is a map from settings to a surface of implied volatilities. A network can learn that map
once and then answer instantly:

$$\mathcal G:\ (\theta,\ \xi_0)\ \longmapsto\ \sigma_{{BS}}(\tau,z),\qquad z=k\Big/\sqrt{{\textstyle\int_0^\tau\xi_0}}.$$

Two choices make it work. The curve $\xi_0$ (on ten knots) is an *input*, so one network serves every date.
And dividing the log-strike $k$ by the market's own volatility level puts every surface on the same range
of $z$, so the network spends its capacity on the *shape* of the smile, not its level.

The training set is 30,000 surfaces from the simulator, with $\theta$ uniform on the box the calibration
searches and $\xi_0$ drawn from real market curves with random perturbations. Each label comes from
Monte Carlo with a known standard error $s_n$, so the loss is a Gaussian likelihood that trusts precise
labels more:

$$\mathcal L(\phi)=\frac{{1}}{{\sum_n m_n}}\sum_n m_n\,\frac{{(\hat\sigma_n-\sigma_n)^2}}{{s_n^2+s_0^2}},$$

with $m_n$ a mask for unreliable labels. We compare a plain network that outputs the whole
10-maturity × 17-strike grid with a **DeepONet** whose trunk takes the query point $(\tau,z)$.
Code: {src("src/spxvix/surrogate/nets.py")}, {src("src/spxvix/surrogate/train.py")}.

**Live.** Both trained networks, scored on 2,048 surfaces they never saw.
""")
code(r"""
from spxvix.surrogate import grid as G, train as T_
te = T_.to_t(T_.load("test"), "cpu")
nets = {kind: T_.load_model(kind) for kind in ("grid_mlp", "deeponet")}
nb.surrogate_scores(T_, nets, te)
""")
md(r"""
The labels themselves carry about 0.3 points of Monte Carlo noise, so the grid network's own error is
about 0.7 points. It beats the DeepONet: the DeepONet's ability to answer at any $(\tau,z)$ earns nothing
on a fixed grid. One held-out surface:
""")
code(r"""
nb.plot_surrogate_example(T_, G, nets["grid_mlp"], te)
""")

# ------------------------------------------------------------------ 4. calibration
md(rf"""
## 4. Calibration: the network searches, the simulator grades

With the surrogate supplying the SPX terms and the exact integrals the VIX terms, one evaluation of $J$
takes about 3 milliseconds instead of 460. A search from many starting points takes seconds. The winner is
then **re-priced once with the simulator**, so no number we report depends on the surrogate: searching
is expensive and checking is cheap, and the network is used only for searching.
Code: {src("src/spxvix/surrogate/calibrate.py")}.

**Live.** Calibrate 15 March 2023 (a week into the US regional bank crisis) from 16 starting points,
then re-price the winner with 100,000 simulated paths.
""")
code(r"""
from spxvix.surrogate.calibrate import calibrate
m = cm.load_market_day(CLEAN, "2023-03-15")
sols, obj, secs = calibrate(m, nets["grid_mlp"], n_starts=16)
best = sols[0]
t0 = time.time(); rep = cm.fit_report(best.x, m, n_paths=100_000); mc_secs = time.time() - t0
sur_vs_mc = 100 * np.sqrt(np.nanmean((obj.spx_iv(best.x) - rep["spx_model_iv"])[obj.in_domain] ** 2))
print(f"surrogate search: {secs:.0f} s for 16 starts;  simulator re-price: {mc_secs:.0f} s")
print(f"SPX error {rep['spx_rmse_volpts']:.2f} vol pts ({rep['spx_inside_bidask_pct']:.0f}% of quotes inside the bid–ask)")
print(f"VIX error {rep['vix_rmse_volpts']:.2f} vol pts ({rep['vix_inside_bidask_pct']:.0f}% inside);  futures errors {rep['vix_future_err']}")
print(f"surrogate against simulator at the fitted point: {sur_vs_mc:.2f} vol pts")
nb.plot_fit(m, rep)
""")
md(r"""
This is one of the better days, and it shows the pattern of all of them. The model reproduces every
qualitative feature: the downward-sloping SPX smiles, the upward-sloping VIX smiles, the level of the VIX
futures. The SPX fit is close. **The VIX fit has the right shape and the wrong level.**
""")

# ------------------------------------------------------------------ 5. six years
md(rf"""
## 5. Six years of calibrations

The speed-up is what turns one example into evidence. {src("scripts/calibrate_all.py")} repeats Section 4
on all 381 clean dates from January 2019 to August 2025 (weekly, plus every day of the 2020 crash), each
from 32 independent starting points and each re-priced by the simulator. It takes under two hours on a
laptop.
""")
code(r"""
df = nb.load_all_dates()
nb.all_dates_table(df)
""")
code(r"""
nb.plot_six_years(df)
print(nb.weekly_moves(df))
""")
md(r"""
* **SPX fits moderately well**: a median 1.2 volatility points.
* **VIX options do not fit**: a median 9.4 points, and on no date are a majority of VIX quotes inside the bid–ask.
* **VIX futures come out low**, mostly by a fraction of a point (bottom panel, orange).
* **The surrogate is trustworthy where it matters**: at the fitted point it agrees with the simulator to a median 0.3 points.
* **One parameter will not sit still.** The correlation $\rho$ is stable, but the roughness $H$ jumps between the two ends of its range from week to week (middle panel).

Two questions follow. If $H$ can jump across its range without the fit getting worse, how much do the quotes
tell us about it? And why does VIX not fit?
""")

# ------------------------------------------------------------------ 6. posterior
md(rf"""
## 6. SciML tool 2: a Bayesian posterior (what does one day of quotes determine?)

A best fit is a single point; the useful object is the set of all parameter values that fit about as well.
To write a likelihood we cannot use the bid–ask spread as the noise, because the model does not fit inside
it. Instead each market $b\in\{{\text{{SPX}},\text{{VIX}},\text{{futures}}\}}$ gets an unknown error scale $s_b$
with the uninformative prior $p(s_b)\propto 1/s_b$, which integrates out exactly:

$$p(\theta\mid\text{{quotes}})\ \propto\ \prod_b\Big(\sum_{{i\in b}}r_i(\theta)^2\Big)^{{-n_b/2}}\quad\text{{on the calibration box.}}$$

We sample it with an affine-invariant ensemble sampler (no gradients needed). A chain is 51,200
evaluations of the model: **two minutes with the surrogate, about six and a half hours with the simulator.**
Code: {src("src/spxvix/surrogate/posterior.py")}, {src("scripts/uq_bands.py")}.
""")
code(r"""
nb.plot_posterior("2023-03-15")
""")
code(r"""
nb.posterior_table()
""")
md(r"""
* **The quotes pin down two parameters**: the correlation $\rho$ (to about ±0.02 on calm days) and the time scale $\varepsilon$ (to within a factor of two to four).
* **They barely constrain $H$**, and the shape parameters $\alpha_3,\alpha_5$ not at all. The week-to-week jumps of $H$ in Section 5 are the optimiser choosing arbitrarily along a ridge of equally good fits, not the market changing its mind.
* **The posterior can be trusted.** Re-pricing posterior draws with the simulator gives nearly the same spread as the surrogate (last column). And when each SPX maturity is held out in turn, refitted without it, and predicted, the held-out quotes land in the 50% and 90% bands 45% and 83% of the time (500 quotes pooled): slightly overconfident, because neighbouring strikes have correlated errors.
* **The model, not the parameters, is the problem.** The band from parameter uncertainty alone contains only 29% of held-out quotes at the 90% level. Most of what the model gets wrong out of sample is the model being wrong.
""")

# ------------------------------------------------------------------ 7. network inside the model
md(rf"""
## 7. SciML tool 3: a network inside the model, trained through the simulator

Why does VIX not fit? The first suspect is the polynomial: perhaps it is too rigid a rule for turning
stress into volatility. The surrogate cannot answer that, because it only knows the quintic. So we go back
to the simulator, make it **differentiable**, and replace the polynomial by a function that can take any
smooth shape:

$$\sigma_t=g_0(t)\,f(X_t/s),\qquad f(u)=c_0+c_1u+c_3u^3+c_5u^5+\mathcal N_\phi(u),$$

where $s$ is the long-run standard deviation of $X$ and $\mathcal N_\phi$ is a small network (two hidden
layers of 32) whose output starts at zero. Before training this *is* the quintic model, so any improvement
can only come from the added freedom. We train $\rho$, $H$, $\varepsilon$, the coefficients and the network
together, on the same objective $J$, by back-propagating through 728 simulation steps.
Code: {src("src/spxvix/models/neural_vol.py")}.

Three obstacles had to be removed: storing a network evaluation for every path at every step would exhaust
memory, so $f$ (a function of one number) is tabulated once per training step and interpolated along the
paths; implied volatility has no formula, so it is solved outside the graph with one Newton step inside,
which gives exact values *and* exact gradients; and $\mathrm{{VIX}}_T^2$ is no longer a polynomial, so its
inner average uses Gauss–Hermite quadrature.

**Live.** With the network switched off, the differentiable pricer must reproduce the original one.
""")
code(r"""
from spxvix.data.black import implied_vol
from spxvix.models.neural_vol import NeuralVol
theta = best.x
poly, p_ = NeuralVol(theta, use_net=False), cm.theta_to_params(theta)
row = m.vix_fut.iloc[0]; Kv = m.vix.strike.to_numpy()[m.vix.expiry_key == row.expiry_key]
ref = price_vix(p_, m.xi0, row.tau, Kv, n_grid=1201)
with torch.no_grad(): fut, pr, _ = poly.vix(m.xi0, row.tau, Kv)
print(f"VIX: largest relative price difference {np.max(np.abs(pr.numpy() - ref.price) / ref.price):.1e}")
tt, kq = m.spx.tau.to_numpy(), m.spx.k.to_numpy()
with torch.no_grad(): p_new = torch.stack([poly.spx_prices(m.xi0, tt, kq, 25_000, 10 + i) for i in range(4)]).mean(0).numpy()
iv_new = implied_vol(p_new, 1.0, np.exp(kq), tt, kq >= 0)
print(f"SPX: RMS difference {100*np.sqrt(np.nanmean((iv_new - rep['spx_model_iv'])**2)):.2f} vol pts (both 100k paths, so this is Monte Carlo noise)")
""")
md("**Live.** One gradient of the full objective with respect to every parameter, through the whole simulation.")
code(r"""
net = NeuralVol(theta, use_net=True)
t0 = time.time(); r_, _ = net.residuals(m, 8192, seed=1); J = 0.5 * (r_**2).sum(); J.backward(); secs = time.time() - t0
print(f"J = {float(J):.0f};  forward and backward pass in {secs:.1f} s;  {sum(p.numel() for p in net.net.parameters())} network weights")
print("all gradients finite:", all(torch.isfinite(p.grad).all().item() for p in net.parameters() if p.grad is not None))
""")
md(rf"""
### 7.1 Can the network learn anything the quintic cannot?

Before trusting a "no", we check the network can say "yes". The cleanest test is one VIX smile on its
own: VIX prices are exact quadrature, so the objective and its gradients have no Monte Carlo noise, and
the quintic can be fitted by a deterministic 32-start search, so "best quintic" really means best. The
input $\xi_0$ is corrected to agree with the VIX market (Section 8) so that only the *shape* of the smile
is at stake. Then we add the network to the best quintic and train. Script: {src("scripts/single_smile.py")}.
""")
code(r"""
nb.single_smile_table()
""")
code(r"""
nb.plot_single_smile("2025-06-04")
""")
md(r"""
On three of the four dates the best quintic already fits the nearest VIX smile inside the bid–ask, so
there is nothing to learn. On 4 June 2025 it cannot: the 14-day smile climbs almost linearly from 61% to
210% implied volatility, and no quintic follows it. **The network can**: it bends the volatility function
and cuts the misfit by more than 90%.

Two lessons about training came with this. At the step sizes we first used, the first updates threw the
quintic out of its basin and the fit settled *worse* than where it started, so the "best" checkpoint was
always the starting point and the network appeared to have nothing to add. With small steps for the
quintic's parameters (10⁻³) and larger ones for the network (10⁻²) it works, but still not from every
random initialisation of the network, so we train from several and report how many succeed.

### 7.2 The joint fit, both markets at once

With the training fixed, we repeat the original experiment ({src("scripts/neural_vol_experiment.py")}):
the joint objective on four dates, starting from the polished quintic, re-priced with 200,000 paths. The
"held out" columns score SPX maturities and a VIX expiry that were never in the objective.
"First attempt" is the change our original training produced.
""")
code(r"""
nb.joint_table()
""")
md(r"""
Trained properly, the network **does** lower the joint objective, by up to 30%, so the polynomial is not
entirely innocent. But on maturities it never saw the result is mixed, from 41% better to 30% worse: the
extra flexibility buys a closer fit to the quotes it is shown, and only sometimes a better model of the
market. And even its best joint fit leaves VIX options 5 to 15 volatility points off. The main obstacle
lies elsewhere.

A by-product: used only to polish the quintic's own parameters, the simulator's gradients improve on the
surrogate search on every date (compare the first two columns). **The surrogate finds the right region;
the simulator's gradients find its bottom.**
""")

# ------------------------------------------------------------------ 8. gap
md(rf"""
## 8. A floor no model can cross: the two markets disagree about the input

Fit VIX alone, dropping SPX, and the model's VIX futures *still* come out too low. No volatility function
can repair that, because the input $\xi_0$ fixes $\mathbb E[\mathrm{{VIX}}_T^2]$ whatever the dynamics, and the
future $\mathbb E[\mathrm{{VIX}}_T]$ must sit below the root of that second moment by an amount the VIX smile
dictates. If the second moment handed to the model is too small, it cannot place both the future and the
smile.

Whether it is too small can be checked **without any model**, because VIX options price the same second
moment directly:

$$\underbrace{{\frac1\Delta\int_T^{{T+\Delta}}\xi_0(t)\,dt}}_{{\text{{from SPX options: the model's input}}}}
\ \overset{{?}}{{=}}\
\underbrace{{F_T^2+2\int_0^{{F_T}}P(K)\,dK+2\int_{{F_T}}^\infty C(K)\,dK}}_{{\text{{from VIX futures and options}}}}$$

Script: {src("scripts/consistency_check.py")}, on the four nearest VIX expiries of all 381 dates.
""")
code(r"""
print(nb.gap_summary())
nb.plot_gap_vs_futures(df)
""")
md(rf"""
The SPX figure sits below the VIX figure on almost every date, and the model's VIX futures error follows
this gap closely across dates. The low futures of Section 5 are not a failure to find the right
parameters: **the model inherits them from its input.** Rescaling $\xi_0$ so that the two sides agree
lets the model fit VIX alone on three of the four test dates (the fourth is the 14-day smile of Section 7.1),
and improves the joint fit on two (the "consistent ξ0" columns of the table in 7.2), but still does not
fit both markets together.

**Is the gap real, or our own data work?** {src("scripts/gap_investigation.py")} rebuilds the SPX side from
raw quotes in several ways (median gap to the VIX mid, in volatility points, by VIX expiry):
""")
code(r"""
nb.gap_table()
""")
md(r"""
* Replacing Cboe's discrete sum over strikes by a fine integral, or extrapolating beyond the last quoted strike, changes almost nothing.
* The one choice that matters is the SPX options with no bid, which Cboe's rule (and ours) drops. Valuing them at half their ask nearly closes the one-month gap. That adjustment is uncorrelated with the gap across dates and raises its overall size, so it reads as tick-size noise, but it is as large as the gap at one month.
* The SPX figure is a difference of two option strips, so it has a wide bid–ask band of its own, and the VIX figure lies inside that band in half to three quarters of cases, always near its top.

So the precise statement is: **a one-sided bias, mostly within the SPX bid–ask, not an arbitrage.** Its
cause is open; two candidates lie outside our data (exchange settlement prices for VIX futures, and the
opening auction VIX derivatives settle to).
""")

# ------------------------------------------------------------------ 9. conclusions
md(r"""
## 9. What we learned

**About the methods.** A surrogate trained once on simulator output replaced the simulator inside a
calibration and made it about 70 times faster, while staying within a third of a volatility point of the
simulator where it mattered. That speed turned a four-date demonstration into a six-year study and made a
Bayesian posterior a two-minute computation instead of an overnight one. A differentiable version of the
same simulator let us put a network inside the model, and its gradients improved on the surrogate's fits.
Throughout, the traditional method, Monte Carlo, was the judge.

**About the model.** The quintic OU model reproduces the *shapes* of both markets and the *levels* of only
one. A day's quotes determine two of its six parameters. Its polynomial is part of the story but not the
main one: a learned function fits the training quotes better, but predicts unseen maturities only sometimes better.
Part of its VIX error is not the model's at all, but comes from an input on which the two markets, as
quoted, are biased against each other. What remains is the puzzle in a clean form: a tension between the
two markets that a volatility depending on a single factor does not resolve. Models reported to fit both
markets let volatility depend on the index path as well, which the differentiable simulator could test next.

**Limits.** We fit two weeks to six months with one parameter set, a wider range than the model's authors
use, so ours may be a harder test. Training a network through a noisy simulator proved sensitive to step
sizes and initialisation; our joint-fit runs are 400 + 800 optimiser steps on four dates. The gap between
the markets is measured, not explained.

### Where everything lives

| | |
|---|---|
| Repository | [github.com/bjornts/spx-vix-joint-calibration](https://github.com/bjornts/spx-vix-joint-calibration) |
| Every command, in order | [`README.md`](https://github.com/bjornts/spx-vix-joint-calibration/blob/main/README.md) |
| Model and simulator | [`src/spxvix/models/`](https://github.com/bjornts/spx-vix-joint-calibration/tree/main/src/spxvix/models) |
| Surrogate, calibration, posterior | [`src/spxvix/surrogate/`](https://github.com/bjornts/spx-vix-joint-calibration/tree/main/src/spxvix/surrogate) |
| Data pipeline | [`src/spxvix/data/`](https://github.com/bjornts/spx-vix-joint-calibration/tree/main/src/spxvix/data) |
| Experiments | [`scripts/`](https://github.com/bjornts/spx-vix-joint-calibration/tree/main/scripts) |
| Tests (31) | [`tests/`](https://github.com/bjornts/spx-vix-joint-calibration/tree/main/tests) |
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                 "language_info": {"name": "python"}})
out = ROOT / "notebook"
out.mkdir(exist_ok=True)
nbf.write(nb, out / "spxvix_showcase.ipynb")
print(f"wrote notebook/spxvix_showcase.ipynb ({len(cells)} cells)")
