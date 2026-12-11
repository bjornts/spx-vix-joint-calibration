# Joint SPX/VIX calibration of the quintic OU volatility model

Course project for CEE 292 (Scientific Machine Learning), Stanford, Fall 2026.

**The question.** Can one stochastic volatility model price S&P 500 (SPX) options and VIX
options at the same time? We take a published model, the quintic Ornstein–Uhlenbeck model
of Abi Jaber, Illand and Li (2022), and calibrate it jointly to both markets on every week
from January 2019 to August 2025 (381 dates).

**What we built.**
- A data pipeline that turns raw OptionMetrics quotes into calibration-ready implied-vol
  surfaces, with forwards from put–call parity and a VIX rebuilt to within 0.12 vol points
  of the official close.
- A Monte Carlo pricer for the model, validated against closed-form limits.
- A neural surrogate (a grid MLP and a DeepONet) that maps model parameters and the
  forward variance curve to the SPX smile in 0.05 ms, about 70× faster per calibration.
  The network searches; every answer is re-priced by the simulator.
- A Bayesian posterior over the parameters, sampled by MCMC on the surrogate in 2 minutes
  instead of about 6.5 hours.
- A differentiable simulator with a neural network inside the volatility function,
  trained by back-propagating through the Monte Carlo pricer.

**What we found.**
- SPX fits well: median error 1.16 vol points over 381 dates. VIX does not: median 9.4,
  and no date has most VIX quotes inside the bid–ask.
- A neural volatility function fits the training quotes up to 29% better, but predicts
  unseen maturities better on some dates and worse on others, and VIX still misses. The
  network has the capacity: on the one VIX smile no quintic can follow (4 June 2025, 14 days)
  it cuts the error from 17.7 to 4.5 vol points. The polynomial is a small part of the problem.
- Before any model is involved, the two markets disagree: the VIX² implied by SPX options
  at mid sits below the VIX bid on 94% of 1,524 expiries, and this gap tracks the model's VIX
  futures error (correlation 0.91). Remove the gap and VIX fits on its own on three of four
  test dates. We ruled out the obvious data artefacts; the cause is still open.

**Where to look.**
- `paper/paper.pdf`: the 8-page write-up.
- `slides/showcase.pdf`: three slides (problem, method, results).
- `notebook/spxvix_showcase.ipynb`: the project as one executed notebook. Its outputs can be
  read without the data.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/spxvix/data/` | WRDS download, cleaning, forwards, QA |
| `src/spxvix/models/` | Quintic OU pricer, forward variance curve, Monte Carlo calibration, neural volatility model |
| `src/spxvix/surrogate/` | Training data, networks, surrogate calibration, posterior |
| `scripts/` | One script per experiment; each writes to `reports/` |
| `reports/` | Saved results: per-date calibrations, posterior chains, consistency tables, figures |
| `tests/` | Tests for the numerical core, pipeline, surrogate, posterior and neural model |
| `paper/`, `slides/`, `notebook/` | Write-up, showcase slides, notebook |

## Data

The option data is licensed from OptionMetrics through WRDS and is not in this repository.
With a WRDS account, the commands below download and rebuild it (about 7.4M SPX and 404k
VIX quotes). Everything in `reports/` was computed from it and can be read without it.

Project members can download a prepared copy from the private repository
`bjornts/spx-vix-data` instead:

```bash
gh release download data-v1 -R bjornts/spx-vix-data
tar -xf spxvix-data.tar && rm spxvix-data.tar
```

### Setup (once)

```bash
uv sync
uv run python -W ignore -c "import wrds; db = wrds.Connection(); db.create_pgpass_file(); db.close()"
```

The second command asks for your WRDS username and password (and a Duo push), then
saves them to `~/.pgpass`, so later runs need no login.

### Download, clean, test

```bash
uv run spxvix-pull                       # weekly 2019-01-01 -> latest, plus daily Feb-Apr 2020
uv run spxvix-pull --freq daily --start 2022-01-01 --end 2022-03-31   # any extra range
uv run spxvix-clean                      # rebuild clean data + QA report from everything pulled
uv run pytest                            # numerical-core and end-to-end tests
```

Pulls are incremental: raw files are per underlying per year, and re-runs fetch only
dates not yet on disk.

### Outputs (`data/`, git-ignored)

| File | Contents |
| --- | --- |
| `clean/spx_surface.parquet`, `clean/vix_surface.parquet` | One row per OTM quote: tau, strike, k = ln(K/F), bid/mid/ask, F, DF, bid/mid/ask IV, delta, vega, `arb_flag` |
| `clean/spx_forwards.parquet`, `clean/vix_forwards.parquet` | One row per (date, expiry): F, DF, method, parity no-arbitrage band |
| `clean/vix_futures_implied.parquet` | VIX futures term structure implied by VIX option parity |
| `clean/index_closes.parquet` | SPX and VIX closes |
| `qa/report.md`, `qa/report.json`, `qa/vix_replication.csv` | Data-quality report |

### What the cleaning does, and why

1. **Maturity clock.** OptionMetrics quotes are 16:00 ET closes. AM-settled options
   (SPX monthlies, VIX) settle at the next open, about 09:30 ET, so tau loses 6.5 hours.
   PM-settled options (SPXW) settle at 16:00. Pre-2015 Saturday expiry dates are mapped to
   Friday's open. Time is ACT/365.
2. **Forwards and discount factors from put–call parity**, never the vendor's:
   - Expiries of 60 days or more use the *box* regression C − P = DF·(F − K) across near-ATM
     strikes, so DF is the rate the options themselves imply.
   - Shorter expiries take DF from the zero curve and F as the median over the strikes nearest
     the money.
   - Each slice also gets a no-arbitrage band for F from bid/ask. An empty band flags
     inconsistent quotes.
3. **VIX options** are priced off the same-expiry VIX *future*, which is recovered the
   same way. This is the correct underlying, not spot VIX.
4. **Filters.** Every raw row gets exactly one reason code, the first rule it fails:
   `duplicate, no_bid, crossed_locked, too_short (<5d), too_long, no_forward, itm,
   wide_spread ((ask−bid)/mid > 1), iv_fail, deep_otm (|delta| < 0.5%)`. Only OTM options
   are kept (puts K < F, calls K ≥ F).
5. **Implied vols** are recomputed from bid, mid and ask with a bracketed Black-76 solver.
   The bid–ask spread in vol is the natural calibration weight.
6. **Static arbitrage** that is tradable on bid/ask (vertical spreads, butterflies) is
   *flagged* (`arb_flag`), not dropped. Whether to drop it is a modelling decision.

### QA checks (`data/qa/report.md`)

- **Row accounting:** raw rows → reason codes → clean rows.
- **Forwards:** method mix, parity-band pass rate and width, box rate minus zero-curve rate.
- **Vendor cross-checks:** our IV against OptionMetrics `impl_volatility`, and our F against
  OptionMetrics `fwdprd`.
- **End-to-end:** the VIX rebuilt with the Cboe formula from our cleaned SPX strip, compared
  with the official VIX close. If forwards, DFs or maturities are wrong, this check fails.
- **ATM calendar arbitrage:** total variance decreasing in maturity beyond the bid–ask.

Configuration (thresholds, clock, date windows) lives in `src/spxvix/data/config.py`.

### What the data taught us

Sample: four calm days in June 2025 and 9–13 March 2020.

1. **Never use the index close as spot.** OptionMetrics quotes and the 16:00 close are
   not always simultaneous. On 13 Mar 2020 the spot implied by option prices was
   139 bp below the close, because the market rallied into the final minutes.
   `clean/date_flags.parquet` marks dates where the gap exceeds 50 bp. Calibrate to
   `F` from parity, which is consistent with the quotes by construction.
2. **Calendar time misprices variance across weekends and holidays.** Rebuilding the VIX
   with Mon/Wed/Thu daily expiries, interpolated in calendar time across Good Friday,
   missed the 12 Mar 2020 VIX by 3 vol points. Cboe's expiry set (Friday or
   holiday-Thursday PM, plus AM monthlies) cuts the error to 0.9. For the short end of
   the SPX skew, consider business-day time or an explicit weekend variance factor.
3. **Vendor forwards drift in stress.** Our parity forwards match OptionMetrics' to
   within ±5 bp in 2025, but sit 10–150 bp lower in March 2020, growing with maturity.
   Projected dividends and funding didn't follow the market. Parity is the truth for
   pricing these quotes.
4. **VIX weeklies (VIXW) are thin.** Their parity bands are about 2.5–3 vol points in a
   crisis, against about 0.2 for monthlies. Weight VIX quotes by `iv_spread`, or use the
   monthlies (`root == "VIX"`) only. Vendor VIX IVs differ from ours by about 9 vol points
   under 14 days, because OptionMetrics estimates the short-dated futures price
   differently. Ours come from parity.
5. **Sanity of the implied VIX futures curve:**
   - 12 Mar 2020: spot 75.5, front month 58.7, about 28 at seven months (backwardation).
   - 4 Jun 2025: spot 17.6, then 19.1 rising to about 21.7 (contango).

### Full-sample QA (389 dates, Jan 2019 – Aug 2025)

**Data volume.** 7.39M raw SPX rows clean to 2.87M OTM quotes; 404k raw VIX rows clean
to 148k. Every row carries a reason code.

**Checks:**
- VIX rebuilt from our SPX surface vs the official close: median error **0.12** vol
  points, 95th percentile 0.75, mean bias +0.005.
- SPX parity forwards are consistent on 100% of 17,134 expiries. Median no-arbitrage band
  width is 4 bp.
- Our SPX IVs vs OptionMetrics': median difference 0.14 vol points, 95th percentile 0.87.
- No tradable arbitrage in the SPX quotes. No ATM calendar violations in SPX. Calendar
  arbitrage is not checked for VIX, because each VIX expiry has its own underlying.
- The box rate implied by SPX options sits a median 17 bp above the OptionMetrics zero
  curve (95th percentile 85 bp). That is the real funding spread embedded in SPX boxes,
  and it's why we use the box rate for maturities of 60 days or more.

**Flagged dates.** 8 of 389 dates are flagged in `clean/date_flags.parquet` (`any_flag`).
On these the quotes and the closes are not simultaneous: either the spot gap exceeds
50 bp, or the rebuilt VIX misses the close by more than 1.5 points. They are:
- 27–28 Feb, 2 Mar, 13/17/18 Mar 2020 (COVID crash);
- 27 Jan 2021 (GameStop squeeze);
- 18 Dec 2024 (hawkish Fed day: VIX 16 → 27.6 into the close).

Down-weight or exclude these when you calibrate.

Not available on this WRDS subscription: the OptionMetrics futures tables (VIX futures
settlements). If needed, the Cboe Futures Exchange publishes them.

## Quintic OU model (`spxvix.models`)

```bash
uv run pytest tests/test_quintic.py                      # 12 validation tests, ~80 s
uv run python scripts/calibrate_day.py 2025-06-04        # multi-start joint calibration + plot (~5 min)
```

**Files:**
- `models/quintic_ou.py`: parameters, SPX Monte Carlo pricer (`price_spx`), VIX futures
  and options (`price_vix`).
- `models/forward_variance.py`: the forward variance curve ξ₀(t), bootstrapped from
  the day's model-free variance strip.
- `models/calibrate_mc.py`: market-day loader, residuals in units of bid–ask, solver,
  out-of-sample fit report.

### Numerical design

- **Exact simulation of X.** X is stepped exactly, with its Brownian increment drawn
  exactly correlated.
- **Conditional Monte Carlo for SPX.** Given the volatility path, log S_T is Gaussian,
  so the orthogonal Brownian motion is integrated in closed form. Prices come out smooth
  in strike and in the parameters, and Monte Carlo error is below 0.3 vol points at 50k
  paths.
- **Trapezoid time stepping.** The variance integral uses the trapezoid rule; the
  σ dW integral uses a Stratonovich midpoint plus the exact Itô correction
  ½∫g p′(X) ν dt. Measured against a 64-steps/day reference (paper-like parameters,
  600k paths):

| Scheme | Steps per day | Mean abs IV error (vol points) | Max abs IV error |
| --- | --- | --- | --- |
| Euler | 1 | 1.07 | 4.04 |
| Euler | 4 | 0.30 | 1.18 |
| Trapezoid | 1 | 0.21 | 0.75 |
| Trapezoid (default) | 4 | 0.04 | 0.10 |

  The trapezoid scheme's raw forward has an O(Δt) error (1.8% at 4 steps/day). Moment
  matching to the known forward removes it, and every run reports it in `forward_err`.
- **VIX without simulation.** X_t given X_T is Gaussian, so VIX_T² is a degree-10
  polynomial in X_T. VIX futures and options are 1-D integrals. The quadrature is
  split at the knots of ξ₀, so it is exact to machine precision.

### Validation (`tests/test_quintic.py`)

- **Black–Scholes limit:** constant p gives a flat smile, exact to 1e-9 at ρ = 0 and
  within Monte Carlo error otherwise.
- **Martingale and variance:** the discrete martingale property holds (Euler), and
  E[∫σ²dt] = ∫ξ₀.
- **Symmetry and skew:** the smile is symmetric at ρ = 0, and the skew's sign follows ρ.
- **Time-step convergence.**
- **VIX:** the tower property E[VIX_T²] = forward variance holds to 1e-10. The VIX
  polynomial matches brute-force conditional sampling, and the quadrature future matches
  the simulated state. The VIX smile slopes upward.
- **Cross-module identity:** the Cboe strip of the model's own SPX prices equals the same
  paths' E[−2 ln S_T]/T to 0.01 vol points. This ties the pricer to the data code.

### First real-data calibration (4 Jun 2025, direct Monte Carlo baseline)

Inputs: 125 SPX quotes over 5 expiries (16–177 days), 103 VIX option quotes over
3 monthlies, and 3 VIX futures. Each objective evaluation takes 0.46 s on CPU with
20k paths.

**Lessons:**
1. **Build ξ₀ from the wide strip, wings included.** Built from the cleaned surface,
   with deep-OTM wings dropped, the forward VIX² came out *below* the June VIX future:
   a Jensen violation that no model can fit. With the wide strip, the market convexity
   gaps are +0.48, +1.19 and +1.84 vol points, and up to +5.5 in March 2020.
2. **The joint fit lands in two basins that trade SPX against VIX:**
   - SPX RMSE 0.97 with VIX RMSE 19.1 (H ≈ 0.21, ε ≈ 1/45);
   - SPX RMSE 2.1 with VIX RMSE 9.5 (H ≈ −0.18, ε ≈ 1/15, ρ ≈ −0.98).

   Fixing the paper's H = −0.1 and ε = 1/52 fits worse (cost 28k against 7.4k). The model
   gets the shapes right (SPX skew, upward VIX smiles, futures within 0.5) but not both
   sets of levels within bid–ask from one parameter set. This is the puzzle the project
   is about. See `reports/fit_2025-06-04.png`.

## Neural surrogate (`spxvix.surrogate`)

```bash
uv run python -m spxvix.surrogate.data --n 30000                      # training data, GPU (~28 min)
uv run python -m spxvix.surrogate.data --n 2048 --name test --seed 1 --paths 32768
uv run python -m spxvix.surrogate.train                               # grid-MLP + DeepONet (~3 min)
uv run python scripts/surrogate_vs_mc.py 2025-06-04 2020-03-12 2023-03-15 2024-08-07
```

**What it learns:** (θ, ξ₀ on 10 knots) → SPX implied vols on a 10 maturity × 17
moneyness grid. Maturities run 7–182 days. Moneyness is standardised:
z = k / √(∫₀^τ ξ₀), with z ∈ [−7, 3]. Because ξ₀ is an input, one network serves every
date. VIX is not learned: the quadrature is exact and already takes milliseconds.

**Training data:**
- θ is uniform on the calibrator's search box, so calibration never extrapolates.
- ξ₀ is one of 381 real market curves, with random level, tilt and wiggle. Dates
  flagged for timing problems are excluded.
- Labels come from a batched GPU simulator (`models/batched.py`): 128 surfaces per pass,
  about 57 ms per surface. Paths run in float32 on the GPU; payoffs are computed in
  float64 on the CPU. Measured GPU-vs-CPU bias: 0.026 vol points, against 0.074 of noise.
- Samples with a raw forward error above 2% are dropped (3.3% of samples, at ε below
  about 1/300).
- The loss is the Gaussian likelihood using each label's own Monte Carlo standard error.

**Test set:** 2,048 surfaces at 32k paths, with 0.32 vol points of label noise.

| Network | RMSE (vol points) | Excess over label noise | Within 2 standard errors | 99th percentile | Latency |
| --- | --- | --- | --- | --- | --- |
| Grid-MLP (245k parameters) | **0.75** | **0.67** | **88%** | **2.9** | **0.05 ms** |
| DeepONet (301k parameters) | 0.87 | 0.81 | 81% | 3.4 | 0.33 ms |

The error is concentrated in the deep put wing: about 2 vol points at z = −7, where the
labels themselves carry about 1.2 points of noise. Near the money it is 0.2–0.3. The
DeepONet's ability to answer any (τ, k) without interpolation isn't rewarded on this
data, so the grid-MLP is the default.

**Calibration.** The objective is the same as the Monte Carlo calibrator's, using
32 Sobol starting points. Every winner is re-priced with 200k-path Monte Carlo before
it is reported.

| Date | Time (32 starts) | SPX RMSE (in bid–ask) | VIX RMSE (in bid–ask) | Surrogate vs MC at the optimum |
| --- | --- | --- | --- | --- |
| 2025-06-04 | 31 s | 2.14 (7%) | 10.1 (10%) | 0.30 |
| 2020-03-12 | 18 s | 3.70 (10%) | 11.9 (3%) | 0.94 |
| 2023-03-15 | 17 s | 0.65 (31%) | 8.6 (14%) | 0.29 |
| 2024-08-07 | 17 s | 0.73 (35%) | 24.8 (0%) | 0.30 |

RMSEs and the last column are in vol points.

- **It finds the same optimum as direct Monte Carlo.** On 2025-06-04 the result is
  SPX 2.14 / VIX 10.1, against 2.13 / 9.5 from Monte Carlo.
- **It is about 70× faster per local solve** (0.5–1.0 s against 50–150 s). One
  objective evaluation takes 2.8 ms, against 460 ms.
- **2024-08-07 is the puzzle in reverse.** Two days after the 5 Aug VIX spike, SPX fits
  to 0.73 vol points, upside smile included. But VIX options imply 175–290%
  vol-of-vol, more than any parameter set consistent with the SPX surface produces.
- **Known limits:**
  - Surrogate error grows at extreme vol levels (0.94 on 12 Mar 2020).
  - ξ₀ is used as projected on the 10 knots, for both markets.
  - Sobolev training (fitting ∂σ/∂θ) is not done yet.

## Six years of calibrations (`scripts/calibrate_all.py`)

```bash
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1          # one thread per process, or they fight
for i in 0 1 2 3; do uv run python scripts/calibrate_all.py --shard $i --of 4 & done; wait
uv run python scripts/calibrate_all.py --summarise          # reports/all_dates/summary.{csv,json}, timeseries.png
```

All 381 clean dates, each searched from 32 independent starts and re-priced with Monte Carlo
(at least 100k paths).
The SPX quotes use the five Cboe expiries nearest 14, 30, 60, 91 and 182 days, never beyond
182 days (`SPX_MAX_DAYS`), the end of the surrogate's grid. Before this cap the expiry nearest
182 days was often 184+ days: on 152 of 381 dates a whole maturity was ignored by the surrogate
search but still scored by the Monte Carlo re-price. Those dates were recalibrated; the medians
moved by at most 0.01 vol points. The run is resumable: one JSON per date. With four single-threaded
processes it takes about 80 minutes; more threads per process made it slower.

| | 10th pct | median | 90th pct |
|---|---|---|---|
| SPX RMSE (vol pts) | 0.62 | 1.16 | 2.00 |
| VIX RMSE (vol pts) | 5.9 | 9.4 | 14.8 |
| SPX quotes inside bid–ask | 8% | 22% | 37% |
| VIX quotes inside bid–ask | 5% | 12% | 23% |
| VIX futures, mean error (points) | −0.84 | −0.36 | +0.02 |
| Surrogate vs MC at the optimum (vol pts) | 0.14 | 0.32 | 0.61 |

- No date has a majority of VIX quotes inside the bid–ask.
- ρ is stable week to week (median move 0.04). H flips between the two ends of its range
  (median move 0.21 on a range of 0.9), and 56% of dates have a parameter on a bound.

## Neural volatility function (`spxvix.models.neural_vol`, `scripts/neural_vol_experiment.py`)

```bash
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for d in 2025-06-04 2020-03-12 2023-03-15 2024-08-07; do
  uv run python scripts/neural_vol_experiment.py $d --v2 &            # ~50 min each
  uv run python scripts/neural_vol_experiment.py $d --xi vix --v2 &   # ~80 min each
done; wait
uv run python scripts/neural_vol_experiment.py --summarise
uv run python scripts/single_smile.py 2025-06-04 0 --seeds 0 1 2 3 4 5 6 7   # one VIX smile, ~80 min
for d in 2020-03-12 2023-03-15 2024-08-07; do uv run python scripts/single_smile.py $d 0; done
uv run python scripts/single_smile.py --summarise
```

σ_t = g0(t)·f(X_t/s) with f(u) = quintic + a 32×32 tanh network whose output layer starts at
zero, so the model nests the quintic. It is trained with Adam by back-propagating through the
Monte Carlo pricer:
- f is tabulated once per step and interpolated along the paths;
- VIX uses Gauss–Hermite for the inner expectation;
- implied vols are solved outside the graph, with one Newton step inside for exact gradients.

With the network off it reproduces `quintic_ou`: VIX to 2e-6 relative, SPX within MC error.

**Training is delicate.** The first version (no `--v2`) trained everything at learning rate 1e-2
(network 0.3×). Its first Adam steps knock the quintic out of its basin, the objective settles
above the start, and `train()` keeps the best validation checkpoint, which is the start: the
network "added 0–1.5%" because it never moved. `--v2` trains the network for 800 steps at 1e-3
for the model's parameters and 1e-2 for the network (`net_lr_scale=10`), writing
`reports/neural_vol/<date>[_xiadj]_v2.json`. Even then the outcome depends on the network's
random initialisation (below).

Joint objective ½Σr², re-priced with 200k paths. "Held out" is the network's change to the
objective on two SPX maturities and one VIX expiry that were never in it:

| Date | Surrogate optimum | Polynomial, polished | + network | Held out | Consistent ξ0 | Consistent ξ0 + network |
|---|---|---|---|---|---|---|
| 2025-06-04 | 7,714 | 7,165 | 6,905 (−4%) | −4% | 7,442 | 6,658 (−11%; held out −41%) |
| 2020-03-12 | 7,779 | 7,211 | 7,211 (0%) | 0% | 3,210 | 2,963 (−8%; held out −9%) |
| 2023-03-15 | 1,851 | 1,581 | 1,189 (−25%) | +13% | 1,195 | 845 (−29%; held out +30%) |
| 2024-08-07 | 2,128 | 1,034 | 878 (−15%) | +7% | 1,048 | 982 (−6%; held out −3%) |

- The network fits the training quotes 0–29% better, but on held-out maturities it ranges from 41%
  better to 30% worse. VIX RMSE stays 5–15 vol pts: the polynomial is a small part of the problem.
- Gradient polish through the simulator beats the surrogate's optimum by 7–15% on three dates
  and by half on 2024-08-07.
- "Consistent ξ0" is explained in the next section.

**Can the network learn anything the quintic cannot? (`scripts/single_smile.py`)** One VIX
expiry, consistent ξ0, no SPX: the objective is exact quadrature, so there is no Monte Carlo
noise, and the quintic is fitted by a deterministic 32-start Sobol least-squares search. The
network then starts from the best quintic.

| Date, expiry | Best quintic: J / in bid–ask | + network: J / in bid–ask |
|---|---|---|
| 2025-06-04, 14 d | 814 / 11% | 69 / 34% (RMSE 17.7 → 4.5 vol pts) |
| other three dates | 1–3 / 96–100% | nothing to learn |

On 4 June 2025 the 14-day VIX smile rises from 61% to 210% implied vol and no quintic follows
it; this one expiry is why VIX-alone fits fail on that date (the two later expiries fit at 97% and
100% in bid–ask). Over eight network initialisations the result was 814, 77, 76, 69, 814, 439, 74,
69: five succeed, two never leave the start.

**A planted-truth test (`scripts/planted_truth.py`) did not discriminate.** Quotes generated by
f = quintic + 0.25u² were fitted almost as well by the quintic alone (objective 71) as by the
network (72), against a starting 2,165 and a noise floor of 11: the quintic's coefficients absorb
the planted term. Prices constrain the shape of f only weakly, which is also why the single-smile
test above, where the quintic demonstrably fails, is the evidence for the network's capacity.

## Do the two markets agree? (`scripts/consistency_check.py`)

```bash
uv run python scripts/consistency_check.py      # reports/consistency.csv
```

Two model-free prices of E[VIX_T²]: the SPX forward variance (1/Δ)∫ξ0, and Carr–Madan on VIX
options, F² + 2∫P dK + 2∫C dK.

- On 94% of 1,524 date–expiry pairs the SPX side is below the VIX side even at VIX bid prices.
- The median gap grows with maturity: 0.44 vol points at 27 days, 1.17 at 119 days.
- The calibrated model's mean VIX futures error has correlation 0.91 with this gap across the
  381 dates.

Rescaling ξ0 on each VIX window to close the gap (`--xi-adjusted`) and refitting:
- VIX alone then fits on three of four dates (2023-03-15: objective 352 → 15, 94% of quotes
  inside the bid–ask). 2025-06-04 does not improve.
- The joint fit improves on two dates (−55%, −25%) and is unchanged on two.

### Is the gap an artefact? (`scripts/gap_investigation.py`)

```bash
uv run python scripts/gap_investigation.py --every 1    # all 381 dates, ~7 min; reports/gap_investigation.csv
```

The SPX side is rebuilt from raw quotes several ways. Median gap to the VIX mid (vol points),
by VIX expiry:

| Days to VIX expiry | Pipeline | + zero-bid quotes at half ask | + flat-vol tails | Fine integral | SPX bid–ask band width |
|---|---|---|---|---|---|
| 27 | −0.44 | −0.05 | −0.41 | −0.42 | 0.84 |
| 56 | −0.74 | −0.35 | −0.69 | −0.72 | 1.53 |
| 84 | −0.93 | −0.64 | −0.88 | −0.92 | 2.33 |
| 119 | −1.17 | −0.99 | −1.12 | −1.15 | 3.34 |

- Strike discretisation and far tails are not the cause (0.02–0.05).
- The VIX-side estimator is not inflated: on the model's own VIX prices at the listed strikes
  it recovers the truth to −0.05 on average and never overshoots.
- The VIX mid is inside the SPX no-arbitrage band on 49–72% of pairs, at its upper edge.
- SPX options with no bid, which the pipeline drops as Cboe's spot rule does, do **not**
  explain it. Valuing them at half their ask shifts the median, but the adjustment is
  uncorrelated with the gap (−0.03) and raises the RMS gap from 1.9 to 2.4 vol points: it is
  tick-size noise.

**Still open.** The cause. Candidates outside our data: the parity-implied VIX futures were
not checked against exchange settlements, and VIX derivatives settle to an opening auction,
not to the closing quotes we observe. Cboe's settlements and 3-month index were not pulled.

## Uncertainty (`spxvix.surrogate.posterior`, `scripts/uq_bands.py`)

```bash
for d in 2025-06-04 2020-03-12 2023-03-15 2024-08-07; do
  uv run python scripts/uq_bands.py $d --threads 2 &      # ~20 min each, run in parallel
done; wait
uv run python scripts/uq_bands.py --summarise              # pooled coverage -> reports/uq/summary.json
uv run python scripts/uq_bands.py --replot 2025-06-04      # redraw bands from saved chains
```

**Likelihood.** Residuals in half-spread units, in three blocks (SPX vols, VIX vols, VIX futures).
Each block has an unknown error scale with a Jeffreys prior. That scale integrates out, so
p(θ | quotes) ∝ Π_b SSR_b(θ)^(−n_b/2), with a uniform prior on the calibration box. The
*adjusted* variant replaces n_b with the AR(1) effective sample size n_b(1−φ_b)/(1+φ_b), where φ_b
is the lag-1 correlation of the residuals along strike.

**Sampler.** An affine-invariant ensemble (stretch move) with 32 walkers × 1,600 steps (600
burn-in): 51k evaluations, about 2 minutes per chain. Direct Monte Carlo would take about 6.5
hours for the same chain.

| | 2025-06-04 | 2020-03-12 | 2023-03-15 | 2024-08-07 |
|---|---|---|---|---|
| ρ, 90% | [−0.91, −0.76] | [−0.65, −0.51] | [−0.82, −0.78] | [−0.83, −0.79] |
| ε, 90% | [1/71, 1/17] | [1/28, 1/9] | [1/23, 1/12] | [1/62, 1/28] |
| H, 90% | [−0.44, 0.26] | [−0.18, 0.29] | [−0.37, 0.03] | [0.09, 0.31] |
| SPX band, parameter / predictive (vol pts) | 1.75 / 4.4 | 1.07 / 16.1 | 0.25 / 1.6 | 0.28 / 1.7 |
| Posterior SD, surrogate vs MC (vol pts) | 0.92 vs 0.98 | 1.29 vs 1.31 | 0.24 vs 0.30 | 0.51 vs 0.54 |
| Leave-one-expiry-out coverage, 50/90 (naive) | 52/88% | 30/85% | 52/82% | 46/77% |

**What this shows**
- ρ is well identified and ε is pinned to within a factor of 2–4. H is weakly identified, and
  α3, α5 are essentially unidentified: the "two basins" are the two ends of one ridge.
- The Gauss–Newton Laplace approximation is off by up to 15× in some directions, so MCMC is
  required.
- Pooled out-of-sample coverage over 500 held-out quotes:
  - naive: 45% / 83% at nominal 50% / 90% (slightly overconfident);
  - AR(1)-adjusted: 97% / 100% (far too wide).
- The parameter band alone covers only 29% of held-out quotes at 90%: model error dominates
  parameter error.
- The misses sit at the shortest and longest held-out expiries, where the model is
  extrapolating in maturity.

**Caveat.** Integrated autocorrelation times are 75–121 steps, giving 265–424 effective
samples per chain. That is enough for 90% bands, not for tails.

## Notebook

```bash
uv run --with nbformat --with nbconvert --with ipykernel python scripts/build_notebook.py
cd notebook && uv run --with nbconvert --with ipykernel jupyter nbconvert --to notebook --execute --inplace spxvix_showcase.ipynb
```

`notebook/spxvix_showcase.ipynb` is the project's code as one executed notebook.
It tells the project as one argument, with a link to this repository and to the source of each
step. The quick steps run live (a few minutes in all); the slow ones load results saved by the
scripts above. Plotting and table code lives in `notebook/nb_helpers.py`. It needs the licensed data and the
trained networks under `data/` to run,
but its stored outputs can be read without them.

## Slides

```bash
uv run python scripts/slide_figures.py      # slides/fit_example.png, slides/six_years.png
uv run python scripts/slide_equations.py    # slides/eq/*.png (needs pdflatex and pdftocairo)
uv run python scripts/export_slides.py      # slides/showcase.pdf (needs Google Chrome)
```

`slides/showcase.pdf` is the three-slide showcase: problem setting, method, results, each with
its equations. The deck's source is `slides/deck/project` (one HTML file per slide plus
`deck.css`).

## Write-up

`paper/paper.pdf` (source `paper/paper.tex`, figures in `paper/figs/`) is the 8-page
write-up of the project. Rebuild with `cd paper && pdflatex paper.tex` (run twice).
