"""Direct Monte Carlo joint SPX/VIX calibration of the quintic OU model.

This is the slow, exact baseline the neural surrogate must beat on speed and
match on accuracy. Design:
* xi_0 is bootstrapped from the day's model-free variance strip (not fitted).
* Free parameters theta = (rho, H, eps, a0, a3, a5) with a1 = 1 fixed: g_0
  normalises p, so the alphas are only identified up to scale.
* Common random numbers (fixed seed): the objective is deterministic, and with
  conditional MC it is smooth in theta, so a Gauss-Newton solver works.
* Residuals are in units of each quote's half bid-ask spread in vol: |r| <= 1
  means "inside the market". VIX futures residuals are in units of 5 cents.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..data.vix_replication import cboe_expiry_mask
from .forward_variance import ForwardVariance, market_forward_variance
from .quintic_ou import QuinticParams, price_spx, price_vix

SPX_TARGET_DAYS = (14, 30, 60, 91, 182)
SPX_MAX_DAYS = 182.0           # = the surrogate grid's longest maturity (surrogate/grid.py)
MIN_HALF_SPREAD_VOL = 0.0025   # 0.25 vol pts floor so ultra-tight quotes don't dominate
FUTURE_TICK = 0.05


@dataclass
class MarketDay:
    date: pd.Timestamp
    xi0: ForwardVariance
    spx: pd.DataFrame        # tau, k, iv_mid, half_spread, expiry_key
    vix: pd.DataFrame        # tau, strike, iv_mid, half_spread, F, expiry_key
    vix_fut: pd.DataFrame    # tau, F, expiry_key


def load_market_day(clean_dir, date, n_strikes: int = 25, n_vix_expiries: int = 3,
                    k_range=(-0.35, 0.12)) -> MarketDay:
    date = pd.Timestamp(date)
    spx = pd.read_parquet(clean_dir / "spx_surface.parquet", filters=[("date", "==", date)])
    fwd = pd.read_parquet(clean_dir / "spx_forwards.parquet", filters=[("date", "==", date)])
    vix = pd.read_parquet(clean_dir / "vix_surface.parquet", filters=[("date", "==", date)])
    vf = pd.read_parquet(clean_dir / "vix_forwards.parquet", filters=[("date", "==", date)])

    # xi_0 from the wide strip: the cleaned surface drops deep-OTM wings, which carry
    # real variance; using it biases xi_0 (and hence model VIX futures) low.
    strip = pd.read_parquet(clean_dir / "spx_strip.parquet", filters=[("date", "==", date)])
    xi0 = market_forward_variance(strip, fwd, date)

    f = fwd[(fwd.method != "none") & cboe_expiry_mask(fwd)]
    # Only expiries the surrogate covers (its grid ends at SPX_MAX_DAYS). Picking the expiry
    # nearest 182 days without this cap chose one of 184+ days on ~40% of dates, which the
    # surrogate search then ignored while the Monte Carlo re-price still scored it.
    f = f[f.tau * 365 <= SPX_MAX_DAYS + 1e-6]
    picks = []
    for d in SPX_TARGET_DAYS:
        j = (f.tau * 365 - d).abs().idxmin()
        picks.append(f.loc[j, "expiry_key"])
    s = spx[spx.expiry_key.isin(set(picks)) & ~spx.arb_flag & spx.iv_spread.notna()]
    s = s[(s.k >= k_range[0]) & (s.k <= k_range[1])]
    rows = []
    for key, g in s.groupby("expiry_key"):  # thin to ~n_strikes evenly spaced in k
        g = g.sort_values("k")
        idx = np.unique(np.round(np.linspace(0, len(g) - 1, min(n_strikes, len(g)))).astype(int))
        rows.append(g.iloc[idx])
    s = pd.concat(rows)
    spx_df = pd.DataFrame({"expiry_key": s.expiry_key, "tau": s.tau, "k": s.k, "iv_mid": s.iv_mid,
                           "half_spread": np.maximum(0.5 * s.iv_spread, MIN_HALF_SPREAD_VOL)})

    vm = vf[(vf.method != "none") & (vf.root == "VIX") & (vf.tau * 365 >= 7)].sort_values("tau")
    keys = vm.expiry_key.head(n_vix_expiries).tolist()
    v = vix[vix.expiry_key.isin(keys) & vix.iv_spread.notna() & (vix.root == "VIX")]
    v = v.merge(vm[["expiry_key", "F"]].rename(columns={"F": "F_mkt"}), on="expiry_key")
    v = v[(v.strike >= 0.8 * v.F_mkt) & (v.strike <= 2.5 * v.F_mkt)]
    vix_df = pd.DataFrame({"expiry_key": v.expiry_key, "tau": v.tau, "strike": v.strike,
                           "iv_mid": v.iv_mid, "F": v.F_mkt,
                           "half_spread": np.maximum(0.5 * v.iv_spread, 0.01)})
    fut = vm[vm.expiry_key.isin(keys)][["expiry_key", "tau", "F"]]
    return MarketDay(date, xi0, spx_df.reset_index(drop=True), vix_df.reset_index(drop=True),
                     fut.reset_index(drop=True))


def theta_to_params(theta) -> QuinticParams:
    """theta = (rho, H, log eps, log a0, log a3, log a5), a1 = 1. Log-alphas let the
    optimiser move across orders of magnitude (the paper's a0 ~ 0.01 a1)."""
    rho, H, log_eps, la0, la3, la5 = theta
    return QuinticParams(rho=rho, H=H, eps=float(np.exp(log_eps)),
                         alpha=(float(np.exp(la0)), 1.0, float(np.exp(la3)), float(np.exp(la5))))


THETA0 = np.array([-0.7, -0.1, np.log(1 / 52), np.log(0.01), np.log(0.2), np.log(0.2)])
LOWER = np.array([-0.999, -0.45, np.log(1 / 365), np.log(1e-4), np.log(1e-4), np.log(1e-4)])
UPPER = np.array([0.0, 0.45, np.log(2.0), np.log(1e2), np.log(1e2), np.log(1e2)])


def model_quotes(theta, m: MarketDay, n_paths: int, seed: int, steps_per_year: int = 1460):
    p = theta_to_params(theta)
    taus = np.sort(m.spx.tau.unique())
    ks = np.sort(m.spx.k.unique())
    r = price_spx(p, m.xi0, taus, ks, n_paths=n_paths, seed=seed, steps_per_year=steps_per_year)
    ti = {t: i for i, t in enumerate(r.maturities)}
    ki = {k: i for i, k in enumerate(r.log_strikes)}
    spx_iv = np.array([r.iv[ti[t], ki[k]] for t, k in zip(m.spx.tau, m.spx.k)])
    vix_iv = np.empty(len(m.vix))
    fut = np.empty(len(m.vix_fut))
    for j, row in enumerate(m.vix_fut.itertuples()):
        sel = (m.vix.expiry_key == row.expiry_key).to_numpy()
        res = price_vix(p, m.xi0, row.tau, m.vix.strike.to_numpy()[sel])
        vix_iv[sel] = res.iv
        fut[j] = res.future
    return spx_iv, vix_iv, fut, r


def residuals(theta, m: MarketDay, n_paths: int, seed: int, w_vix: float = 1.0):
    spx_iv, vix_iv, fut, _ = model_quotes(theta, m, n_paths, seed)
    r1 = (spx_iv - m.spx.iv_mid.to_numpy()) / m.spx.half_spread.to_numpy()
    r2 = np.sqrt(w_vix) * (vix_iv - m.vix.iv_mid.to_numpy()) / m.vix.half_spread.to_numpy()
    r3 = np.sqrt(w_vix) * (fut - m.vix_fut.F.to_numpy()) / FUTURE_TICK
    r = np.concatenate([r1, r2, r3])
    return np.where(np.isfinite(r), r, 50.0)  # NaN IV (no solution) = heavy penalty


def calibrate(m: MarketDay, theta0=THETA0, n_paths: int = 20_000, seed: int = 0, max_nfev: int = 60,
              verbose: int = 0):
    t0 = time.time()
    sol = least_squares(residuals, theta0, bounds=(LOWER, UPPER), args=(m, n_paths, seed),
                        x_scale="jac", diff_step=1e-3, max_nfev=max_nfev, verbose=verbose)
    return sol, time.time() - t0


def fit_report(theta, m: MarketDay, n_paths: int = 200_000, seed: int = 123) -> dict:
    """Out-of-sample check: re-price with fresh paths, 10x more of them."""
    spx_iv, vix_iv, fut, r = model_quotes(theta, m, n_paths, seed)
    e1 = (spx_iv - m.spx.iv_mid.to_numpy()) / m.spx.half_spread.to_numpy()
    e2 = (vix_iv - m.vix.iv_mid.to_numpy()) / m.vix.half_spread.to_numpy()
    return {
        "params": theta_to_params(theta).__dict__,
        "spx_rmse_volpts": float(100 * np.sqrt(np.nanmean((spx_iv - m.spx.iv_mid) ** 2))),
        "spx_inside_bidask_pct": float(100 * np.nanmean(np.abs(e1) <= 1)),
        "vix_rmse_volpts": float(100 * np.sqrt(np.nanmean((vix_iv - m.vix.iv_mid) ** 2))),
        "vix_inside_bidask_pct": float(100 * np.nanmean(np.abs(e2) <= 1)),
        "vix_future_err": (fut - m.vix_fut.F.to_numpy()).round(3).tolist(),
        "max_mc_iv_stderr_volpts": float(100 * np.nanmax(r.iv_stderr)),
        "spx_model_iv": spx_iv, "vix_model_iv": vix_iv, "vix_model_fut": fut,
    }
