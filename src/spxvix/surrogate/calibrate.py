"""Joint SPX/VIX calibration with the neural surrogate for SPX and exact quadrature for VIX.

Same objective as the direct-MC calibrator (calibrate_mc.residuals), with SPX
implied vols from the surrogate. Because one evaluation costs ~1 ms instead of
~0.5 s, we can afford a proper multi-start search; the winner is then re-priced
with full Monte Carlo, so reported fit quality never relies on the surrogate.

    uv run python -m spxvix.surrogate.calibrate 2025-06-04
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.stats import qmc

from ..data.config import CLEAN
from ..models import calibrate_mc as cm
from ..models.quintic_ou import price_vix
from . import grid as G
from .train import load_model


class SurrogateObjective:
    def __init__(self, m: cm.MarketDay, model, w_vix: float = 1.0):
        self.m, self.model, self.w_vix = m, model, w_vix
        # The surrogate was trained on xi_0 projected on its knots: use the same curve
        # for SPX and VIX so both markets see one consistent model.
        self.xi = G.project_xi(m.xi0)
        self.fv = G.to_forward_variance(self.xi)
        tau = m.spx.tau.to_numpy()
        w = G.total_var(self.xi[None, :], tau)[0]
        self.tau_t = torch.tensor(tau, dtype=torch.float32)[None]
        self.z_t = torch.tensor(m.spx.k.to_numpy() / np.sqrt(w), dtype=torch.float32)[None]
        self.xi_t = torch.tensor(self.xi, dtype=torch.float32)[None]
        self.in_domain = (tau >= G.TAUS[0]) & (tau <= G.TAUS[-1]) & \
            (self.z_t.numpy()[0] >= G.Z[0]) & (self.z_t.numpy()[0] <= G.Z[-1])
        # Hot-loop constants as plain arrays (pandas indexing cost ~1 ms per call).
        self.spx_mid, self.spx_hs = m.spx.iv_mid.to_numpy(), m.spx.half_spread.to_numpy()
        self.vix_mid, self.vix_hs = m.vix.iv_mid.to_numpy(), m.vix.half_spread.to_numpy()
        self.fut_mkt = m.vix_fut.F.to_numpy()
        strikes = m.vix.strike.to_numpy()
        keys = m.vix.expiry_key.to_numpy()
        self.vix_slices = [(r.tau, keys == r.expiry_key, strikes[keys == r.expiry_key])
                           for r in m.vix_fut.itertuples()]
        self.log_tau_q = np.log(tau)
        self.z_q = self.z_t.numpy()[0].astype(float)

    def spx_iv(self, theta):
        th = torch.tensor(np.asarray(theta, np.float32))[None]
        with torch.no_grad():
            if self.model.kind == "deeponet":
                return torch.exp(self.model(th, self.xi_t, self.tau_t, self.z_t))[0].double().numpy()
            grid = torch.exp(self.model(th, self.xi_t))[0].double().numpy()      # (nT, nZ)
        from scipy.interpolate import RegularGridInterpolator

        f = RegularGridInterpolator((np.log(G.TAUS), G.Z), grid, bounds_error=False, fill_value=None)
        return f(np.column_stack([self.log_tau_q, self.z_q]))

    def vix(self, theta):
        p = cm.theta_to_params(theta)
        iv = np.empty(len(self.vix_mid))
        fut = np.empty(len(self.vix_slices))
        for j, (tau, sel, K) in enumerate(self.vix_slices):
            r = price_vix(p, self.fv, tau, K, n_grid=1201)
            iv[sel], fut[j] = r.iv, r.future
        return iv, fut

    def residuals(self, theta):
        r1 = (self.spx_iv(theta) - self.spx_mid) / self.spx_hs
        r1 = np.where(self.in_domain, r1, 0.0)
        viv, fut = self.vix(theta)
        r2 = np.sqrt(self.w_vix) * (viv - self.vix_mid) / self.vix_hs
        r3 = np.sqrt(self.w_vix) * (fut - self.fut_mkt) / cm.FUTURE_TICK
        r = np.concatenate([r1, r2, r3])
        return np.where(np.isfinite(r), r, 50.0)


def calibrate(m: cm.MarketDay, model, n_starts: int = 32, seed: int = 0, w_vix: float = 1.0):
    obj = SurrogateObjective(m, model, w_vix)
    starts = qmc.scale(qmc.Sobol(len(cm.LOWER), seed=seed).random(n_starts), cm.LOWER, cm.UPPER)
    t0 = time.time()
    sols = []
    for s in starts:
        sol = least_squares(obj.residuals, s, bounds=(cm.LOWER, cm.UPPER), x_scale="jac",
                            diff_step=1e-3, max_nfev=200)
        sols.append(sol)
    sols.sort(key=lambda s: s.cost)
    return sols, obj, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("date")
    ap.add_argument("--model", default="deeponet", choices=["deeponet", "grid_mlp"])
    ap.add_argument("--starts", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(4)
    m = cm.load_market_day(CLEAN, a.date)
    model = load_model(a.model)
    sols, obj, secs = calibrate(m, model, a.starts)
    best = sols[0]
    costs = np.array([s.cost for s in sols])
    print(f"{a.model}: {a.starts} starts in {secs:.1f}s ({secs / a.starts * 1e3:.0f} ms per local solve); "
          f"best cost {best.cost:.0f}; {np.sum(costs < 1.05 * best.cost)} starts within 5% of best")
    # Ground truth: re-price the winner with full MC (no surrogate in the reported numbers).
    rep = cm.fit_report(best.x, m)
    sur_iv = obj.spx_iv(best.x)
    rep["surrogate_vs_mc_spx_rmse_volpts"] = float(100 * np.sqrt(np.nanmean((sur_iv - rep["spx_model_iv"]) ** 2)))
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith(("_iv", "_fut"))}, indent=1, default=float))
    return best, rep


if __name__ == "__main__":
    main()
