"""A learned volatility function inside the OU model, trained through the simulator.

The quintic OU model fixes sigma_t = g_0(t) p(X_t) with p an odd quintic. Here

    sigma_t = g_0(t) f(X_t / s),     f(u) = c0 + c1 u + c3 u^3 + c5 u^5 + NN(u),

s the stationary std of X, and g_0 still normalises E[sigma_t^2] = xi_0(t). With NN = 0 this
*is* the quintic model (c_k = alpha_k s^k), so the neural model nests it: any improvement in
fit is due to the extra freedom in f and nothing else. The question it answers: does the model
miss the joint SPX/VIX fit because the polynomial is too rigid, or because one factor is not enough?

Everything is differentiable in (rho, H, eps, c, NN weights):

* f is a scalar function of a scalar, so it is tabulated on a fine u-grid once per step and
  interpolated linearly along the paths. Back-propagating through a 180-day, 728-step
  simulation then costs a few (steps x paths) tensors, not one network graph per step.
* SPX: the same conditional Monte Carlo and trapezoid + Ito scheme as quintic_ou.simulate_paths.
* VIX: VIX_T^2 = (1/D) int g_0^2 E[f(X_t)^2 | X_T] dt is no longer a polynomial in X_T; the
  inner expectation is Gauss-Hermite, the time integral Gauss-Legendre split at xi_0 knots.
* Implied vols: solved by bisection outside the graph, then one Newton step inside it, so
  values are exact and gradients are d iv = d price / vega.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..data.black import greeks, implied_vol
from . import calibrate_mc as cm
from .forward_variance import ForwardVariance
from .quintic_ou import VIX_WINDOW, _black_undisc_torch, _leggauss, _time_grid

DT = torch.float64
U_MAX, N_TAB = 12.0, 6001                      # tabulation grid for f: du = 0.004
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(64)
GH_X = torch.tensor(_GH_X, dtype=DT)
GH_W = torch.tensor(_GH_W / np.sqrt(2 * np.pi), dtype=DT)
_GH32 = np.polynomial.hermite_e.hermegauss(32)
GH32_X = torch.tensor(_GH32[0], dtype=DT)
GH32_W = torch.tensor(_GH32[1] / np.sqrt(2 * np.pi), dtype=DT)
POW = torch.tensor([0.0, 1.0, 3.0, 5.0], dtype=DT)
FAST = dict(n_grid=401, n_gl=8, fast_gh=True)       # VIX quadrature used inside the training loop
LO, HI = cm.LOWER, cm.UPPER                    # same box as the quintic calibration


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(np.log(p / (1 - p)))


class NeuralVol(nn.Module):
    def __init__(self, theta, width: int = 32, use_net: bool = True):
        """theta: quintic parameters (rho, H, log eps, log a0, log a3, log a5); the model starts there."""
        super().__init__()
        rho, H, le, la0, la3, la5 = (float(t) for t in theta)
        self.raw_rho = nn.Parameter(torch.tensor(_logit((rho - LO[0]) / (HI[0] - LO[0])), dtype=DT))
        self.raw_H = nn.Parameter(torch.tensor(_logit((H - LO[1]) / (HI[1] - LO[1])), dtype=DT))
        self.raw_le = nn.Parameter(torch.tensor(_logit((le - LO[2]) / (HI[2] - LO[2])), dtype=DT))
        self.net = nn.Sequential(nn.Linear(1, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                 nn.Linear(width, 1)).to(DT)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.use_net = use_net
        if not use_net:
            for p in self.net.parameters():
                p.requires_grad_(False)
        s = float(self.s_ref.detach())
        alpha = np.array([np.exp(la0), 1.0, np.exp(la3), np.exp(la5)])
        c = alpha * s ** POW.numpy()
        self.c = nn.Parameter(torch.tensor(c / np.abs(c).max(), dtype=DT))   # overall scale is absorbed by g_0

    # ---- constrained parameters
    @property
    def rho(self):
        return LO[0] + (HI[0] - LO[0]) * torch.sigmoid(self.raw_rho)

    @property
    def H(self):
        return LO[1] + (HI[1] - LO[1]) * torch.sigmoid(self.raw_H)

    @property
    def eps(self):
        return torch.exp(LO[2] + (HI[2] - LO[2]) * torch.sigmoid(self.raw_le))

    @property
    def kappa(self):
        return (0.5 - self.H) / self.eps

    @property
    def nu(self):
        return self.eps ** (self.H - 0.5)

    @property
    def s_ref(self):
        return self.nu / torch.sqrt(2 * self.kappa)

    def x_var(self, t):
        return self.nu**2 * (-torch.expm1(-2 * self.kappa * t)) / (2 * self.kappa)

    # ---- the volatility function
    def f(self, u):
        """f(u) at arbitrary u (direct network evaluation; used for the table and the VIX)."""
        poly = (self.c * u[..., None] ** POW).sum(-1)
        if not self.use_net:
            return poly
        return poly + self.net(u.reshape(-1, 1) / 3.0).reshape(u.shape)

    def table(self):
        u = torch.linspace(-U_MAX, U_MAX, N_TAB, dtype=DT)
        ft = self.f(u)
        du = u[1] - u[0]
        fp = torch.cat([(ft[1:2] - ft[0:1]) / du, (ft[2:] - ft[:-2]) / (2 * du), (ft[-1:] - ft[-2:-1]) / du])
        return ft, fp

    @staticmethod
    def interp(tab, u):
        t = (u.clamp(-U_MAX, U_MAX) + U_MAX) * ((N_TAB - 1) / (2 * U_MAX))
        i = t.detach().floor().long().clamp(max=N_TAB - 2)
        w = t - i
        return tab[i] * (1 - w) + tab[i + 1] * w

    def mean_f2(self, ft, var):
        """E[f(X/s)^2], X ~ N(0, var): Gauss-Hermite on the table. var: (n,) -> (n,)."""
        r = torch.sqrt(var.clamp(min=1e-24)) / self.s_ref      # Var X_0 = 0: keep d sqrt finite
        return (self.interp(ft, r[:, None] * GH_X[None, :]) ** 2 * GH_W).sum(-1).clamp(min=1e-300)

    # ---- SPX: conditional Monte Carlo, differentiable
    def simulate(self, xi0: ForwardVariance, maturities, n_paths: int, seed: int, steps_per_year: int = 1460):
        mats = np.sort(np.asarray(maturities, float))
        grid = _time_grid(mats, steps_per_year)
        dt_np = np.diff(grid)
        dt = torch.tensor(dt_np, dtype=DT)
        tg = torch.tensor(grid, dtype=DT)
        mid = 0.5 * (tg[:-1] + tg[1:])
        k, nu = self.kappa, self.nu
        decay = torch.exp(-k * dt)
        var_I = self.x_var(dt)
        beta = nu * (-torch.expm1(-k * dt)) / k / dt
        resid = torch.sqrt((var_I - beta**2 * dt).clamp(min=1e-30))
        ft, fp = self.table()
        xi_step = torch.tensor(xi0(0.5 * (grid[:-1] + grid[1:])), dtype=DT)
        g = torch.sqrt(xi_step / self.mean_f2(ft, self.x_var(tg[:-1])))
        g_r = torch.sqrt(xi_step / self.mean_f2(ft, self.x_var(tg[1:])))
        g_m = torch.sqrt(xi_step / self.mean_f2(ft, self.x_var(mid)))

        gen = torch.Generator().manual_seed(seed)
        half = n_paths // 2
        z = torch.randn(len(dt_np), 2, half, generator=gen, dtype=DT)
        z = torch.cat([z, -z], dim=2)                                  # antithetic
        dW = torch.sqrt(dt)[:, None] * z[:, 0]
        X = [torch.zeros(2 * half, dtype=DT)]
        for j in range(len(dt_np)):                                   # exact OU recursion (no network inside)
            X.append(decay[j] * X[-1] + beta[j] * dW[j] + resid[j] * z[j, 1])
        u = torch.stack(X) / self.s_ref                                # (steps + 1, N)
        P = self.interp(ft, u)
        DP = self.interp(fp, u) / self.s_ref                           # d f / d X
        s0, s1 = g[:, None] * P[:-1], g_r[:, None] * P[1:]
        ito = 0.25 * nu * (dt * g_m)[:, None] * (DP[:-1] + DP[1:])
        A = torch.cumsum(0.5 * (s0 + s1) * dW - ito, dim=0)
        V = torch.cumsum(0.5 * (s0 * s0 + s1 * s1) * dt[:, None], dim=0)
        idx = torch.tensor(np.searchsorted(grid, mats) - 1)
        return A[idx], V[idx], mats

    def spx_prices(self, xi0, tau, k, n_paths: int, seed: int, steps_per_year: int = 1460):
        """Undiscounted OTM prices (F = 1) for quotes (tau_i, k_i). Returns (n_quotes,) tensor."""
        tau, k = np.asarray(tau, float), np.asarray(k, float)
        A, V, mats = self.simulate(xi0, np.unique(tau), n_paths, seed, steps_per_year)
        rho = self.rho
        S = torch.exp(rho * A - 0.5 * rho**2 * V)
        S = S / S.mean(dim=1, keepdim=True)
        Vp = (1 - rho**2) * V
        out = torch.empty(len(tau), dtype=DT)
        for i, T in enumerate(mats):
            sel = np.where(tau == T)[0]
            K = torch.tensor(np.exp(k[sel]), dtype=DT)
            out[sel] = _black_undisc_torch(S[i, :, None], K[None, :], Vp[i, :, None], K >= 1.0).mean(dim=0)
        return out

    # ---- VIX: nested quadrature, differentiable
    def vix(self, xi0: ForwardVariance, T: float, strikes, n_grid: int = 1201, zmax: float = 10.0, n_gl: int = 16,
            fast_gh: bool = False):
        """VIX future and OTM option prices (index points) at expiry T. Returns (future, prices, is_call)."""
        ghx, ghw = (GH32_X, GH32_W) if fast_gh else (GH_X, GH_W)
        edges = np.unique(np.concatenate([[T, T + VIX_WINDOW], xi0.t[(xi0.t > T) & (xi0.t < T + VIX_WINDOW)]]))
        zq, w0 = _leggauss(n_gl)
        t_np = np.concatenate([a + 0.5 * (b - a) * (zq + 1.0) for a, b in zip(edges[:-1], edges[1:])])
        w_np = np.concatenate([0.5 * (b - a) * w0 for a, b in zip(edges[:-1], edges[1:])])
        t, w = torch.tensor(t_np, dtype=DT), torch.tensor(w_np, dtype=DT)
        ft, _ = self.table()
        g2 = torch.tensor(xi0(t_np), dtype=DT) / self.mean_f2(ft, self.x_var(t))
        u = t - T
        e, s = torch.exp(-self.kappa * u), torch.sqrt(self.x_var(u))
        zg = torch.linspace(-zmax, zmax, n_grid, dtype=DT)
        xT = torch.sqrt(self.x_var(torch.tensor(T, dtype=DT))) * zg
        arg = (xT[:, None, None] * e[None, :, None] + s[None, :, None] * ghx[None, None, :]) / self.s_ref
        ef2 = (self.interp(ft, arg) ** 2 * ghw).sum(-1)                # (n_grid, n_t)
        vix = 100.0 * torch.sqrt(((ef2 * (w * g2)).sum(-1) / VIX_WINDOW).clamp(min=1e-12))
        q = torch.exp(-0.5 * zg**2) / np.sqrt(2 * np.pi) * (zg[1] - zg[0])
        q = torch.cat([0.5 * q[:1], q[1:-1], 0.5 * q[-1:]])
        fut = (q * vix).sum()
        K = torch.tensor(np.asarray(strikes, float), dtype=DT)
        is_call = K >= fut.detach()
        pay = torch.where(is_call[:, None], (vix[None, :] - K[:, None]).clamp(min=0),
                          (K[:, None] - vix[None, :]).clamp(min=0))
        return fut, pay @ q, is_call

    # ---- market quotes
    def quotes(self, m: cm.MarketDay, n_paths: int, seed: int, steps_per_year: int = 1460,
               do_spx: bool = True, do_vix: bool = True, **vix_kw):
        """Model implied vols for the quotes of a MarketDay, plus VIX futures. Differentiable.
        A market that is switched off returns None (and costs nothing)."""
        spx_iv = vix_iv = futs = None
        if do_spx:
            kk = m.spx.k.to_numpy()
            p = self.spx_prices(m.xi0, m.spx.tau.to_numpy(), kk, n_paths, seed, steps_per_year)
            spx_iv = iv_layer(p, torch.ones((), dtype=DT), np.exp(kk), m.spx.tau.to_numpy(), kk >= 0)
        if do_vix:
            vix_iv = torch.empty(len(m.vix), dtype=DT)
            futs = []
            keys = m.vix.expiry_key.to_numpy()
            for row in m.vix_fut.itertuples():
                sel = np.where(keys == row.expiry_key)[0]
                K = m.vix.strike.to_numpy()[sel]
                fut, pr, is_call = self.vix(m.xi0, row.tau, K, **vix_kw)
                vix_iv[sel] = iv_layer(pr, fut, K, np.full(len(K), row.tau), is_call.numpy())
                futs.append(fut)
            futs = torch.stack(futs)
        return spx_iv, vix_iv, futs

    def residuals(self, m: cm.MarketDay, n_paths: int, seed: int, steps_per_year: int = 1460,
                  w_spx: float = 1.0, w_vix: float = 1.0, **vix_kw):
        """Same residuals as calibrate_mc.residuals: half-spread units, futures in 5-cent ticks.
        w_spx / w_vix weight the two markets (0 drops a market: single-market fits)."""
        spx_iv, vix_iv, fut = self.quotes(m, n_paths, seed, steps_per_year, w_spx > 0, w_vix > 0, **vix_kw)
        r = []
        if w_spx > 0:
            r.append(np.sqrt(w_spx) * (spx_iv - torch.tensor(m.spx.iv_mid.to_numpy()))
                     / torch.tensor(m.spx.half_spread.to_numpy()))
        if w_vix > 0:
            r.append(np.sqrt(w_vix) * (vix_iv - torch.tensor(m.vix.iv_mid.to_numpy()))
                     / torch.tensor(m.vix.half_spread.to_numpy()))
            r.append(np.sqrt(w_vix) * (fut - torch.tensor(m.vix_fut.F.to_numpy())) / cm.FUTURE_TICK)
        r = torch.cat(r)
        return torch.where(torch.isfinite(r), r, torch.full_like(r, 50.0)), (spx_iv, vix_iv, fut)


def iv_layer(price, F, K, T, is_call):
    """Black implied vol with exact value and exact gradient: bisection outside the graph,
    one Newton step inside. price: tensor (n,), F: scalar tensor, K/T/is_call: numpy."""
    K, T, is_call = np.asarray(K, float), np.asarray(T, float), np.asarray(is_call, bool)
    F0 = float(F.detach())
    iv0 = implied_vol(price.detach().numpy(), F0, K, T, is_call)
    ok = np.isfinite(iv0)
    ivs = np.where(ok, iv0, 0.5)
    _, vega = greeks(F0, K, T, ivs, is_call)
    Kt = torch.tensor(K, dtype=DT)
    model = _black_undisc_torch(F, Kt, torch.tensor(ivs**2 * T, dtype=DT), torch.tensor(is_call))
    iv = torch.tensor(ivs, dtype=DT) + (price - model) / torch.tensor(np.maximum(vega, 1e-12), dtype=DT)
    return torch.where(torch.tensor(ok), iv, torch.full_like(iv, float("nan")))


def evaluate(model: NeuralVol, m: cm.MarketDay, n_paths: int = 200_000, seed: int = 123, chunk: int = 25_000) -> dict:
    """Fit statistics with fresh paths, as calibrate_mc.fit_report (prices averaged over chunks)."""
    with torch.no_grad():
        tau, k = m.spx.tau.to_numpy(), m.spx.k.to_numpy()
        p = torch.stack([model.spx_prices(m.xi0, tau, k, chunk, seed + i) for i in range(n_paths // chunk)]).mean(0)
        spx_iv = implied_vol(p.numpy(), 1.0, np.exp(k), tau, k >= 0)
        vix_iv = np.empty(len(m.vix))
        fut = np.empty(len(m.vix_fut))
        keys = m.vix.expiry_key.to_numpy()
        for j, row in enumerate(m.vix_fut.itertuples()):
            sel = np.where(keys == row.expiry_key)[0]
            K = m.vix.strike.to_numpy()[sel]
            f, pr, is_call = model.vix(m.xi0, row.tau, K, n_grid=4001)
            fut[j] = float(f)
            vix_iv[sel] = implied_vol(pr.numpy(), fut[j], K, np.full(len(K), row.tau), is_call.numpy())
    e1 = (spx_iv - m.spx.iv_mid.to_numpy()) / m.spx.half_spread.to_numpy()
    e2 = (vix_iv - m.vix.iv_mid.to_numpy()) / m.vix.half_spread.to_numpy()
    e3 = (fut - m.vix_fut.F.to_numpy()) / cm.FUTURE_TICK
    r = np.concatenate([e1, e2, e3])
    half = lambda e: float(0.5 * np.sum(np.where(np.isfinite(e), e, 50.0) ** 2))  # noqa: E731
    return {
        "cost": half(r), "cost_spx": half(e1), "cost_vix": half(np.concatenate([e2, e3])),
        "spx_rmse_volpts": float(100 * np.sqrt(np.nanmean((spx_iv - m.spx.iv_mid.to_numpy()) ** 2))),
        "spx_inside_bidask_pct": float(100 * np.nanmean(np.abs(e1) <= 1)),
        "vix_rmse_volpts": float(100 * np.sqrt(np.nanmean((vix_iv - m.vix.iv_mid.to_numpy()) ** 2))),
        "vix_inside_bidask_pct": float(100 * np.nanmean(np.abs(e2) <= 1)),
        "vix_future_err": (fut - m.vix_fut.F.to_numpy()).round(3).tolist(),
        "spx_model_iv": spx_iv, "vix_model_iv": vix_iv, "vix_model_fut": fut,
    }


def train(model: NeuralVol, m: cm.MarketDay, steps: int = 400, n_paths: int = 8_192, lr: float = 1e-2,
          seed: int = 0, log_every: int = 50, verbose: bool = True, train_steps_per_year: int = 730,
          w_spx: float = 1.0, w_vix: float = 1.0, fast: bool = True, net_lr_scale: float = 0.3):
    """Adam on the calibration objective. Fresh paths every step (stochastic gradients, so the
    network cannot fit one path set's noise); the best state is chosen on a fixed validation set.
    Training uses 2 steps/day and a coarser VIX quadrature; validation and evaluation use the
    full-resolution pricer. fast=False trains on the full-resolution pricer too, so the
    training and validation objectives are the same function (up to Monte Carlo noise)."""
    params = [p for p in model.parameters() if p.requires_grad]
    net = [p for p in model.net.parameters() if p.requires_grad]
    rest = [p for p in params if all(p is not q for q in net)]
    # The network takes a smaller step: at the full rate its validation cost oscillated.
    opt = torch.optim.Adam([{"params": rest, "lr": lr}, {"params": net, "lr": net_lr_scale * lr}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * i / steps)))
    best, best_state, hist = np.inf, None, []
    w = dict(w_spx=w_spx, w_vix=w_vix)

    def val():
        with torch.no_grad():
            r, _ = model.residuals(m, 4 * n_paths, seed=10_000_019, **w)
        return float(0.5 * (r**2).sum())

    for it in range(steps + 1):
        if it % log_every == 0:
            v = val()
            hist.append((it, v))
            if v < best:
                best, best_state = v, {k_: t.detach().clone() for k_, t in model.state_dict().items()}
            if verbose:
                print(f"    step {it:4d}  val cost {v:9.1f}  rho {float(model.rho):+.3f} H {float(model.H):+.3f} "
                      f"eps 1/{1 / float(model.eps):.0f}", flush=True)
        if it == steps:
            break
        opt.zero_grad()
        r, _ = model.residuals(m, n_paths, seed=seed * 100_003 + it + 1,
                               steps_per_year=train_steps_per_year if fast else 1460, **w, **(FAST if fast else {}))
        loss = 0.5 * (r**2).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1e4)
        opt.step()
        sched.step()
    model.load_state_dict(best_state)
    return hist
