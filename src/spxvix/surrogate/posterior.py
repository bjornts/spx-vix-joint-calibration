"""Bayesian uncertainty for the joint calibration: how sure are we of theta, and of the smiles?

The likelihood is built on the calibration residuals r_i = (model_i - mid_i) / half_spread_i,
in three blocks b: SPX vols, VIX vols, VIX futures. The model is misspecified (it cannot fit
both markets inside bid-ask), so "noise = half the spread" would be a lie and would give
absurdly tight posteriors. Instead each block gets an unknown error scale s_b:

    r_i ~ N(0, s_b^2),   p(s_b) ∝ 1/s_b   (Jeffreys)

and s_b integrates out analytically:

    p(theta | data) ∝ prior(theta) * prod_b SSR_b(theta)^(-n_b / 2).

Misfit is smooth in strike, so neighbouring residuals are correlated and n_b quotes carry
fewer than n_b independent pieces of information. We estimate the lag-1 autocorrelation phi_b
of the MAP residuals along strike within each expiry and use the AR(1) effective sample size

    n_eff_b = n_b (1 - phi_b) / (1 + phi_b)

in place of n_b ("adjusted"; "naive" keeps n_b). Prior: uniform on the calibration box,
i.e. uniform in rho and H, log-uniform in eps and the alphas.

Sampler: affine-invariant ensemble (Goodman & Weare 2010 stretch move), gradient-free,
because the VIX leg is numpy quadrature. Each evaluation costs ~3 ms with the surrogate,
so 20k evaluations take about a minute; with direct MC this would take days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..models import calibrate_mc as cm

BLOCKS = ("spx", "vix", "fut")


@dataclass
class Chain:
    samples: np.ndarray        # (n_kept, D) flattened over walkers
    log_prob: np.ndarray       # (n_kept,)
    acceptance: float
    tau_int: np.ndarray        # integrated autocorrelation time per parameter, in steps
    n_eff_samples: float       # walkers * kept_steps / max(tau_int)


class Posterior:
    def __init__(self, obj, theta_map, adjust: bool = True, lower=cm.LOWER, upper=cm.UPPER):
        self.obj, self.lower, self.upper = obj, np.asarray(lower), np.asarray(upper)
        n_s, n_v, n_f = len(obj.spx_mid), len(obj.vix_mid), len(obj.fut_mkt)
        self.sl = {"spx": slice(0, n_s), "vix": slice(n_s, n_s + n_v), "fut": slice(n_s + n_v, n_s + n_v + n_f)}
        self.keep = {"spx": obj.in_domain, "vix": np.ones(n_v, bool), "fut": np.ones(n_f, bool)}
        self.n = {b: int(self.keep[b].sum()) for b in BLOCKS}
        r = self.blocks(obj.residuals(theta_map))
        self.phi = {"spx": lag1_corr(r["spx"], obj.m.spx.expiry_key.to_numpy()[obj.in_domain],
                                     obj.m.spx.k.to_numpy()[obj.in_domain]),
                    "vix": lag1_corr(r["vix"], obj.m.vix.expiry_key.to_numpy(), obj.m.vix.strike.to_numpy()),
                    "fut": 0.0}
        self.adjust = adjust
        self.n_eff = {b: (self.n[b] * (1 - self.phi[b]) / (1 + self.phi[b]) if adjust else float(self.n[b]))
                      for b in BLOCKS}

    def blocks(self, r) -> dict:
        return {b: r[self.sl[b]][self.keep[b]] for b in BLOCKS}

    def log_prob(self, theta) -> float:
        theta = np.asarray(theta, float)
        if np.any(theta < self.lower) or np.any(theta > self.upper):
            return -np.inf
        r = self.blocks(self.obj.residuals(theta))
        return float(sum(-0.5 * self.n_eff[b] * np.log(np.sum(r[b] ** 2) + 1e-300) for b in BLOCKS))

    def scale_draw(self, theta, rng) -> dict:
        """Draw s_b from p(s_b | theta, data): s_b^2 = SSR_b / chi^2_{n_eff_b}."""
        r = self.blocks(self.obj.residuals(theta))
        return {b: float(np.sqrt(np.sum(r[b] ** 2) / rng.chisquare(self.n_eff[b]))) for b in BLOCKS}

    def laplace_cov(self, theta_map, jac=None, h: float = 1e-3) -> np.ndarray:
        """Gauss-Newton Laplace approximation: H = sum_b n_eff_b / SSR_b * J_b^T J_b."""
        if jac is None:
            r0 = self.obj.residuals(theta_map)
            jac = np.empty((len(r0), len(theta_map)))
            for j in range(len(theta_map)):
                t = np.array(theta_map, float)
                t[j] += h
                jac[:, j] = (self.obj.residuals(t) - r0) / h
        r = self.blocks(self.obj.residuals(theta_map))
        H = np.zeros((jac.shape[1],) * 2)
        for b in BLOCKS:
            Jb = jac[self.sl[b]][self.keep[b]]
            H += self.n_eff[b] / np.sum(r[b] ** 2) * Jb.T @ Jb
        return np.linalg.pinv(H)


def lag1_corr(r, group, order) -> float:
    """Pooled lag-1 autocorrelation of residuals sorted by strike within each expiry,
    not demeaned: a constant bias is correlation too. Clipped to [0, 0.95]."""
    num = den = 0.0
    for g in np.unique(group):
        sel = group == g
        x = r[sel][np.argsort(order[sel])]
        num += float(np.sum(x[1:] * x[:-1]))
        den += float(np.sum(x**2))
    return float(np.clip(num / den if den > 0 else 0.0, 0.0, 0.95))


def ensemble_sample(log_prob, p0, n_steps: int, burn: int, a: float = 2.0, seed: int = 0) -> Chain:
    """Goodman-Weare stretch move, red/blue split. p0: (W, D) initial walkers."""
    rng = np.random.default_rng(seed)
    x = np.array(p0, float)
    W, D = x.shape
    lp = np.array([log_prob(xi) for xi in x])
    chain = np.empty((n_steps, W, D))
    lps = np.empty((n_steps, W))
    acc = 0
    halves = (np.arange(W // 2), np.arange(W // 2, W))
    for t in range(n_steps):
        for S, C in (halves, halves[::-1]):
            z = ((a - 1) * rng.random(len(S)) + 1) ** 2 / a
            partner = x[C[rng.integers(len(C), size=len(S))]]
            y = partner + z[:, None] * (x[S] - partner)
            lpy = np.array([log_prob(yi) for yi in y])
            ok = np.log(rng.random(len(S))) < (D - 1) * np.log(z) + lpy - lp[S]
            x[S[ok]], lp[S[ok]] = y[ok], lpy[ok]
            acc += int(ok.sum())
        chain[t], lps[t] = x, lp
    kept = chain[burn:]
    tau = np.array([autocorr_time(kept[:, :, d]) for d in range(D)])
    return Chain(kept.reshape(-1, D), lps[burn:].ravel(), acc / (n_steps * W), tau,
                 float(kept.shape[0] * W / tau.max()))


def autocorr_time(x, c: float = 5.0) -> float:
    """Integrated autocorrelation time of a (steps, walkers) chain, averaged over walkers
    (Sokal's adaptive window, as in emcee)."""
    n = x.shape[0]
    f = np.fft.rfft(x - x.mean(axis=0), n=2 * n, axis=0)
    acf = np.fft.irfft(f * np.conj(f), axis=0)[:n].mean(axis=1)
    acf /= acf[0]
    taus = 2.0 * np.cumsum(acf) - 1.0
    m = np.arange(n) < c * taus
    w = int(np.argmin(m)) if not m.all() else n - 1
    return float(taus[w])


def init_walkers(theta_map, cov, n_walkers: int, lower, upper, seed: int = 0, shrink: float = 0.3):
    """Walkers in a shrunken Laplace ellipse around the MAP, clipped inside the box."""
    rng = np.random.default_rng(seed)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-10, None))
    span = upper - lower
    sd = np.minimum(sd, 0.05 * span)          # a degenerate direction must not throw walkers out
    z = rng.standard_normal((n_walkers, len(theta_map)))
    p = theta_map + shrink * z * sd
    eps = 1e-6 * span
    return np.clip(p, lower + eps, upper - eps)
