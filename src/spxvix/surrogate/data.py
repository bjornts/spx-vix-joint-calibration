"""Training data for the surrogate: (theta, xi_0) -> SPX implied-vol grid.

* theta ~ uniform on the calibrator's box (calibrate_mc.LOWER/UPPER), so the
  surrogate is never asked to extrapolate during calibration.
* xi_0 ~ a real market curve (all cleaned dates, projected on the knots) times a
  random level factor and smooth random shape noise, so inputs look like markets.
* Labels from the batched MC pricer (GPU float32 paths, float64 payoffs).

    uv run python -m spxvix.surrogate.data --n 30000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.black import implied_vol
from ..data.config import CLEAN, DATA
from ..models.batched import price_grid_batch
from ..models.calibrate_mc import LOWER, UPPER
from ..models.forward_variance import market_forward_variance
from . import grid as G

OUT = DATA / "surrogate"


def market_xi_bank(clean_dir: Path = CLEAN) -> np.ndarray:
    """Projected xi_0 for every cleaned date, (n_dates, nk). Cached."""
    path = OUT / "xi_bank.npy"
    if path.exists():
        return np.load(path)
    strip = pd.read_parquet(clean_dir / "spx_strip.parquet")
    fwd = pd.read_parquet(clean_dir / "spx_forwards.parquet")
    flags = pd.read_parquet(clean_dir / "date_flags.parquet")
    bad = set(flags.loc[flags.any_flag, "date"])
    bank = []
    for d in sorted(fwd.date.unique()):
        if d in bad:
            continue
        try:
            fv = market_forward_variance(strip[strip.date == d], fwd[fwd.date == d], d)
        except ValueError:
            continue
        bank.append(G.project_xi(fv))
    bank = np.array(bank)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(path, bank)
    return bank


def sample_inputs(n: int, rng: np.random.Generator, bank: np.ndarray):
    theta = LOWER + (UPPER - LOWER) * rng.random((n, len(LOWER)))
    base = bank[rng.integers(0, len(bank), n)]
    level = np.exp(rng.normal(0.0, 0.35, (n, 1)))                    # vol level x e^(N(0, .175))
    tilt = np.exp(rng.normal(0.0, 0.25, (n, 1)) * np.linspace(-1, 1, G.N_XI)[None, :])
    noise = np.exp(np.cumsum(rng.normal(0.0, 0.05, (n, G.N_XI)), axis=1))  # smooth wiggle
    xi = np.clip(base * level * tilt * noise, 0.04**2, 1.5**2)
    return theta, xi


def theta_cols(theta: np.ndarray):
    rho, H, leps, la0, la3, la5 = theta.T
    alpha = np.stack([np.exp(la0), np.ones_like(la0), np.exp(la3), np.exp(la5)], axis=1)
    return rho, H, np.exp(leps), alpha


def label(theta: np.ndarray, xi: np.ndarray, n_paths: int, seed: int, device: str):
    rho, H, eps, alpha = theta_cols(theta)
    ks = G.log_strike_grid(xi)
    dtype = torch.float32 if device == "mps" else torch.float64
    price, se, ferr = price_grid_batch(rho, H, eps, alpha, G.XI_KNOTS, xi, G.TAUS, ks,
                                       n_paths=n_paths, steps_per_year=G.STEPS_PER_YEAR,
                                       seed=seed, device=device, dtype=dtype)
    T = G.TAUS[None, :, None] * np.ones_like(ks)
    K = np.exp(ks)
    iv = implied_vol(price, 1.0, K, T, K >= 1.0)
    from ..data.black import greeks

    _, vega = greeks(1.0, K, T, iv, K >= 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        iv_se = se / vega
    return iv, iv_se, ferr


def generate(n: int, out: Path, batch: int = 128, n_paths: int = 8192, seed: int = 0,
             device: str | None = None) -> None:
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    bank = market_xi_bank()
    print(f"xi bank: {len(bank)} market curves; device {device}", flush=True)
    parts = sorted(out.parent.glob(out.stem + "_part*.npz"))
    done = sum(np.load(p)["theta"].shape[0] for p in parts)
    for _ in range(done // batch):          # keep the RNG stream aligned on resume
        sample_inputs(batch, rng, bank)
    t0 = time.time()
    i = done // batch
    while done < n:
        theta, xi = sample_inputs(batch, rng, bank)
        iv, iv_se, ferr = label(theta, xi, n_paths, seed=seed * 100_003 + i, device=device)
        np.savez(out.parent / f"{out.stem}_part{i:04d}.npz", theta=theta, xi=xi, iv=iv, iv_se=iv_se, ferr=ferr)
        done += batch
        i += 1
        el = time.time() - t0
        print(f"{done}/{n} surfaces  {el:.0f}s  NaN {np.isnan(iv).mean():.3f}", flush=True)
    merge(out)


def merge(out: Path) -> None:
    parts = sorted(out.parent.glob(out.stem + "_part*.npz"))
    arrs = [np.load(p) for p in parts]
    np.savez(out, **{k: np.concatenate([a[k] for a in arrs]) for k in arrs[0].files})
    print(f"merged {len(parts)} parts -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--paths", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="train")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    generate(a.n, OUT / f"{a.name}.npz", a.batch, a.paths, a.seed, a.device)


if __name__ == "__main__":
    main()
