"""Train the grid MLP and the DeepONet on the same data and compare them.

    uv run python -m spxvix.surrogate.train

Loss: MC labels are noisy with known standard errors, so the loss is the
Gaussian log-likelihood up to constants: squared IV error divided by
(label stderr^2 + floor^2), masked for NaN labels and for samples whose raw MC
forward error flags an unreliable discretisation.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from ..data.config import DATA
from . import grid as G
from .nets import DeepONet, GridMLP, InputScaler

OUT = DATA / "surrogate"
FERR_MAX = 0.02          # drop labels whose raw forward error exceeds 2%
SE_FLOOR = 0.002         # 0.2 vol pts: don't over-trust the tightest labels
MAX_SE = 0.03            # labels noisier than 3 vol pts carry no information
LR = {"grid_mlp": 2e-3, "deeponet": 7e-4}   # DeepONet diverged at 2e-3 (epoch ~75)


def load(name: str):
    d = np.load(OUT / f"{name}.npz")
    theta, xi, iv, se, ferr = d["theta"], d["xi"], d["iv"], d["iv_se"], d["ferr"]
    keep = np.abs(ferr).max(axis=1) <= FERR_MAX
    mask = np.isfinite(iv) & np.isfinite(se) & (se < MAX_SE) & keep[:, None, None]
    return dict(theta=theta, xi=xi, iv=np.nan_to_num(iv, nan=0.2), se=np.nan_to_num(se, nan=1.0),
                mask=mask, dropped_ferr=float(1 - keep.mean()))


def to_t(d, device):
    return {k: torch.tensor(v, dtype=torch.float32, device=device) if isinstance(v, np.ndarray) else v
            for k, v in d.items()}


def predict_grid(model, theta, xi):
    return model(theta, xi) if model.kind == "grid_mlp" else model.on_grid(theta, xi)


def loss_fn(model, b):
    # Clamp log-vol before exp: one bad step at peak LR otherwise overflows (it did).
    pred = torch.exp(predict_grid(model, b["theta"], b["xi"]).clamp(np.log(1e-3), np.log(10.0)))
    w = b["mask"] / (b["se"] ** 2 + SE_FLOOR**2)
    return (w * (pred - b["iv"]) ** 2).sum() / b["mask"].sum()


def metrics(model, d) -> dict:
    with torch.no_grad():
        pred = torch.exp(predict_grid(model, d["theta"], d["xi"])).cpu().numpy()
    iv, se, m = (d[k].cpu().numpy() for k in ("iv", "se", "mask"))
    err = np.where(m, pred - iv, np.nan)
    rmse = float(np.sqrt(np.nanmean(err**2)))
    noise = float(np.sqrt(np.nanmean(np.where(m, se**2, np.nan))))
    return {
        "rmse_volpts": 100 * rmse,
        "label_noise_volpts": 100 * noise,
        "excess_rmse_volpts": 100 * float(np.sqrt(max(rmse**2 - noise**2, 0.0))),
        "p99_abs_err_volpts": 100 * float(np.nanpercentile(np.abs(err), 99)),
        "within_2se_pct": 100 * float(np.nanmean(np.abs(err) <= 2 * np.sqrt(se**2 + SE_FLOOR**2))),
        "rmse_by_z_volpts": (100 * np.sqrt(np.nanmean(err**2, axis=(0, 1)))).round(2).tolist(),
        "rmse_by_tau_volpts": (100 * np.sqrt(np.nanmean(err**2, axis=(0, 2)))).round(2).tolist(),
    }


def train(model, tr, va, epochs=300, bs=512, lr=2e-3, device="cpu", log_every=25):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(tr["theta"]) + bs - 1) // bs))
    n = len(tr["theta"])
    best, best_state = np.inf, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            b = {k: v[idx] for k, v in tr.items() if isinstance(v, torch.Tensor)}
            opt.zero_grad()
            loss = loss_fn(model, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_fn(model, {k: v for k, v in va.items() if isinstance(v, torch.Tensor)}))
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"  [{model.kind}] epoch {ep:4d}  train {float(loss):.3f}  val {vl:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    model.load_state_dict(best_state)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = a.device
    tr_np, te_np = load("train"), load("test")
    print(f"train {len(tr_np['theta'])} surfaces (dropped {100 * tr_np['dropped_ferr']:.1f}% for forward error), "
          f"test {len(te_np['theta'])}")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(tr_np["theta"]))
    n_va = len(idx) // 10
    split = lambda d, ii: {k: (v[ii] if isinstance(v, np.ndarray) else v) for k, v in d.items()}  # noqa: E731
    tr, va, te = (to_t(split(tr_np, idx[n_va:]), dev), to_t(split(tr_np, idx[:n_va]), dev), to_t(te_np, dev))
    lx = np.log(tr_np["xi"])
    report = {}
    for cls in (GridMLP, DeepONet):
        scaler = InputScaler(lx.mean(0), lx.std(0))
        model = cls(scaler).to(dev)
        n_par = sum(p.numel() for p in model.parameters())
        print(f"{cls.kind}: {n_par:,} parameters")
        t0 = time.time()
        train(model, tr, va, epochs=a.epochs, device=dev, lr=LR[cls.kind])
        secs = time.time() - t0
        m = metrics(model, te)
        with torch.no_grad():  # inference latency for one surface
            th, x = te["theta"][:1], te["xi"][:1]
            t1 = time.perf_counter()
            for _ in range(200):
                predict_grid(model, th, x)
            lat = (time.perf_counter() - t1) / 200
        m |= {"train_seconds": secs, "parameters": n_par, "latency_ms_per_surface": 1e3 * lat}
        report[cls.kind] = m
        torch.save({"kind": cls.kind, "state": model.state_dict(), "logxi_mean": lx.mean(0), "logxi_std": lx.std(0)},
                   OUT / f"{cls.kind}.pt")
        print(json.dumps({k: v for k, v in m.items() if not k.startswith("rmse_by")}, indent=1))
    (OUT / "train_report.json").write_text(json.dumps(report, indent=2))


def load_model(kind: str, device="cpu"):
    ck = torch.load(OUT / f"{kind}.pt", map_location=device, weights_only=False)
    cls = GridMLP if kind == "grid_mlp" else DeepONet
    model = cls(InputScaler(ck["logxi_mean"], ck["logxi_std"]))
    model.load_state_dict(ck["state"])
    return model.eval().to(device)


if __name__ == "__main__":
    main()
