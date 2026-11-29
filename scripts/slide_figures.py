"""Two figures for the 3-slide showcase, drawn large enough to read on a slide.

    uv run python scripts/slide_figures.py

slides/fit_example.png  one SPX smile and one VIX smile on 15 March 2023, market against model
slides/six_years.png    fit error on all 381 dates, and the VIX futures error against the model-free gap
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from spxvix.data.config import CLEAN, ROOT  # noqa: E402
from spxvix.models import calibrate_mc as cm  # noqa: E402

OUT = ROOT / "slides"
B, O, INK, SOFT = "#2a78d6", "#eb6834", "#14213d", "#5b6676"
plt.rcParams.update({"font.size": 17, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True})


def fit_example(date="2023-03-15"):
    m = cm.load_market_day(CLEAN, date)
    theta = list(json.loads((ROOT / "reports" / "all_dates" / f"{date}.json").read_text())["theta"].values())
    rep = cm.fit_report(theta, m, n_paths=100_000)
    spx = m.spx.assign(model=rep["spx_model_iv"])
    vix = m.vix.assign(model=rep["vix_model_iv"])
    ks = spx.groupby("expiry_key").tau.first().sort_values()
    s = spx[spx.expiry_key == ks.index[1]].sort_values("k")             # the ~30-day SPX expiry
    v = vix[vix.expiry_key == m.vix_fut.expiry_key.iloc[0]].sort_values("strike")
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.3))
    for a, g, x, title in ((ax[0], s, "k", f"SPX options, {s.tau.iloc[0] * 365:.0f} days"),
                           (ax[1], v, "strike", f"VIX options, {v.tau.iloc[0] * 365:.0f} days")):
        a.errorbar(g[x], 100 * g.iv_mid, yerr=100 * g.half_spread, fmt="o", ms=5, color=B, elinewidth=1.2, label="market")
        a.plot(g[x], 100 * g.model, color=O, lw=3, label="model")
        a.set_title(title, fontsize=18, color=INK, loc="left")
    ax[0].set_xlabel("log-strike")
    ax[1].set_xlabel("VIX strike")
    ax[0].set_ylabel("implied volatility (%)")
    ax[0].legend(frameon=False, fontsize=16, loc="upper right")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "fit_example.png", dpi=200)
    plt.close(fig)


def six_years():
    df = pd.read_csv(ROOT / "reports" / "all_dates" / "summary.csv", parse_dates=["date"])
    with plt.rc_context({"font.size": 22}):                 # shown about 720 px wide on the slide
        fig, ax = plt.subplots(2, 1, figsize=(9.0, 6.5), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
        ax[0].semilogy(df.date, df.vix_rmse, ".", ms=7, color=O, label="VIX options")
        ax[0].semilogy(df.date, df.spx_rmse, ".", ms=7, color=B, label="SPX options")
        ax[0].yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
        ax[0].yaxis.set_minor_locator(NullLocator())
        ax[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax[0].set_ylim(0.25, 110)
        ax[0].set_ylabel("fit error (vol pts)")
        ax[0].legend(frameon=False, fontsize=20, ncol=2, loc="upper right", markerscale=2.5, handletextpad=0.1, columnspacing=1.0)
        ax[1].axhline(0, color=SOFT, lw=1)
        ax[1].plot(df.date, df.consistency_gap, ".", ms=7, color=B, label="gap between the markets")
        ax[1].plot(df.date, df.fut_mean_err, ".", ms=7, color=O, label="model’s VIX futures error")
        ax[1].set_ylim(-4.6, 1.5)
        ax[1].set_yticks([-3, -2, -1, 0, 1])
        ax[1].set_ylabel("vol points")
        ax[1].legend(frameon=False, fontsize=20, loc="lower right", markerscale=2.5, handletextpad=0.1, labelspacing=0.2)
        for a in ax:
            a.grid(alpha=0.25, lw=0.6)
        ax[1].xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
        ax[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        fig.tight_layout(h_pad=1.0)
        fig.savefig(OUT / "six_years.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    import sys

    OUT.mkdir(exist_ok=True)
    six_years()
    if "--quick" not in sys.argv:          # the fit example re-prices by Monte Carlo (about half a minute)
        fit_example()
