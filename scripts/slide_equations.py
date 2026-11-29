"""Typeset the equations on the slides as transparent PNGs (needs pdflatex and pdftocairo).

    uv run python scripts/slide_equations.py

Writes slides/eq/<name>.png and prints each image's pixel size. "ink" equations are for the
light slides, "paper" equations for the dark one.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides" / "eq"
INK, PAPER = "14213D", "F4F1EA"

EQUATIONS = {
    # slide 1: problem setting
    "model": (INK, r"\frac{dS_t}{S_t}=\sigma_t\big(\rho\,dW_t+\sqrt{1-\rho^2}\,dW_t^{\perp}\big),\qquad \sigma_t=g_0(t)\,p(X_t)"),
    "factor": (INK, r"p(x)=\alpha_0+x+\alpha_3x^3+\alpha_5x^5,\qquad dX_t=-\kappa X_t\,dt+\nu\,dW_t"),
    "link": (INK, r"\mathrm{VIX}_T^2=\mathbb{E}_T\Big[\frac1\Delta\int_T^{T+\Delta}\!\sigma_t^2\,dt\Big]"
                  r"\ \ \Longrightarrow\ \ \mathbb{E}\big[\mathrm{VIX}_T^2\big]=\frac1\Delta\int_T^{T+\Delta}\!\xi_0(t)\,dt"),
    "inverse": (INK, r"\theta^\star=\arg\min_\theta\ J(\theta),\qquad J(\theta)=\frac12\sum_i\Big(\frac{\sigma_i^{\mathrm{model}}(\theta)-\sigma_i^{\mathrm{mkt}}}{h_i}\Big)^{2}"),
    # slide 2: method
    "operator": (PAPER, r"\mathcal G_\phi:\ (\theta,\ \xi_0)\ \longmapsto\ \sigma_{BS}(\tau,z),\qquad z=k\Big/\sqrt{\textstyle\int_0^\tau\xi_0}"),
    "loss": (PAPER, r"\mathcal L(\phi)=\sum_n m_n\,\frac{\big(\hat\sigma_n-\sigma_n\big)^2}{s_n^2+s_0^2}"),
    "posterior": (PAPER, r"p(\theta\mid\text{quotes})\ \propto\ \prod_{b\,\in\,\{\mathrm{SPX},\,\mathrm{VIX},\,\mathrm{futures}\}}\Big(\sum_{i\in b}r_i(\theta)^2\Big)^{-n_b/2}"),
    "neural_sde": (PAPER, r"\sigma_t=g_0(t)\,\big[\,p(X_t)+\mathcal N_\phi(X_t)\,\big],\qquad "
                          r"P=\mathbb E\Big[C_{BS}\big(e^{\rho A_T-\frac{1}{2}\rho^2V_T},\,K,\,(1-\rho^2)V_T\big)\Big]"),
    # slide 3: results
    "gap": (INK, r"\underbrace{\frac1\Delta\int_T^{T+\Delta}\!\xi_0(t)\,dt}_{\text{from SPX options: the model's input}}"
                 r"\ \ \overset{?}{=}\ \ \underbrace{F_T^2+2\int_0^{F_T}\!P(K)\,dK+2\int_{F_T}^{\infty}\!C(K)\,dK}_{\text{from VIX futures and options}}"),
}

TEMPLATE = r"""\documentclass[border=2pt]{standalone}
\usepackage{amsmath,amssymb,xcolor}
\begin{document}\color[HTML]{%s}$\displaystyle %s$\end{document}
"""

if __name__ == "__main__":
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, (colour, tex) in EQUATIONS.items():
            (Path(tmp) / f"{name}.tex").write_text(TEMPLATE % (colour, tex))
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=tmp,
                           check=True, capture_output=True)
            subprocess.run(["pdftocairo", "-png", "-transp", "-r", "300", "-singlefile", f"{name}.pdf", str(OUT / name)],
                           cwd=tmp, check=True, capture_output=True)
            w, h = Image.open(OUT / f"{name}.png").size
            print(f"{name:12s} {w:5d} x {h:4d}")
