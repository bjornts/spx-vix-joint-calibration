"""Export the three-slide showcase to slides/showcase.pdf (needs Google Chrome for printing).

    uv run python scripts/export_slides.py

The deck's source is slides/deck/project: deck.css plus one HTML file per slide, in the format of
the editable deck. Images there are referenced by the deck's asset ids; this script maps each id
back to the local file it was uploaded from, assembles one page and prints it at 1920 x 1080.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "slides"
DECK = SLIDES / "deck" / "project"
ORDER = ("problem", "method", "results")
ASSETS = {
    "e57bc00f821456f39ac7c1ca85d501a9": "fit_example.png",
    "4784f13013036e52bbf2d135449d91e7": "six_years.png",
    "b453675b0896821d71d5081336ce33c9": "eq/model.png",
    "f8a3425a57da98e676f1908f94d615af": "eq/factor.png",
    "3bad92d87c2ce46b80759dc12a861fc5": "eq/link.png",
    "0838cf68b246af9176239fb4f977c4fa": "eq/inverse.png",
    "015a4f36fd30dfbdfd1c90da77f38427": "eq/operator.png",
    "ccdcef3d52c9e04792548100a88d983d": "eq/loss.png",
    "961c5bbf9538413c8174d1cb0cdf786a": "eq/posterior.png",
    "5b4106b009026e55905e219f64eaf9b2": "eq/neural_sde.png",
    "4b2071f321c92b1257ac674b4d9ff254": "eq/gap.png",
}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700'
         '&family=Inter:wght@400;600&display=swap">')
BASE = """@page { size: 1920px 1080px; margin: 0 } * { margin: 0 } html, body { width: 1920px }
body { font: 32px/1.2 sans-serif; -webkit-print-color-adjust: exact; print-color-adjust: exact }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important;
  box-sizing: border-box !important; position: relative; break-after: page }
aside { display: none !important }
h2 { font-size: 64px; font-weight: 600 } h3 { font-size: 44px; font-weight: 600 }
p, h2, h3 { overflow-wrap: break-word; text-wrap: pretty }"""

if __name__ == "__main__":
    html = "".join((DECK / "slides" / f"{s}.html").read_text() for s in ORDER)
    for blob, local in ASSETS.items():
        html = html.replace(f"/_blob/{blob}", (SLIDES / local).as_uri())
    assert "/_blob/" not in html, "an image on the slides has no local file in ASSETS"
    page = f"<!doctype html><meta charset='utf-8'>{FONTS}<style>{BASE}</style><style>{(DECK / 'deck.css').read_text()}</style><body>{html}</body>"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "showcase.html"
        src.write_text(page)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
                        f"--print-to-pdf={SLIDES / 'showcase.pdf'}", src.as_uri()], check=True, capture_output=True)
    print("wrote slides/showcase.pdf")
