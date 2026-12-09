"""Paths, market conventions and cleaning thresholds. Every magic number lives here."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RAW = DATA / "raw"
CLEAN = DATA / "clean"
QA = DATA / "qa"

# --- Clock (US/Eastern hours) -------------------------------------------------
# OptionMetrics best bid/offer are end-of-day quotes (last NBBO before 16:00 ET).
QUOTE_HOUR_ET = 16.0
# AM-settled (SPX monthlies, VIX): settles on the opening print (SOQ) ~09:30 ET.
AM_SETTLE_HOUR_ET = 9.5
# PM-settled (SPXW weeklies/EOM): settles on the 16:00 ET close.
PM_SETTLE_HOUR_ET = 16.0
DAYS_PER_YEAR = 365.0  # ACT/365 calendar time

# Fallback security ids; the pull verifies these against optionm.secnmd.
KNOWN_SECIDS = {"SPX": 108105, "VIX": 117801}


@dataclass(frozen=True)
class UnderlyingSpec:
    name: str
    max_days: int            # pull: maximum calendar days to expiry
    min_days: int            # clean: drop expiries closer than this
    max_rel_spread: float    # clean: drop if (ask - bid) / mid exceeds this
    min_abs_delta: float     # clean: drop far wings, |Black forward delta| below this
    allow_box_rate: bool     # forwards: allow DF from parity regression


SPECS = {
    "SPX": UnderlyingSpec("SPX", max_days=730, min_days=5, max_rel_spread=1.0,
                          min_abs_delta=0.005, allow_box_rate=True),
    # VIX options are priced off the same-expiry VIX future; short-dated, so the
    # zero curve DF is ample and the box regression adds only noise.
    "VIX": UnderlyingSpec("VIX", max_days=250, min_days=5, max_rel_spread=1.0,
                          min_abs_delta=0.005, allow_box_rate=False),
}

# Window over which daily (not weekly) dates are pulled by default: the COVID
# stress regime used for the transfer-learning experiment.
DEFAULT_DENSE_WINDOWS = (("2020-02-18", "2020-04-30"),)
