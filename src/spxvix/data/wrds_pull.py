"""Pull SPX and VIX option data from OptionMetrics IvyDB US on WRDS.

Design choices:
* Server-side filtering (secid, date list, maturity, best_offer > 0): only what
  we need crosses the wire.
* Incremental: raw files are per underlying per year; re-runs only fetch dates
  not already on disk.
* Schema-adaptive: we request a wish-list of columns and keep those that exist,
  so different OptionMetrics vintages work unchanged.
"""

from __future__ import annotations

import os
import re
from decimal import Decimal
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from .config import KNOWN_SECIDS, RAW, SPECS

WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"
LIB = "optionm"

OPTION_COLS = [
    "secid", "date", "symbol", "exdate", "last_date", "cp_flag", "strike_price",
    "best_bid", "best_offer", "volume", "open_interest", "impl_volatility",
    "delta", "vega", "optionid", "am_settlement", "ss_flag", "exercise_style",
    "expiry_indicator", "forward_price",
]
FWD_COLS = ["secid", "date", "expiration", "amsettlement", "forwardprice"]
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def wrds_username() -> str:
    """WRDS_USERNAME env var, else the user field of the WRDS line in ~/.pgpass."""
    if u := os.environ.get("WRDS_USERNAME"):
        return u
    pg = Path.home() / ".pgpass"
    if pg.exists():
        for line in pg.read_text().splitlines():
            parts = line.split(":")
            if len(parts) >= 5 and parts[0] == WRDS_HOST:
                return parts[3]
    raise RuntimeError("No WRDS login found. Run the one-time login in the README first.")


def _sql(db, query: str, date_cols=()) -> pd.DataFrame:
    """Run a query via SQLAlchemy directly.

    wrds.Connection.raw_sql goes through pandas.read_sql, which in pandas >= 2.2
    no longer accepts the SQLAlchemy 1.4 connection that `wrds` pins.
    """
    from sqlalchemy import text

    res = db.connection.execute(text(query))
    df = pd.DataFrame(res.fetchall(), columns=list(res.keys()))
    for c in df.columns:
        if c in date_cols:
            df[c] = pd.to_datetime(df[c])
        elif df[c].dtype == object:
            nn = df[c].dropna()
            if len(nn) and isinstance(nn.iloc[0], Decimal):
                df[c] = df[c].astype(float)
    return df


def connect():
    import wrds

    return wrds.Connection(wrds_username=wrds_username())


def _date_list_sql(dates: Iterable[pd.Timestamp]) -> str:
    out = []
    for d in dates:
        s = pd.Timestamp(d).strftime("%Y-%m-%d")
        assert _DATE_RE.match(s)
        out.append(f"'{s}'")
    return ",".join(out)


def _existing_cols(db, table: str, wanted: list[str]) -> list[str]:
    have = set(db.describe_table(LIB, table)["name"].str.lower())
    return [c for c in wanted if c in have]


def tables(db) -> list[str]:
    return db.list_tables(library=LIB)


def option_years(db) -> list[int]:
    return sorted(int(m.group(1)) for t in tables(db) if (m := re.fullmatch(r"opprcd(\d{4})", t)))


def resolve_secids(db) -> dict[str, int]:
    """Verify SPX/VIX secids against the name history; fall back to known ids."""
    q = (f"select distinct secid, ticker, issuer from {LIB}.secnmd "
         "where ticker in ('SPX', 'VIX') order by ticker, secid")
    names = _sql(db, q)
    out = {}
    for tkr, known in KNOWN_SECIDS.items():
        cands = names[names.ticker == tkr]
        idx = cands[cands.issuer.str.contains("INDEX|VOLATILITY|S&P", case=False, na=False)]
        ids = set((idx if len(idx) else cands).secid.astype(int))
        out[tkr] = known if known in ids or not ids else min(ids)
    return out


def trading_dates(db, secid: int, start: str, end: str) -> pd.DatetimeIndex:
    """Dates with an SPX close in OptionMetrics, across year tables."""
    yrs = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    have = set(tables(db))
    frames = []
    for y in yrs:
        t = f"secprd{y}"
        if t not in have:
            continue
        frames.append(_sql(db, 
            f"select date from {LIB}.{t} where secid = {int(secid)} "
            f"and date between '{start}' and '{end}'", date_cols=["date"]))
    if not frames:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(sorted(pd.concat(frames).date.unique()))


def sample_dates(all_dates: pd.DatetimeIndex, freq: str = "weekly", dense_windows=(),
                 start: str | None = None, end: str | None = None) -> pd.DatetimeIndex:
    """Weekly = the first trading day of each week on or after Wednesday
    (VIX expiry weekday) within [start, end], plus every trading day inside the
    dense windows (which may lie outside [start, end])."""
    full = pd.Series(all_dates, index=all_dates)
    s = full[start:end]
    if freq == "daily":
        picked = s
    else:
        wk = s[s.dt.day_of_week >= 2].groupby(s.dt.to_period("W-SUN")).first()
        picked = pd.Series(wk.values, index=wk.values)
    for a, b in dense_windows:
        picked = pd.concat([picked, full[a:b]])
    return pd.DatetimeIndex(sorted(set(picked.values)))


def _incremental(path: Path, dates: pd.DatetimeIndex, fetch) -> pd.DataFrame:
    old = pd.read_parquet(path) if path.exists() else None
    have = set(pd.to_datetime(old.date).unique()) if old is not None else set()
    missing = [d for d in dates if d not in have]
    if not missing:
        return old
    new = fetch(missing)
    df = new if old is None else pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def pull_options(db, name: str, secid: int, dates: pd.DatetimeIndex, chunk: int = 20) -> None:
    spec = SPECS[name]
    have = set(tables(db))
    for y, ds in pd.Series(dates, index=dates).groupby(dates.year):
        t = f"opprcd{y}"
        if t not in have:
            print(f"  {name} {y}: table {t} not in subscription, skipped")
            continue
        cols = _existing_cols(db, t, OPTION_COLS)

        def fetch(missing, t=t, cols=cols):
            parts = []
            for i in range(0, len(missing), chunk):
                dl = _date_list_sql(missing[i:i + chunk])
                parts.append(_sql(db, 
                    f"select {', '.join(cols)} from {LIB}.{t} "
                    f"where secid = {int(secid)} and date in ({dl}) "
                    f"and best_offer > 0 and exdate >= date "
                    f"and exdate - date <= {spec.max_days}",
                    date_cols=["date", "exdate", "last_date"]))
                print(f"  {name} {y}: {min(i + chunk, len(missing))}/{len(missing)} dates", flush=True)
            return pd.concat(parts, ignore_index=True)

        df = _incremental(RAW / f"{name.lower()}_options_{y}.parquet", pd.DatetimeIndex(ds.values), fetch)
        print(f"  {name} {y}: {len(df):,} rows on disk")


def pull_forwards(db, name: str, secid: int, dates: pd.DatetimeIndex) -> None:
    """OptionMetrics' own forwards, used only as a cross-check."""
    have = set(tables(db))
    for y, ds in pd.Series(dates, index=dates).groupby(dates.year):
        t = f"fwdprd{y}"
        if t not in have:
            continue
        cols = _existing_cols(db, t, FWD_COLS)

        def fetch(missing, t=t, cols=cols):
            return _sql(db, 
                f"select {', '.join(cols)} from {LIB}.{t} where secid = {int(secid)} "
                f"and date in ({_date_list_sql(missing)})", date_cols=["date", "expiration"])

        _incremental(RAW / f"{name.lower()}_vendor_fwd_{y}.parquet", pd.DatetimeIndex(ds.values), fetch)


def pull_security_prices(db, secids: dict[str, int], dates: pd.DatetimeIndex) -> None:
    have = set(tables(db))
    ids = ",".join(str(int(v)) for v in secids.values())
    for y, ds in pd.Series(dates, index=dates).groupby(dates.year):
        t = f"secprd{y}"
        if t not in have:
            continue

        def fetch(missing, t=t):
            return _sql(db, 
                f"select secid, date, open, high, low, close from {LIB}.{t} "
                f"where secid in ({ids}) and date in ({_date_list_sql(missing)})", date_cols=["date"])

        _incremental(RAW / f"secprd_{y}.parquet", pd.DatetimeIndex(ds.values), fetch)


def pull_zero_curve(db, dates: pd.DatetimeIndex) -> None:
    def fetch(missing):
        return _sql(db, 
            f"select date, days, rate from {LIB}.zerocd where date in ({_date_list_sql(missing)})",
            date_cols=["date"])

    _incremental(RAW / "zero_curve.parquet", dates, fetch)
