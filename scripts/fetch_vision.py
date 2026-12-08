"""Fetch long history from data.binance.vision (same Binance source, longer span).

Downloads monthly 4h kline zips for the USDT-M futures universe and writes
aligned parquet to data_cache/vision/. Robust to: missing months (404 before a
symbol listed), header rows (newer files), and ms-vs-µs timestamp units.

Usage:  python scripts/fetch_vision.py --interval 4h --start 2020-01
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.logger import get_logger, setup_logging  # noqa: E402

OUT = Path("data_cache/vision")
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
UNIVERSE = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
            "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "ATOMUSDT"]
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
NUM = ["open", "high", "low", "close", "volume", "quote_volume", "trades",
       "taker_buy_base", "taker_buy_quote"]


def months(start: str, end: pd.Timestamp):
    cur = pd.Timestamp(start + "-01", tz="UTC")
    while cur <= end:
        yield cur.strftime("%Y-%m")
        cur += pd.DateOffset(months=1)


def fetch_month(session, sym, interval, ym, log) -> pd.DataFrame | None:
    url = f"{BASE}/{sym}/{interval}/{sym}-{interval}-{ym}.zip"
    try:
        r = session.get(url, timeout=30)
    except requests.RequestException as exc:
        log.warning("%s %s: %s", sym, ym, exc)
        return None
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        log.warning("%s %s: HTTP %d", sym, ym, r.status_code)
        return None
    try:
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        name = zf.namelist()[0]
        raw = zf.read(name).decode()
    except (zipfile.BadZipFile, IndexError) as exc:
        log.warning("%s %s: bad zip %s", sym, ym, exc)
        return None
    # Header row present in newer files -> skip if first token isn't numeric.
    first = raw.split("\n", 1)[0].split(",")[0]
    header = None if first.replace(".", "").isdigit() else 0
    df = pd.read_csv(io.StringIO(raw), header=header, names=COLS if header is None else None)
    if header == 0:
        df.columns = COLS[:len(df.columns)]
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in ["ignore"] if c in df.columns])
    for c in NUM:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for tcol in ("open_time", "close_time"):
        t = pd.to_numeric(df[tcol], errors="coerce")
        # detect microseconds (>1e14) vs milliseconds
        if t.dropna().iloc[0] > 1e14:
            t = t // 1000
        df[tcol] = pd.to_datetime(t, unit="ms", utc=True)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", default="4h")
    ap.add_argument("--start", default="2020-01")
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    args = ap.parse_args()
    setup_logging("INFO")
    log = get_logger("fetch_vision")
    OUT.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp.now(tz="UTC").normalize().replace(day=1) - pd.Timedelta(days=1)
    session = requests.Session()

    from concurrent.futures import ThreadPoolExecutor
    for sym in args.symbols:
        if (OUT / f"{sym}_{args.interval}.parquet").exists() and "--skip-existing" in sys.argv:
            log.info("%s: cached, skip", sym)
            continue
        ml = list(months(args.start, end))
        with ThreadPoolExecutor(max_workers=16) as ex:
            results = list(ex.map(lambda ym: fetch_month(session, sym, args.interval, ym, log), ml))
        parts = [df for df in results if df is not None and len(df)]
        if not parts:
            log.warning("%s: no data", sym)
            continue
        full = normalize(pd.concat(parts, ignore_index=True))
        full = full.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
        full.to_parquet(OUT / f"{sym}_{args.interval}.parquet", index=False)
        span = (full["close_time"].max() - full["close_time"].min()).days
        log.info("%s %s: %d bars  %s → %s (%dd)", sym, args.interval, len(full),
                 full["open_time"].min().date(), full["open_time"].max().date(), span)
    print(f"Done -> {OUT}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
