"""Fetch a long multi-year history for the walk-forward re-test.

Pulls 4h + 1h klines and funding for a broad liquid universe over N years into
data_cache/long/. 15m is intentionally skipped (100k+ bars/symbol over 3y, and
the diagnostic showed sub-1h timeframes are noise). Public endpoints — no keys.

Usage:  python scripts/fetch_history.py --years 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.binance_client import BinanceClient   # noqa: E402
from src.data.data_manager import DataManager       # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

CACHE = Path("data_cache/long")
TFS = ["4h", "1h"]

# Liquid USDT-M perps with multi-year history.
UNIVERSE = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
            "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "ATOMUSDT"]


def fetch_funding(client, symbol, start_ms):
    rows, cursor = [], start_ms
    while True:
        batch = client._request("GET", "/fapi/v1/fundingRate",
                                {"symbol": symbol, "startTime": cursor, "limit": 1000},
                                signed=False)
        if not batch:
            break
        rows.extend(batch)
        nxt = batch[-1]["fundingTime"] + 1
        if nxt <= cursor or len(batch) < 1000:
            break
        cursor = nxt
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["fundingTime"] = pd.to_numeric(df["fundingTime"])
    df["fundingRate"] = pd.to_numeric(df["fundingRate"])
    return df.drop_duplicates("fundingTime").reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    args = ap.parse_args()

    setup_logging("INFO")
    log = get_logger("fetch_history")
    CACHE.mkdir(parents=True, exist_ok=True)
    client = BinanceClient("", "", "https://fapi.binance.com", max_retries=5)
    dm = DataManager(client, TFS, cache_dir=str(CACHE))
    start_ms = int((pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=args.years)).value // 1_000_000)

    try:
        for sym in args.symbols:
            for tf in TFS:
                df = dm.fetch_history(sym, tf, start_ms)
                if df.empty:
                    log.warning("%s %s: no data (skipping symbol)", sym, tf)
                    continue
                df.to_parquet(CACHE / f"{sym}_{tf}.parquet", index=False)
                span = (df["close_time"].max() - df["close_time"].min()).days
                log.info("%s %s: %d bars (%dd)", sym, tf, len(df), span)
            fdf = fetch_funding(client, sym, start_ms)
            if fdf is not None:
                fdf.to_parquet(CACHE / f"{sym}_funding.parquet", index=False)
                log.info("%s funding: %d intervals", sym, len(fdf))
    finally:
        client.close()
    print(f"Done. Cached {args.years}y history for {len(args.symbols)} symbols to {CACHE}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
