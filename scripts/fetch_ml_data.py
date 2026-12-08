"""Fetch 3yr of 4h+1h klines WITH taker-buy volume + funding for the ML classifier.

The normal DataManager cache (data_cache/long) drops taker_buy columns; the ML
order-flow features need them. This writes full-column parquets to a SEPARATE
dir (data_cache/ml) so it doesn't disturb anything reading data_cache/long.

Columns kept: open_time, open, high, low, close, volume, close_time,
quote_volume, trades, taker_buy_base, taker_buy_quote (datetimes tz-aware UTC).

Usage:  python scripts/fetch_ml_data.py --years 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.binance_client import BinanceClient   # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

OUT = Path("data_cache/ml")
TFS = ["4h", "1h"]
UNIVERSE = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
            "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "ATOMUSDT"]
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
NUM = ["open", "high", "low", "close", "volume", "quote_volume", "trades",
       "taker_buy_base", "taker_buy_quote"]
STEP_MS = {"4h": 14_400_000, "1h": 3_600_000}


def fetch_klines(client, symbol, tf, start_ms):
    rows, cursor = [], start_ms
    end_ms = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    while cursor < end_ms:
        batch = client.get_klines(symbol, tf, limit=1000, start_time=cursor, end_time=end_ms)
        if not batch:
            break
        rows.extend(batch)
        nxt = batch[-1][0] + STEP_MS[tf]
        if nxt <= cursor or len(batch) < 1000:
            break
        cursor = nxt
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=COLS).drop(columns=["ignore"])
    for c in NUM:
        df[c] = pd.to_numeric(df[c])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    # drop the still-forming last candle
    if not df.empty and df.iloc[-1]["close_time"] > pd.Timestamp.now(tz="UTC"):
        df = df.iloc[:-1]
    return df


def fetch_funding(client, symbol, start_ms):
    rows, cursor = [], start_ms
    while True:
        batch = client._request("GET", "/fapi/v1/fundingRate",
                                {"symbol": symbol, "startTime": cursor, "limit": 1000}, signed=False)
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
    log = get_logger("fetch_ml_data")
    OUT.mkdir(parents=True, exist_ok=True)
    client = BinanceClient("", "", "https://fapi.binance.com", max_retries=5)
    start_ms = int((pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=args.years)).value // 1_000_000)
    try:
        for sym in args.symbols:
            for tf in TFS:
                df = fetch_klines(client, sym, tf, start_ms)
                if df.empty:
                    log.warning("%s %s: empty", sym, tf)
                    continue
                df.to_parquet(OUT / f"{sym}_{tf}.parquet", index=False)
                log.info("%s %s: %d bars (cols=%s)", sym, tf, len(df), list(df.columns))
            f = fetch_funding(client, sym, start_ms)
            if f is not None:
                f.to_parquet(OUT / f"{sym}_funding.parquet", index=False)
    finally:
        client.close()
    print(f"Done. Full-column ML data for {len(args.symbols)} symbols -> {OUT}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
