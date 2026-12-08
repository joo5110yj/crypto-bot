"""Fetch funding-rate history for the vision universe (for the XS funding model).

Public /fapi/v1/fundingRate, paginated. Writes data_cache/vision/{SYM}_funding.parquet
(columns: fundingTime[ms], fundingRate). Funding settles every 8h.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.binance_client import BinanceClient   # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

OUT = Path("data_cache/vision")


def fetch(client, sym, start_ms):
    rows, cursor = [], start_ms
    while True:
        batch = client._request("GET", "/fapi/v1/fundingRate",
                                {"symbol": sym, "startTime": cursor, "limit": 1000}, signed=False)
        if not batch:
            break
        rows.extend(batch)
        nxt = batch[-1]["fundingTime"] + 1
        if nxt <= cursor or len(batch) < 1000:
            break
        cursor = nxt
    if not rows:
        return sym, None
    df = pd.DataFrame(rows)
    df["fundingTime"] = pd.to_numeric(df["fundingTime"])
    df["fundingRate"] = pd.to_numeric(df["fundingRate"])
    return sym, df.drop_duplicates("fundingTime").reset_index(drop=True)


def main() -> int:
    setup_logging("INFO")
    log = get_logger("fetch_funding")
    syms = sorted(p.name.split("_")[0] for p in OUT.glob("*_4h.parquet"))
    client = BinanceClient("", "", "https://fapi.binance.com", max_retries=5)
    start_ms = int((pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=7)).value // 1_000_000)
    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for sym, df in ex.map(lambda s: fetch(client, s, start_ms), syms):
                if df is None:
                    log.warning("%s: no funding", sym)
                    continue
                df.to_parquet(OUT / f"{sym}_funding.parquet", index=False)
                log.info("%s: %d funding intervals", sym, len(df))
    finally:
        client.close()
    print(f"Done -> {OUT}/ ({len(syms)} symbols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
