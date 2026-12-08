"""Fetch funding history for the point-in-time traded shortlist (/tmp/pit_traded.txt).

Writes data_cache/vision_full/{SYM}_funding.parquet. Delisted symbols the API no
longer serves are skipped gracefully (funding stays 0 for them — they're rarely in
the liquid top-N anyway). Resumable (skip-existing).
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fetch_funding_vision import fetch  # noqa: E402
from src.data.binance_client import BinanceClient  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

OUT = Path("data_cache/vision_full")
SHORTLIST = Path("/tmp/pit_traded.txt")


def fetch_one(client, sym, start_ms):
    out = OUT / f"{sym}_funding.parquet"
    if out.exists():
        return sym, "cached"
    try:
        _, df = fetch(client, sym, start_ms)
    except Exception:  # noqa: BLE001 — delisted/invalid symbol etc.
        return sym, "err"
    if df is None or df.empty:
        return sym, "none"
    df.to_parquet(out, index=False)
    return sym, f"{len(df)}"


def main() -> int:
    setup_logging("INFO")
    log = get_logger("fetch_funding_full")
    syms = [s.strip() for s in SHORTLIST.read_text().splitlines() if s.strip()]
    client = BinanceClient("", "", "https://fapi.binance.com", max_retries=3)
    start_ms = int((pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=7)).value // 1_000_000)
    ok = 0
    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, (sym, status) in enumerate(
                    ex.map(lambda s: fetch_one(client, s, start_ms), syms), 1):
                if status not in ("none", "err", "cached"):
                    ok += 1
                if i % 50 == 0:
                    log.info("[%d/%d] %d with funding", i, len(syms), ok)
    finally:
        client.close()
    n = len(list(OUT.glob("*_funding.parquet")))
    print(f"Done -> {OUT}/ ({n} funding files, {ok} newly fetched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
