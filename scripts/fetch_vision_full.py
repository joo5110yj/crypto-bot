"""Fetch a survivorship-FREE expanded universe for the XS edge re-test.

The validated backtest used 40 symbols that are liquid TODAY — a forward-looking,
survivorship-biased selection. This fetches a much larger universe that INCLUDES
delisted/dead coins (a random, performance-unbiased sample of all USDT-M perps
that ever traded on data.binance.vision), into a SEPARATE dir so the validated
40-symbol cache stays untouched.

Usage:  python scripts/fetch_vision_full.py --target 200 --interval 4h --start 2020-01
"""
from __future__ import annotations

import argparse
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fetch_vision import fetch_month, normalize, months  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

OUT = Path("data_cache/vision_full")
EXISTING = Path("data_cache/vision")
ALL_SYMBOLS = Path("/tmp/all_um_symbols.txt")
log = get_logger("fetch_full")


def pick_universe(target: int, seed: int = 42) -> list[str]:
    """40 validated survivors + a random sample of other USDT perps (incl delisted)."""
    survivors = sorted(p.name.split("_")[0] for p in EXISTING.glob("*_4h.parquet"))
    allsyms = [s.strip() for s in ALL_SYMBOLS.read_text().splitlines()
               if s.strip().endswith("USDT")]
    others = [s for s in allsyms if s not in survivors]
    random.Random(seed).shuffle(others)
    extra = others[: max(0, target - len(survivors))]
    return sorted(set(survivors) | set(extra))


def fetch_one(sym: str, interval: str, start: str, end: pd.Timestamp) -> str:
    out = OUT / f"{sym}_{interval}.parquet"
    if out.exists():
        return f"{sym}: cached"
    session = requests.Session()
    ml = list(months(start, end))
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda ym: fetch_month(session, sym, interval, ym, log), ml))
    parts = [df for df in results if df is not None and len(df)]
    if not parts:
        return f"{sym}: NO DATA"
    full = normalize(pd.concat(parts, ignore_index=True))
    full = full.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    full.to_parquet(out, index=False)
    span = (full["close_time"].max() - full["close_time"].min()).days
    return f"{sym}: {len(full)} bars ({span}d)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", default="4h")
    ap.add_argument("--start", default="2020-01")
    ap.add_argument("--target", type=int, default=200)
    args = ap.parse_args()
    setup_logging("INFO")
    OUT.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp.now(tz="UTC").normalize().replace(day=1) - pd.Timedelta(days=1)
    universe = pick_universe(args.target)
    log.info("expanded universe: %d symbols (target %d)", len(universe), args.target)

    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:           # symbol-level concurrency
        for msg in ex.map(lambda s: fetch_one(s, args.interval, args.start, end), universe):
            done += 1
            if done % 10 == 0 or "NO DATA" in msg:
                log.info("[%d/%d] %s", done, len(universe), msg)
    n = len(list(OUT.glob(f"*_{args.interval}.parquet")))
    print(f"Done -> {OUT}/  ({n} symbols with data)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
