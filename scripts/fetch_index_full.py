"""Fetch indexPriceKlines (the perp's spot-index reference) for the full universe,
to model BASIS RISK on the delta-neutral funding-harvest hedge.

Hedge P&L over a hold = index_return - perp_return = -(change in perp-spot basis).
Index price ~ spot for liquid coins and is the exact funding reference. Writes
data_cache/vision_full/{SYM}_index.parquet. Resumable (skip-existing).
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.fetch_vision as fv  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

OUT = Path("data_cache/vision_full")
fv.BASE = "https://data.binance.vision/data/futures/um/monthly/indexPriceKlines"
log = get_logger("fetch_index")


def fetch_one(sym, start, end):
    out = OUT / f"{sym}_index.parquet"
    if out.exists():
        return f"{sym}: cached"
    sess = requests.Session()
    ml = list(fv.months(start, end))
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(lambda ym: fv.fetch_month(sess, sym, "4h", ym, log), ml))
    parts = [d for d in res if d is not None and len(d)]
    if not parts:
        return f"{sym}: none"
    full = fv.normalize(pd.concat(parts, ignore_index=True))
    full = full.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    full[["open_time", "close_time", "close"]].to_parquet(out, index=False)
    return f"{sym}: {len(full)}"


def main() -> int:
    setup_logging("INFO")
    syms = sorted(p.name.split("_")[0] for p in OUT.glob("*_4h.parquet"))
    end = pd.Timestamp.now(tz="UTC").normalize().replace(day=1) - pd.Timedelta(days=1)
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for msg in ex.map(lambda s: fetch_one(s, "2020-01", end), syms):
            done += 1
            if done % 50 == 0:
                log.info("[%d/%d] %s", done, len(syms), msg)
    n = len(list(OUT.glob("*_index.parquet")))
    print(f"Done -> {OUT}/ ({n} index files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
