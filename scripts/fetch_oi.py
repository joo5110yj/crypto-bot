"""Fetch historical OI + positioning metrics from data.binance.vision.

Binance publishes daily "metrics" files (5-min granularity) with open interest,
long/short ratios, and taker buy/sell volume ratio — the order-flow / positioning
data for the Phase-A signal probe. Same provider as the rest of the project; no
API key. (CoinGlass would give cross-exchange OI but needs a key.)

Output: data_cache/oi/{SYMBOL}_4h.parquet — the metrics aligned to the EXISTING
4h candle close_times (from data_cache/ml), strictly NO LOOKAHEAD: each candle
gets the most recent metric value AT OR BEFORE its close (backward merge_asof).

Usage:  python scripts/fetch_oi.py --start 2023-06-01
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.logger import get_logger, setup_logging  # noqa: E402

CANDLES = Path("data_cache/ml")          # 4h candle index to align to
OUT = Path("data_cache/oi")
BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
UNIVERSE = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
            "ADAUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "ATOMUSDT"]
# metric columns we keep (renamed)
RENAME = {
    "sum_open_interest": "oi",
    "sum_open_interest_value": "oi_value",
    "count_long_short_ratio": "ls_ratio",
    "sum_toptrader_long_short_ratio": "top_ls_ratio",
    "sum_taker_long_short_vol_ratio": "taker_ls_ratio",
}


def _fetch_day(session, sym, day) -> pd.DataFrame | None:
    url = f"{BASE}/{sym}/{sym}-metrics-{day}.zip"
    try:
        r = session.get(url, timeout=20)
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None
    try:
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        df = pd.read_csv(zf.open(zf.namelist()[0]))
    except Exception:
        return None
    return df


def fetch_symbol_metrics(session, sym, days, log) -> pd.DataFrame:
    frames = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for df in ex.map(lambda d: _fetch_day(session, sym, d), days):
            if df is not None and len(df):
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    m = pd.concat(frames, ignore_index=True)
    m["time"] = pd.to_datetime(m["create_time"], utc=True)
    keep = ["time"] + list(RENAME)
    m = m[[c for c in keep if c in m.columns]].rename(columns=RENAME)
    for c in RENAME.values():
        if c in m:
            m[c] = pd.to_numeric(m[c], errors="coerce")
    return m.dropna(subset=["time"]).drop_duplicates("time").sort_values("time").reset_index(drop=True)


def align_to_candles(metrics: pd.DataFrame, candle_close: pd.Series) -> pd.DataFrame:
    """Backward as-of merge: each candle close gets the latest metric <= close."""
    left = pd.DataFrame({"close_time": pd.to_datetime(candle_close, utc=True)}).sort_values("close_time")
    merged = pd.merge_asof(left, metrics.rename(columns={"time": "close_time"}),
                           on="close_time", direction="backward")
    return merged


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-06-01")
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    args = ap.parse_args()
    setup_logging("INFO")
    log = get_logger("fetch_oi")
    OUT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    end = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    days = [d.strftime("%Y-%m-%d")
            for d in pd.date_range(pd.Timestamp(args.start, tz="UTC"), end, freq="D")]

    for sym in args.symbols:
        cpath = CANDLES / f"{sym}_4h.parquet"
        if not cpath.exists():
            log.warning("%s: no candle file %s, skipping", sym, cpath)
            continue
        metrics = fetch_symbol_metrics(session, sym, days, log)
        if metrics.empty:
            log.warning("%s: no metrics fetched", sym)
            continue
        candles = pd.read_parquet(cpath, columns=["close_time"])
        aligned = align_to_candles(metrics, candles["close_time"])
        cov = aligned["oi"].notna().mean()
        aligned.to_parquet(OUT / f"{sym}_4h.parquet", index=False)
        log.info("%s: %d metric rows -> %d candles aligned (OI coverage %.0f%%, span %s→%s)",
                 sym, len(metrics), len(aligned), cov * 100,
                 metrics["time"].min().date(), metrics["time"].max().date())
    print(f"Done -> {OUT}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
