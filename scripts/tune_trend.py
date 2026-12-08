"""Trend-strategy tuning harness.

Fetches the universe's history ONCE, caches it to parquet, then runs many
parameter configs quickly. Reports each config on the full sample AND a held-out
recent slice, so we tune for a robust edge rather than overfitting one window.

Usage:
    python scripts/tune_trend.py --months 6
    python scripts/tune_trend.py --months 6 --refetch
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.backtester import Backtester                # noqa: E402
from src.data.binance_client import BinanceClient             # noqa: E402
from src.data.data_manager import DataManager                 # noqa: E402
from src.utils.config import load_config                      # noqa: E402
from src.utils.logger import get_logger, setup_logging        # noqa: E402

TFS = ["4h", "1h", "15m"]
CACHE = Path("data_cache/tune")


def load_or_fetch(symbols, months, refetch=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    client = BinanceClient("", "", "https://fapi.binance.com", max_retries=5)
    dm = DataManager(client, TFS, cache_dir=str(CACHE))
    start_ms = int((pd.Timestamp.now(tz="UTC") - pd.DateOffset(months=months)).value // 1_000_000)
    data, funding = {}, {}
    log = get_logger("tune")
    try:
        for sym in symbols:
            frames = {}
            for tf in TFS:
                path = CACHE / f"{sym}_{tf}.parquet"
                if path.exists() and not refetch:
                    frames[tf] = pd.read_parquet(path)
                else:
                    df = dm.fetch_history(sym, tf, start_ms)
                    df.to_parquet(path, index=False)
                    log.info("fetched+cached %s %s: %d", sym, tf, len(df))
                    frames[tf] = df
            data[sym] = frames
            fpath = CACHE / f"{sym}_funding.parquet"
            if fpath.exists() and not refetch:
                funding[sym] = pd.read_parquet(fpath)
            else:
                rows = client.get_funding_rate(sym, limit=1000)
                if rows:
                    fdf = pd.DataFrame(rows)
                    fdf["fundingTime"] = pd.to_numeric(fdf["fundingTime"])
                    fdf["fundingRate"] = pd.to_numeric(fdf["fundingRate"])
                    fdf.to_parquet(fpath, index=False)
                    funding[sym] = fdf
    finally:
        client.close()
    return data, funding


def slice_after(data, funding, cutoff_ms):
    """Keep only rows at/after cutoff (with enough left for warmup)."""
    cut = pd.Timestamp(cutoff_ms, unit="ms", tz="UTC")
    out = {}
    for sym, frames in data.items():
        out[sym] = {tf: df[df["close_time"] >= cut].reset_index(drop=True)
                    for tf, df in frames.items()}
    return out, funding


def run(cfg_overrides, base_cfg, data, funding, tiers, majors):
    cfg = dict(base_cfg)
    cfg.update(cfg_overrides)
    bt = Backtester(cfg, tiers=tiers, majors=majors, starting_equity=10_000,
                    base_tf="1h", use_risk_layer=True)
    return bt.run(data, funding=funding).metrics


def fmt(m):
    if m.get("n_trades", 0) == 0:
        return f"{'n=0':>28}"
    return (f"n={m['n_trades']:<4d} PF={m['profit_factor']:.2f} "
            f"exp={m['expectancy_r']:+.3f}R ret={m['total_return']:+.1%} "
            f"DD={m['max_drawdown']:.1%} liq={m['liquidations']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--months", type=int, default=6)
    p.add_argument("--symbols", nargs="*", default=None)
    p.add_argument("--refetch", action="store_true")
    args = p.parse_args()
    import logging
    setup_logging("WARNING")
    logging.disable(logging.INFO)  # hard-silence per-signal info spam during sweeps

    cfg = load_config()
    symbols = args.symbols or cfg.symbols
    tiers = {s: cfg.tier_of(s) for s in symbols}
    majors = cfg.majors_for_correlation
    base = dict(cfg.settings)
    base["enable_mean_reversion"] = False

    print(f"Loading {args.months}mo for {len(symbols)} symbols (cache: {CACHE})...")
    data, funding = load_or_fetch(symbols, args.months, args.refetch)
    # Held-out recent slice = last ~half the window.
    cutoff = int((pd.Timestamp.now(tz="UTC") - pd.DateOffset(months=args.months // 2)).value // 1_000_000)
    recent, rfund = slice_after(data, funding, cutoff)

    M = {"require_macro_alignment": True}
    configs = {
        "baseline":            {},
        "macro":               {**M},
        "macro+adx30":         {**M, "adx_trending_threshold": 30},
        "macro+adx35":         {**M, "adx_trending_threshold": 35},
        "macro+stop2.0":       {**M, "atr_stop_multiplier": 2.0},
        "macro+stop2.5":       {**M, "atr_stop_multiplier": 2.5},
        "macro+adx30+conf70":  {**M, "adx_trending_threshold": 30, "min_confidence": 70},
        "macro+adx30+stop2.0": {**M, "adx_trending_threshold": 30, "atr_stop_multiplier": 2.0},
        "macro+adx35+stop2.5": {**M, "adx_trending_threshold": 35, "atr_stop_multiplier": 2.5},
    }

    print(f"\n{'config':<22} | {'FULL '+str(args.months)+'mo':<52} | recent {args.months//2}mo")
    print("-" * 120)
    for name, ov in configs.items():
        full_m = run(ov, base, data, funding, tiers, majors)
        rec_m = run(ov, base, recent, rfund, tiers, majors)
        print(f"{name:<22} | {fmt(full_m):<52} | {fmt(rec_m)}")


if __name__ == "__main__":
    main()
