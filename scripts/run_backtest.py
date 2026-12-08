"""Run the backtest over real Binance Futures history (or mock data).

Market data (klines, funding) is PUBLIC — no API keys required. Pulls the
needed timeframes (4h/1h/15m) for each symbol, then runs the backtester and
prints a metrics report.

Usage:
    python scripts/run_backtest.py --months 6
    python scripts/run_backtest.py --months 3 --symbols BTCUSDT ETHUSDT SOLUSDT
    python scripts/run_backtest.py --mock            # synthetic data, offline
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.backtester import Backtester           # noqa: E402
from src.data.binance_client import BinanceClient        # noqa: E402
from src.data.data_manager import DataManager            # noqa: E402
from src.data.mock_binance import MockBinanceServer, generate_klines  # noqa: E402
from src.data.data_manager import KLINE_COLUMNS, NUMERIC  # noqa: E402
from src.utils.config import load_config                 # noqa: E402
from src.utils.logger import get_logger, setup_logging   # noqa: E402

BT_TIMEFRAMES = ["4h", "1h", "15m"]   # what the strategy modules require


def _mock_data(symbols, log):
    data = {}
    for sym in symbols:
        frames = {}
        for tf, lim, trend in (("4h", 400, 0.003), ("1h", 800, 0.002), ("15m", 1500, 0.001)):
            raw = generate_klines(sym, tf, limit=lim, trend=trend)
            df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
            for c in NUMERIC:
                df[c] = pd.to_numeric(df[c])
            df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
            frames[tf] = df
        data[sym] = frames
        log.info("mock data: %s ready", sym)
    return data, {}


def _real_data(client, symbols, months, log):
    dm = DataManager(client, BT_TIMEFRAMES, cache_dir="data_cache/backtest")
    start_ms = int((pd.Timestamp.now(tz="UTC") - pd.DateOffset(months=months)).value // 1_000_000)
    data, funding = {}, {}
    for sym in symbols:
        frames = {}
        for tf in BT_TIMEFRAMES:
            df = dm.fetch_history(sym, tf, start_ms)
            frames[tf] = df
            log.info("fetched %s %s: %d candles", sym, tf, len(df))
        data[sym] = frames
        # funding history (public)
        rows = client.get_funding_rate(sym, limit=1000)
        if rows:
            fdf = pd.DataFrame(rows)
            fdf["fundingTime"] = pd.to_numeric(fdf["fundingTime"])
            fdf["fundingRate"] = pd.to_numeric(fdf["fundingRate"])
            funding[sym] = fdf
    return data, funding


def main() -> int:
    p = argparse.ArgumentParser(description="Backtest the regime-adaptive strategy")
    p.add_argument("--months", type=int, default=6)
    p.add_argument("--symbols", nargs="*", default=None, help="default: all from instruments.yaml")
    p.add_argument("--mock", action="store_true", help="synthetic data, offline")
    p.add_argument("--base-tf", default="1h")
    p.add_argument("--equity", type=float, default=10_000.0)
    p.add_argument("--no-meanrev", action="store_true", help="disable the mean-reversion module")
    p.add_argument("--no-risk", action="store_true", help="bypass the portfolio risk layer (raw strategy)")
    args = p.parse_args()

    setup_logging("INFO")
    log = get_logger("run_backtest")
    cfg = load_config()
    if args.no_meanrev:
        cfg.settings["enable_mean_reversion"] = False
    symbols = args.symbols or cfg.symbols
    tiers = {s: cfg.tier_of(s) for s in symbols}

    mock_server = None
    if args.mock:
        data, funding = _mock_data(symbols, log)
    else:
        client = BinanceClient(api_key="", api_secret="", base_url=cfg.base_url
                               if cfg.live else "https://fapi.binance.com",
                               max_retries=cfg.get("max_retries", 5),
                               retry_base_delay=cfg.get("retry_base_delay_sec", 0.5))
        log.info("Fetching %d months of REAL public history for %d symbols...",
                 args.months, len(symbols))
        try:
            data, funding = _real_data(client, symbols, args.months, log)
        finally:
            client.close()

    bt = Backtester(cfg.settings, tiers=tiers, majors=cfg.majors_for_correlation,
                    starting_equity=args.equity, base_tf=args.base_tf,
                    use_risk_layer=not args.no_risk)
    result = bt.run(data, funding=funding)
    print(result.report())

    # Per-regime breakdown is useful for tuning.
    by_regime: dict[str, list] = {}
    for tr in result.trades:
        by_regime.setdefault(tr.regime, []).append(tr.r_multiple)
    if by_regime:
        print("\n  By regime:")
        for reg, rs in by_regime.items():
            avg = sum(rs) / len(rs)
            print(f"    {reg:9s} n={len(rs):4d}  expectancy={avg:+.3f}R")

    if mock_server:
        mock_server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
