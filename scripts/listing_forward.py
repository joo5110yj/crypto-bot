"""Forward validator runner for the listing-short edge.

Polls Binance USDT-M (public, read-only, no keys) for new perp listings and, for
each, simulates the validated short (day-1 close, +30% stop, cover after N days)
while logging the REAL order-book slippage at entry/exit. Confirms — forward and
ongoing — that real slippage stays ~0.5%/side and stops fire cleanly, before any
real capital. No orders placed.

Usage:  python scripts/listing_forward.py --poll 3600
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.binance_client import BinanceClient   # noqa: E402
from src.execution.listing_monitor import ListingMonitor, ListingMonitorConfig  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

LOG_FILE = "logs/listing_forward.log"


def main() -> int:
    ap = argparse.ArgumentParser(description="Listing-short forward validator (read-only).")
    ap.add_argument("--poll", type=float, default=3600.0, help="seconds between polls (default 1h)")
    ap.add_argument("--iterations", type=int, default=None, help="poll count (default infinite)")
    ap.add_argument("--target", type=float, default=20_000.0, help="short notional for slippage walk")
    args = ap.parse_args()
    setup_logging("INFO")
    import logging
    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_FILE)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)
    log = get_logger("listing_forward")

    client = BinanceClient("", "", "https://fapi.binance.com", max_retries=3)
    mon = ListingMonitor(client, ListingMonitorConfig(target_notional=args.target))
    log.info("listing-short forward validator started (read-only). poll=%.0fs target=$%.0f",
             args.poll, args.target)
    i = 0
    try:
        while args.iterations is None or i < args.iterations:
            mon.poll()
            m = mon.metrics()
            log.info("[listing] active=%d closed=%d mean_net=%.2f%% win=%.0f%% entry_slip=%.2f%%",
                     m["active"], m["closed"], m["mean_net"] * 100, m["win_rate"] * 100,
                     m["mean_entry_slip"] * 100)
            i += 1
            if args.iterations is None or i < args.iterations:
                time.sleep(args.poll)
    except KeyboardInterrupt:
        log.warning("stopped.")
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
