"""Runner for the listing-short TESTNET executor (the last rung; fake money only).

Builds a TESTNET BinanceClient (BINANCE_TESTNET_API_KEY/SECRET + testnet URL) and
either:
  --dry-run [SYMBOL]   place a tiny short on an existing perp, attach stop, cover —
                       confirm orders place/fill/stop/cover work on testnet.
  (default)            monitor for new listings and execute the validated short,
                       logging ACTUAL fills vs the assumed day-1 close.

Hard refusals: not live URL, must have testnet keys. Runs alongside the read-only
validator (separate files). No real capital.

Usage:  python scripts/listing_testnet.py --dry-run BTCUSDT
        python scripts/listing_testnet.py --poll 3600
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.binance_client import BinanceClient  # noqa: E402
from src.execution.listing_executor import ListingExecConfig, ListingExecutor  # noqa: E402
from src.risk.kill_switch import KillSwitch  # noqa: E402
from src.utils.config import LIVE_BASE_URL, TESTNET_BASE_URL, load_config  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

LOG_FILE = "logs/listing_testnet.log"


def build_executor(notional: float):
    cfg = load_config(live=False)                       # testnet creds + testnet URL
    if cfg.base_url != TESTNET_BASE_URL or cfg.base_url == LIVE_BASE_URL:
        raise SystemExit(f"REFUSING: base_url is {cfg.base_url!r}, not testnet.")
    if not cfg.api_key or not cfg.api_secret:
        raise SystemExit("REFUSING: no testnet keys. Add BINANCE_TESTNET_API_KEY and "
                         "BINANCE_TESTNET_API_SECRET to .env (free from testnet.binancefuture.com).")
    client = BinanceClient(cfg.api_key, cfg.api_secret, cfg.base_url, proxy=cfg.proxy, max_retries=3)
    kill = KillSwitch({"kill_drawdown_limit": 12.0}, flag_path=".listing_testnet_kill", client=client)
    kill.deactivate()
    ex = ListingExecutor(client, cfg.base_url, ListingExecConfig(notional=notional), kill_switch=kill)
    return client, ex


def main() -> int:
    ap = argparse.ArgumentParser(description="Listing-short TESTNET executor (fake money).")
    ap.add_argument("--dry-run", nargs="?", const="BTCUSDT", default=None,
                    help="confirm order plumbing on an existing perp (default BTCUSDT)")
    ap.add_argument("--poll", type=float, default=3600.0, help="seconds between polls (monitor mode)")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--notional", type=float, default=100.0, help="tiny testnet notional per trade")
    args = ap.parse_args()
    setup_logging("INFO")
    import logging
    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_FILE)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)
    log = get_logger("listing_testnet")

    client, ex = build_executor(args.notional)
    log.info("TESTNET executor ready (base=%s, notional=$%.0f).", ex.base_url, args.notional)
    try:
        if args.dry_run is not None:
            rep = ex.dry_run(args.dry_run)
            print("\n=== TESTNET DRY-RUN REPORT ===")
            for k, v in rep.items():
                print(f"  {k}: {v}")
            print("If entry/exit fills printed and stop placed without error, plumbing works.")
            return 0
        import time
        i = 0
        while args.iterations is None or i < args.iterations:
            ex.poll()
            m = ex.metrics()
            log.info("[testnet] active=%d closed=%d mean_net=%.2f%% entry_slip=%.3f%%",
                     m["active"], m["closed"], m["mean_net"] * 100, m["mean_entry_slip"] * 100)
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
