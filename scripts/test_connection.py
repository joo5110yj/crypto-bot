"""Phase 1 gate: verify connectivity to Binance USDT-M Futures.

Checks, in order:
  1. config + credentials load
  2. unsigned market-data call (server time + exchange info)
  3. time synchronisation
  4. signed account call (balance)  <- proves API key/secret are valid

Prints "Connection successful!" only if every check passes.

Usage:
    python scripts/test_connection.py            # testnet (default)
    python scripts/test_connection.py --live     # live keys
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script (python scripts/test_connection.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.binance_client import BinanceAPIError, BinanceClient  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Binance Futures connection")
    parser.add_argument("--live", action="store_true", help="use live keys (default: testnet)")
    parser.add_argument("--mock", action="store_true",
                        help="run against a local mock Binance server (no keys/network)")
    args = parser.parse_args()

    setup_logging("INFO")
    log = get_logger("test_connection")

    cfg = load_config(live=args.live)
    env = "MOCK" if args.mock else ("LIVE" if args.live else "TESTNET")

    mock_server = None
    if args.mock:
        from src.data.mock_binance import MockBinanceServer  # local import: dev-only dep
        mock_server = MockBinanceServer()
        base_url = mock_server.start()
        api_key, api_secret, proxy = "mock-key", "mock-secret", None
        log.info("Testing MOCK connection to %s (local mock server)", base_url)
    else:
        base_url, api_key, api_secret, proxy = (
            cfg.base_url, cfg.api_key, cfg.api_secret, cfg.proxy)
        log.info("Testing %s connection to %s", env, base_url)
        if not api_key or not api_secret:
            log.error(
                "Missing API credentials for %s. Set %s in .env, or run with --mock "
                "to validate the data layer offline.",
                env,
                "BINANCE_API_KEY/SECRET" if args.live else "BINANCE_TESTNET_API_KEY/SECRET",
            )
            return 1

    client = BinanceClient(
        api_key=api_key,
        api_secret=api_secret,
        base_url=base_url,
        recv_window=cfg.get("recv_window_ms", 5000),
        proxy=proxy,
        max_retries=cfg.get("max_retries", 5),
        retry_base_delay=cfg.get("retry_base_delay_sec", 0.5),
    )

    try:
        # 1. Unsigned market data.
        server_time = client.get_server_time()
        log.info("[1/4] Server time OK: %d", server_time)

        info = client.get_exchange_info()
        n_symbols = len(info.get("symbols", []))
        log.info("[2/4] Exchange info OK: %d symbols listed", n_symbols)

        # 2. Time sync.
        offset = client.sync_time()
        log.info("[3/4] Time synced. Clock offset: %dms", offset)

        # 3. Signed account call — the real credential test.
        balance = client.get_usdt_balance()
        log.info("[4/4] Signed call OK. USDT balance: %.4f", balance)

        # Sanity-check that our configured symbols exist on this venue.
        listed = {s["symbol"] for s in info.get("symbols", [])}
        missing = [s for s in cfg.symbols if s not in listed]
        if missing:
            log.warning("Configured symbols not found on %s: %s", env, missing)

    except BinanceAPIError as exc:
        log.error("API error during connection test: %s", exc)
        if exc.code == -2015:
            log.error("Code -2015: invalid API key, IP not whitelisted, or wrong permissions.")
        elif exc.code == -2014:
            log.error("Code -2014: malformed API key.")
        return 1
    except Exception as exc:  # noqa: BLE001
        log.error("Unexpected error during connection test: %s", exc)
        return 1
    finally:
        client.close()
        if mock_server is not None:
            mock_server.stop()

    print("Connection successful!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
