"""Phase 4 integration test: boot the full TradingBot against the mock Binance
server and run several ticks end-to-end — no keys, no network, no real orders.

Verifies the whole stack is wired correctly: data → analysis → risk → execution.

Usage:  python scripts/integration_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.mock_binance import MockBinanceServer   # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402


def main() -> int:
    setup_logging("INFO")
    log = get_logger("integration_test")

    server = MockBinanceServer()
    base_url = server.start()
    log.info("Mock Binance server at %s", base_url)

    # Import after server is up; build the bot pointed at the mock.
    from main import TradingBot

    bot = TradingBot(base_url=base_url, api_key="mock", api_secret="mock")
    # Ensure the kill switch from a prior run doesn't block us.
    bot.kill.deactivate()

    failures = []
    try:
        bot.boot()
        log.info("[OK] boot succeeded (equity=%.2f, %d symbols)",
                 bot._equity(), len(bot.symbols))

        for i in range(3):
            bot.tick()
            log.info("[OK] tick %d completed", i + 1)

        # Assertions: components wired and responsive.
        assert bot.risk is not None, "risk manager not initialised"
        assert bot.risk.equity > 0, "equity not tracked"
        positions = bot.tracker.sync()
        log.info("[OK] tracker.sync -> %d open positions", len(positions))
        assert isinstance(positions, dict)

    except Exception as exc:  # noqa: BLE001
        failures.append(f"{type(exc).__name__}: {exc}")
        log.exception("Integration test FAILED")
    finally:
        bot.client.close()
        server.stop()

    if failures:
        print("INTEGRATION TEST FAILED:", "; ".join(failures))
        return 1
    print("Integration test passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
