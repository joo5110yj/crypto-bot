"""LIVE (real-money) listing-short forward test — tiny, capped, kill-switched.

THIS PLACES REAL ORDERS WITH REAL MONEY on Binance USDT-M mainnet. It is a paid
experiment to measure real fills on fresh listings, NOT a profit deployment. Per
the spec: expect live Sharpe ~= half of backtest; the per-trade edge is thin, so
this can be net negative. Treat the budget as tuition.

Hard safety:
  * refuses to start without --i-understand-live-risk
  * refuses without live keys / live URL
  * cumulative realized-loss KILL (--max-loss): halts ALL new trades permanently
    (persisted across restarts) once hit
  * isolated margin, tiny notional, low leverage; resting stop + poll-managed soft
    stop; fast polling (60s) while a position is open
  * own kill-switch flag (.listing_live_kill)

Usage:
  python scripts/listing_live.py --i-understand-live-risk \
      --notional 50 --leverage 1 --max-loss 300
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.binance_client import BinanceClient  # noqa: E402
from src.execution.listing_executor import ListingExecConfig, ListingExecutor  # noqa: E402
from src.risk.kill_switch import KillSwitch  # noqa: E402
from src.utils.alerts import Alerter  # noqa: E402
from src.utils.config import LIVE_BASE_URL, load_config  # noqa: E402
from src.utils.logger import get_logger, setup_logging  # noqa: E402

LOG_FILE = "logs/listing_live.log"


def main() -> int:
    ap = argparse.ArgumentParser(description="LIVE listing-short forward test (REAL MONEY).")
    ap.add_argument("--i-understand-live-risk", action="store_true",
                    help="required: acknowledges real-money risk")
    ap.add_argument("--notional", type=float, default=50.0, help="USD notional shorted per listing")
    ap.add_argument("--leverage", type=int, default=1, help="1 strongly recommended")
    ap.add_argument("--max-loss", type=float, default=300.0,
                    help="cumulative realized-loss USD cap -> permanent halt")
    ap.add_argument("--max-concurrent", type=int, default=2)
    ap.add_argument("--poll-idle", type=float, default=900.0, help="poll seconds while flat")
    ap.add_argument("--poll-active", type=float, default=60.0, help="poll seconds while holding")
    ap.add_argument("--iterations", type=int, default=None)
    args = ap.parse_args()

    if not args.i_understand_live_risk:
        raise SystemExit("REFUSING: real-money trading requires --i-understand-live-risk.")

    # P6: singleton lock — never let two instances run (would double real-money exposure
    # + tear the shared state file). Hold the lock for the whole process lifetime.
    import fcntl
    Path("data_cache").mkdir(parents=True, exist_ok=True)
    global _LOCK_FH
    _LOCK_FH = open("data_cache/listing_live.lock", "w")
    try:
        fcntl.flock(_LOCK_FH, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("REFUSING: another listing_live instance is already running (lock held).")
    _LOCK_FH.write(str(__import__("os").getpid())); _LOCK_FH.flush()

    setup_logging("INFO")
    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    from logging.handlers import RotatingFileHandler
    fh = RotatingFileHandler(LOG_FILE, maxBytes=10_000_000, backupCount=5)  # 10MB x5: 24/7-safe
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)
    log = get_logger("listing_live")

    cfg = load_config(live=True)
    if cfg.base_url != LIVE_BASE_URL:
        raise SystemExit(f"REFUSING: base_url is {cfg.base_url!r}, not the live URL.")
    if not cfg.api_key or not cfg.api_secret:
        raise SystemExit("REFUSING: no live keys (BINANCE_API_KEY / BINANCE_API_SECRET) in .env.")

    client = BinanceClient(cfg.api_key, cfg.api_secret, cfg.base_url, proxy=cfg.proxy, max_retries=3)
    # KillSwitch used as a persistent HALT flag; we drive halting via the loss cap,
    # not its DD auto-trip, so set the DD limit high. Do NOT auto-deactivate (a prior
    # cap-hit must stay tripped across restarts).
    kill = KillSwitch({"kill_drawdown_limit": 1000.0}, flag_path=".listing_live_kill", client=client)
    econf = ListingExecConfig(notional=args.notional, leverage=args.leverage,
                              max_concurrent=args.max_concurrent, min_day1_vol=5_000_000.0,
                              stop_pct=0.30, hold_days=3)
    alerter = Alerter(cfg.settings if hasattr(cfg, "settings") else {})
    ex = ListingExecutor(client, cfg.base_url, econf, kill_switch=kill, allow_live=True,
                         max_loss_usd=args.max_loss,
                         state_path="data_cache/listing_live_state.json",
                         log_path="data_cache/listing_live_trades.jsonl",
                         alerter=alerter)

    try:
        bal = client.get_usdt_balance()
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"REFUSING: live balance check failed ({exc}) — keys/permissions?")

    log.warning("=== LIVE REAL-MONEY listing-short forward test ===")
    log.warning("balance=%.2f USDT | notional=$%.0f | leverage=%dx | LOSS CAP=$%.0f (then permanent halt)",
                bal, args.notional, args.leverage, args.max_loss)
    log.warning("cumulative realized so far: %.2f USD | halted=%s", ex.realized_pnl_usd, ex.halted)

    i = 0
    try:
        while args.iterations is None or i < args.iterations:
            ex.poll()
            m = ex.metrics()
            log.info("[live] bal~ active=%d closed=%d realizedPnL=%.2fUSD halted=%s mean_net=%.2f%%",
                     m["active"], m["closed"], m["realized_pnl_usd"], m["halted"], m["mean_net"] * 100)
            i += 1
            if args.iterations is None or i < args.iterations:
                time.sleep(args.poll_active if ex.trades else args.poll_idle)
    except KeyboardInterrupt:
        log.warning("stopped (open positions, if any, keep their stops).")
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
