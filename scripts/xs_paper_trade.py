"""Forward paper-trading runner for the XS momentum sleeve (Phase 5).

Drives `XSPaperTrader` against market data — offline mock (default, safe) or real
public klines (read-only, no keys) — to validate the edge FORWARD before any live
capital. No real orders. The Phase 6 live gate requires this forward validation.

THE thing we are validating: do the -20% per-leg stops fill NEAR -20% in real
conditions, or slip badly? The runner reports assumed-vs-realized fill on every
stop and the realized weekly Sharpe against the 1.41 backtest target.

Usage::

    # offline mock smoke test (deterministic, fast):
    python scripts/xs_paper_trade.py --mock --iterations 5

    # real public klines, poll every 4h-ish, run forward (Ctrl-C to stop):
    python scripts/xs_paper_trade.py --live-data --poll 900
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.binance_client import BinanceClient
from src.data.data_manager import DataManager
from src.execution.xs_paper_trader import XSPaperConfig, XSPaperTrader
from src.risk.kill_switch import KillSwitch
from src.utils.alerts import Alerter
from src.utils.config import load_config
from src.utils.logger import get_logger, setup_logging
from src.utils.trade_journal import TradeJournal

log = get_logger("xs_paper_run")

VISION = Path("data_cache/vision")
TF = "4h"
MIN_BARS = 7 * 6 + 60 + 10          # lookback + dispersion window + buffer
LOG_FILE = "logs/xs_paper_forward.log"          # all ticks/rebalances/stops persist here
STOPS_FILE = Path("data_cache/xs_paper_stops.jsonl")    # one durable line per stop fire
DAILY_FILE = Path("data_cache/xs_paper_daily.csv")      # one line per UTC day
STATE_FILE = Path("data_cache/xs_paper_state.json")     # checkpoint -> survive restarts


def _attach_file_log(path: str) -> None:
    """Attach a timestamped FileHandler to the root logger (idempotent). Done
    directly because imported modules may have already configured logging,
    which would make setup_logging's log_file argument a no-op."""
    import logging
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if any(isinstance(h, logging.FileHandler)
           and getattr(h, "baseFilename", "").endswith(Path(path).name)
           for h in root.handlers):
        return
    fh = logging.FileHandler(path)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s"))
    root.addHandler(fh)


def default_universe() -> list[str]:
    """The 40 symbols the edge was validated on (data_cache/vision), else config."""
    syms = sorted(p.name.split("_")[0] for p in VISION.glob("*_4h.parquet"))
    return syms or load_config().symbols


def build_panel(data: DataManager, universe: list[str]) -> tuple[pd.DataFrame, dict]:
    """Wide 4h-close panel + latest mark per symbol (skips thin/missing series)."""
    closes = {}
    for s in universe:
        try:
            df = data.get(s, TF)
        except Exception:  # noqa: BLE001
            continue
        if len(df) >= MIN_BARS:
            closes[s] = df.set_index("close_time")["close"]
    panel = pd.DataFrame(closes).sort_index()
    prices = {s: float(panel[s].iloc[-1]) for s in panel.columns
              if pd.notna(panel[s].iloc[-1])}
    return panel, prices


def _persist_new_stops(trader: XSPaperTrader, written: int) -> int:
    """Append any stop events not yet on disk to the durable JSONL. Returns the
    new written-count. This is the KEY data — it survives restarts."""
    events = trader.stop_events
    if len(events) > written:
        STOPS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with STOPS_FILE.open("a") as fh:
            for ev in events[written:]:
                fh.write(json.dumps({
                    "ts": ev.ts, "symbol": ev.symbol, "side": ev.side,
                    "entry": ev.entry, "assumed_fill": ev.assumed_fill,
                    "realized_fill": ev.realized_fill, "assumed_loss": ev.assumed_loss,
                    "realized_loss": ev.realized_loss,
                    "slippage_pp": ev.slippage_pp * 100}) + "\n")
        log.warning("persisted %d new stop event(s) -> %s",
                    len(events) - written, STOPS_FILE)
    return len(events)


def _daily_summary(trader: XSPaperTrader, day: str, journal: TradeJournal) -> None:
    """Write one durable daily summary line (log + CSV + journal)."""
    m = trader.metrics()
    log.info("[xs-daily %s] eq=%.2f ret=%+.2f%% dd=%.1f%% wkSharpe=%.2f open=%d "
             "rebals=%d sat=%d closed=%d stops=%d avgSlip=%+.2fpp",
             day, m["equity"], m["total_return"] * 100, m["max_drawdown"] * 100,
             m["weekly_sharpe"], len(trader.legs), m["n_rebalances"], m["n_sit_out"],
             m["n_closed_legs"], m["n_stops"], m["avg_stop_slippage_pp"])
    new = not DAILY_FILE.exists()
    DAILY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with DAILY_FILE.open("a") as fh:
        if new:
            fh.write("day,equity,total_return,max_dd,weekly_sharpe,open_legs,"
                     "rebalances,sat_out,closed_legs,n_stops,avg_slip_pp,worst_slip_pp\n")
        fh.write(f"{day},{m['equity']:.2f},{m['total_return']:.4f},{m['max_drawdown']:.4f},"
                 f"{m['weekly_sharpe']:.3f},{len(trader.legs)},{m['n_rebalances']},"
                 f"{m['n_sit_out']},{m['n_closed_legs']},{m['n_stops']},"
                 f"{m['avg_stop_slippage_pp']:.3f},{m['worst_stop_slippage_pp']:.3f}\n")
    try:
        journal.record_daily_summary(day=day, equity=m["equity"], pnl=m["equity"] - trader.starting_equity,
                                     n_trades=m["n_closed_legs"], win_rate=0.0,
                                     max_drawdown=m["max_drawdown"])
    except Exception:  # noqa: BLE001
        pass


def run(base_url: str, cache_dir: str, universe: list[str], iterations: int | None,
        poll: float, poll_active: float, starting_equity: float) -> int:
    cfg = load_config()
    client = BinanceClient("paper-key", "paper-secret", base_url,
                           max_retries=2, retry_base_delay=0.1)
    data = DataManager(client, [TF], cache_dir=cache_dir, max_candles=500)

    journal = TradeJournal(db_path=str(cfg.path("db_path")))
    alerter = Alerter(cfg.settings)
    kill = KillSwitch({"kill_drawdown_limit": 12.0},
                      flag_path=".xs_kill_switch_active", client=None)
    kill.deactivate()       # fresh start for the sleeve

    trader = XSPaperTrader(universe, XSPaperConfig(), starting_equity=starting_equity,
                           journal=journal, alerter=alerter, kill_switch=kill)
    if trader.load_state(STATE_FILE):       # resume a prior run if checkpoint exists
        alerter.info(f"resumed from checkpoint: equity={trader.equity:.2f} "
                     f"legs={len(trader.legs)} rebals={trader.n_rebalances}")
    alerter.info(f"XS paper-forward started: {len(universe)} symbols, half-size, "
                 f"-20% per-leg stop, own 12% kill switch. base={base_url} "
                 f"poll={poll:.0f}s idle / {poll_active:.0f}s holding")

    last_bar = None
    cur_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    written_stops = 0
    i = 0
    try:
        while iterations is None or i < iterations:
            for s in universe:
                try:
                    data.update_all(s)
                except Exception as exc:  # noqa: BLE001
                    log.debug("update %s failed: %s", s, exc)
            panel, prices = build_panel(data, universe)
            if len(prices) < 2 * trader.cfg.k:
                log.warning("only %d priced symbols — waiting", len(prices))
            else:
                bar_t = panel.index[-1]
                new_bar = bar_t != last_bar
                trader.tick(prices, panel, ts=int(time.time() * 1000), new_bar=new_bar)
                last_bar = bar_t
                written_stops = _persist_new_stops(trader, written_stops)
                trader.save_state(STATE_FILE)       # checkpoint every tick
                _report(trader)

            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if today != cur_day:                    # UTC day rolled over
                _daily_summary(trader, cur_day, journal)
                cur_day = today
            i += 1
            # Adaptive cadence: poll tighter while holding a book so we capture
            # realistic stop fills; relax to the idle interval when flat.
            sleep_s = poll_active if trader.legs else poll
            if (iterations is None or i < iterations) and sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        log.warning("interrupted — stopping XS paper loop")
    finally:
        _persist_new_stops(trader, written_stops)
        trader.save_state(STATE_FILE)
        _daily_summary(trader, cur_day, journal)
        _final(trader.metrics())
        journal.close()
    return 0


def _report(trader: XSPaperTrader) -> None:
    m = trader.metrics()
    log.info("[xs-paper] eq=%.2f ret=%+.2f%% dd=%.1f%% wkSharpe=%.2f legs=%d "
             "rebals=%d sat=%d stops=%d avgSlip=%+.2fpp",
             m["equity"], m["total_return"] * 100, m["max_drawdown"] * 100,
             m["weekly_sharpe"], len(trader.legs), m["n_rebalances"],
             m["n_sit_out"], m["n_stops"], m["avg_stop_slippage_pp"])


def _final(m: dict) -> None:
    print("\n" + "=" * 70)
    print("XS PAPER-FORWARD SUMMARY — realized vs the 1.41 / 21.8%-DD sim")
    print("=" * 70)
    print(f"  equity            {m['equity']:.2f}  ({m['total_return']:+.2%})")
    print(f"  max drawdown      {m['max_drawdown']:.1%}   (sim 21.8%, sleeve cap 12%)")
    print(f"  weekly Sharpe     {m['weekly_sharpe']:.2f}    (sim target 1.41)")
    print(f"  profit factor     {m['profit_factor']:.2f}    (sim 2.23)")
    print(f"  rebalances        {m['n_rebalances']} ({m['n_sit_out']} sat out on low dispersion)")
    print(f"  closed legs       {m['n_closed_legs']}")
    print("  --- THE fill validation ---")
    print(f"  stops fired       {m['n_stops']}")
    print(f"  assumed stop loss {m['assumed_stop_loss_pct']:.1f}%")
    print(f"  avg slippage      {m['avg_stop_slippage_pp']:+.2f}pp  "
          f"(0 = filled exactly at stop; negative = worse)")
    print(f"  worst slippage    {m['worst_stop_slippage_pp']:+.2f}pp")
    print("=" * 70)


def main() -> int:
    ap = argparse.ArgumentParser(description="XS momentum paper-forward (no real capital).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", default=True,
                      help="offline MockBinanceServer (default, safe)")
    mode.add_argument("--live-data", action="store_true", default=False,
                      help="real public klines from fapi.binance.com (read-only)")
    ap.add_argument("--iterations", type=int, default=None, help="ticks to run (default ∞)")
    ap.add_argument("--poll", type=float, default=900.0,
                    help="seconds between ticks while FLAT (default 900 = 15min)")
    ap.add_argument("--poll-active", type=float, default=120.0,
                    help="seconds between ticks while HOLDING a book (default 120) — "
                         "tighter cadence captures realistic stop fills")
    ap.add_argument("--equity", type=float, default=10_000.0, help="paper starting equity")
    args = ap.parse_args()
    setup_logging("INFO")
    _attach_file_log(LOG_FILE)        # persist everything to disk (guaranteed)

    if args.live_data:
        return run("https://fapi.binance.com", "/tmp/xs_paper_live",
                   default_universe(), args.iterations, args.poll, args.poll_active,
                   args.equity)

    from src.data.mock_binance import MockBinanceServer  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    # Mock generates synthetic klines per symbol — use a small fast universe.
    universe = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT"]
    server = MockBinanceServer()
    base_url = server.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            return run(base_url, tmp, universe, args.iterations or 5, 0.0, 0.0, args.equity)
    finally:
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
