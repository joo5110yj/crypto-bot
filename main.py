"""Main trading loop — wires every layer into the regime-adaptive bot.

Boot: config → client (time sync) → data/derivatives → analysis → risk → execution.
Each tick: refresh data, sync positions, update equity (+ kill-switch auto-trip),
manage open positions via the exit manager, then look for new entries gated by
the risk layer and sized by the position sizer.

Flags: --testnet (default), --live. Ctrl+C saves state but does NOT close
positions (let stops/exits do their job; the kill switch is the panic button).
"""
from __future__ import annotations

import argparse
import signal
import time

from src.analysis import indicators, signal_generator
from src.analysis.regime import detect_regime
from src.data.binance_client import BinanceAPIError, BinanceClient
from src.data.data_manager import DataManager
from src.data.derivatives_feed import DerivativesFeed
from src.execution.order_manager import OrderManager
from src.execution.position_tracker import PositionTracker
from src.models import Direction
from src.risk.exit_manager import ExitAction, ExitManager
from src.risk.kill_switch import KillSwitch
from src.risk.position_sizer import PositionSizer
from src.risk.risk_manager import RiskManager
from src.utils.config import load_config
from src.utils.trade_journal import TradeJournal
from src.utils.logger import get_logger, setup_logging

log = get_logger("main")


def _opposite_side(direction: Direction) -> str:
    return "SELL" if direction is Direction.LONG else "BUY"


class TradingBot:
    def __init__(self, live: bool = False, base_url: str | None = None,
                 api_key: str | None = None, api_secret: str | None = None):
        self.cfg = load_config(live=live)
        s = self.cfg.settings
        self.live = live
        self.timeframes = s.get("timeframes", ["5m", "15m", "1h", "4h"])
        self.leverage = int(s.get("max_leverage", 10))
        self.symbols = self.cfg.symbols
        self._running = False
        self._consecutive_errors = 0
        self._last_heartbeat = 0.0

        self.client = BinanceClient(
            api_key if api_key is not None else self.cfg.api_key,
            api_secret if api_secret is not None else self.cfg.api_secret,
            base_url or self.cfg.base_url,
            recv_window=s.get("recv_window_ms", 5000), proxy=self.cfg.proxy,
            max_retries=s.get("max_retries", 5),
            retry_base_delay=s.get("retry_base_delay_sec", 0.5))

        self.data = DataManager(self.client, self.timeframes,
                                cache_dir=s.get("data_cache_dir", "data_cache"))
        self.derivs = DerivativesFeed(self.client, s.get("funding_expensive_threshold", 0.0005))
        self.sizer = PositionSizer(s)
        self.exits = ExitManager(s)
        self.orders = OrderManager(self.client, s)
        self.tracker = PositionTracker(self.client, s, db_path=str(self.cfg.path("db_path"))
                                       if "db_path" in s else ":memory:")
        self.kill = KillSwitch(s, flag_path=self.cfg.path("kill_switch_flag")
                               if "kill_switch_flag" in s else ".kill_switch_active",
                               client=self.client)
        self.journal = TradeJournal(str(self.cfg.path("db_path"))
                                    if "db_path" in s else "data_cache/trade_journal.db")
        self.risk: RiskManager | None = None  # needs starting equity, set in boot()
        self._filters: dict[str, dict] = {}

    # ------------------------------------------------------------------ #
    def boot(self) -> None:
        log.info("Booting %s bot for %d symbols", "LIVE" if self.live else "TESTNET",
                 len(self.symbols))
        self.client.sync_time()
        if self.kill.is_active():
            raise SystemExit(f"Kill switch is active ({self.kill.reason()}). "
                             f"Clear it with scripts/kill.py --deactivate to trade.")
        self._filters = self._load_filters()
        equity = self._equity()
        self.risk = RiskManager(self.cfg.settings, majors=self.cfg.majors_for_correlation,
                                db_path=str(self.cfg.path("db_path")) if "db_path" in self.cfg.settings
                                else ":memory:", starting_equity=equity)
        for sym in self.symbols:
            self.data.update_all(sym)
        log.info("Boot complete. Equity=%.2f", equity)

    def _load_filters(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        try:
            info = self.client.get_exchange_info()
        except BinanceAPIError as exc:
            log.warning("Could not load exchange filters: %s", exc)
            return out
        for sym in info.get("symbols", []):
            f = {flt["filterType"]: flt for flt in sym.get("filters", [])}
            out[sym["symbol"]] = {
                "step_size": float(f.get("LOT_SIZE", {}).get("stepSize", 0) or 0),
                "min_qty": float(f.get("LOT_SIZE", {}).get("minQty", 0) or 0),
                "min_notional": float(f.get("MIN_NOTIONAL", {}).get("notional", 0) or 0),
            }
        return out

    def _equity(self) -> float:
        try:
            return self.client.get_usdt_balance()
        except BinanceAPIError as exc:
            log.error("Could not fetch balance: %s", exc)
            return 0.0

    # ------------------------------------------------------------------ #
    def tick(self) -> None:
        """One iteration of the main loop. Isolated so it can be tested."""
        for sym in self.symbols:
            self.data.update_all(sym)
        positions = self.tracker.sync()
        equity = self._equity()
        self.risk.update_equity(equity)

        # Kill-switch auto-trip on catastrophic conditions.
        if self.kill.check_auto_trip(self.risk.daily_drawdown, self.risk.drawdown_from_peak,
                                     self._consecutive_errors):
            self._running = False
            return

        self._manage_exits(positions)
        self._seek_entries(positions, equity)
        self._heartbeat(equity, positions)

    def _snapshots(self, symbol: str) -> dict | None:
        snaps = {}
        for tf in self.timeframes:
            df = self.data.get(symbol, tf)
            if len(df) < indicators.MIN_ROWS:
                return None
            try:
                snaps[tf] = indicators.calculate_all(df)
            except ValueError:
                return None
        return snaps

    def _manage_exits(self, positions: dict) -> None:
        for sym, pos in positions.items():
            snaps = self._snapshots(sym)
            if snaps is None:
                continue
            fr = self.derivs.get_funding(sym).rate
            regime = detect_regime(snaps, self.cfg.settings, funding_rate=fr).regime
            entry_snap = snaps.get(self.cfg.settings.get("entry_timeframe", "15m"))
            decision = self.exits.evaluate(pos, entry_snap, regime, fr,
                                           now_ms=int(time.time() * 1000),
                                           trailing=(pos.stop_price > 0))
            self._apply_exit(sym, pos, decision)

    def _apply_exit(self, sym, pos, decision) -> None:
        side = _opposite_side(pos.side)
        if decision.action is ExitAction.CLOSE:
            log.info("Exiting %s: %s", sym, decision.reason)
            self.orders.cancel_orders(sym)
            self.orders.close_position(sym, side, abs(pos.qty))
            self.exits.on_closed(sym)
            self.journal.record_trade(
                symbol=sym, side=pos.side.value, entry=pos.entry,
                exit=pos.mark_price or pos.entry, qty=abs(pos.qty),
                pnl=pos.unrealized_pnl, regime=None, funding_paid=pos.accrued_funding,
                exit_reason=decision.reason, opened_at=pos.opened_at,
                closed_at=int(time.time() * 1000))
        elif decision.action is ExitAction.PARTIAL_CLOSE:
            qty = abs(pos.qty) * decision.close_ratio
            log.info("Partial close %s %.4f: %s", sym, qty, decision.reason)
            self.orders.close_position(sym, side, qty)
        elif decision.action is ExitAction.UPDATE_STOP and decision.new_stop:
            log.info("Update stop %s -> %.4f: %s", sym, decision.new_stop, decision.reason)
            self.orders.cancel_orders(sym)
            self.client.place_stop_market(sym, side, decision.new_stop, close_position=True)

    def _seek_entries(self, positions: dict, equity: float) -> None:
        open_list = [{"symbol": s, "direction": p.side, "notional": p.notional}
                     for s, p in positions.items()]
        for sym in self.symbols:
            if sym in positions:
                continue
            snaps = self._snapshots(sym)
            if snaps is None:
                continue
            fr = self.derivs.get_funding(sym).rate
            regime = detect_regime(snaps, self.cfg.settings, funding_rate=fr)
            sig = signal_generator.generate_signal(
                sym, snaps, regime, funding_rate=fr, oi_bias=None,
                cfg=self.cfg.settings, tier=self.cfg.tier_of(sym))
            if sig is None:
                continue
            reg = sig.regime.value if sig.regime else None
            sizing = self.sizer.size(sig, equity * self.risk.size_multiplier(),
                                     leverage=self.leverage,
                                     symbol_filters=self._filters.get(sym, {}),
                                     tier=self.cfg.tier_of(sym))
            if not sizing.approved:
                log.debug("%s sizing rejected: %s", sym, sizing.reason)
                self.journal.record_signal(sym, sig.direction.value, sig.confidence,
                                           executed=False, reason=sizing.reason, regime=reg)
                continue
            ok, reason = self.risk.can_trade(sig, open_list, sizing.notional)
            if not ok:
                log.info("%s entry blocked: %s", sym, reason)
                self.journal.record_signal(sym, sig.direction.value, sig.confidence,
                                           executed=False, reason=reason, regime=reg)
                continue
            result = self.orders.execute_signal(sig, sizing.qty, self.leverage)
            self.journal.record_signal(sym, sig.direction.value, sig.confidence,
                                       executed=result.is_filled,
                                       reason="filled" if result.is_filled else (result.error or "rejected"),
                                       regime=reg)
            if result.is_filled:
                self.exits.register(self._mk_state(sig, result, sizing), sig.stop)
                open_list.append({"symbol": sym, "direction": sig.direction,
                                  "notional": sizing.notional})
                log.info("ENTERED %s %s qty=%s @ ~%.4f", sym, sig.direction.value,
                         sizing.qty, result.fill_price or sig.entry)

    @staticmethod
    def _mk_state(sig, result, sizing):
        from src.models import PositionState
        return PositionState(symbol=sig.symbol, side=sig.direction,
                             entry=result.fill_price or sig.entry, qty=sizing.qty,
                             liquidation_price=sizing.liquidation_price,
                             stop_price=sig.stop)

    def _heartbeat(self, equity: float, positions: dict) -> None:
        interval = self.cfg.settings.get("heartbeat_interval_sec", 300)
        now = time.time()
        if now - self._last_heartbeat >= interval:
            self._last_heartbeat = now
            log.info("[heartbeat] equity=%.2f open=%d dailyDD=%.1f%% peakDD=%.1f%%",
                     equity, len(positions), self.risk.daily_drawdown * 100,
                     self.risk.drawdown_from_peak * 100)
            st = self.journal.stats()
            self.journal.record_daily_summary(
                day=self.risk.day, equity=equity,
                pnl=equity - self.risk.day_start, n_trades=st.get("n_trades", 0),
                win_rate=st.get("win_rate", 0.0), max_drawdown=self.risk.drawdown_from_peak)

    # ------------------------------------------------------------------ #
    def run(self) -> None:
        self.boot()
        self._running = True
        signal.signal(signal.SIGINT, self._on_sigint)
        interval = self.cfg.settings.get("exit_check_interval_sec", 20)
        while self._running:
            try:
                self.tick()
                self._consecutive_errors = 0
            except BinanceAPIError as exc:
                self._handle_error("API error", exc)
            except Exception as exc:  # noqa: BLE001
                self._handle_error("unexpected error", exc)
            time.sleep(interval)
        log.info("Main loop stopped.")
        self.journal.close()
        self.client.close()

    def _handle_error(self, label: str, exc: Exception) -> None:
        self._consecutive_errors += 1
        log.error("%s (%d in a row): %s", label, self._consecutive_errors, exc)
        max_err = self.cfg.settings.get("max_consecutive_errors", 3)
        if self._consecutive_errors >= max_err:
            self.kill.activate(f"{self._consecutive_errors} consecutive main-loop errors")
            self._running = False

    def _on_sigint(self, *_):
        log.warning("Ctrl+C — stopping loop, saving state, NOT closing positions.")
        self._running = False


def main() -> int:
    parser = argparse.ArgumentParser(description="Regime-adaptive futures bot")
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--testnet", action="store_true", help="use testnet (default)")
    g.add_argument("--live", action="store_true", help="use live account")
    args = parser.parse_args()

    setup_logging("INFO", log_file="logs/bot.log")
    bot = TradingBot(live=args.live)
    bot.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
