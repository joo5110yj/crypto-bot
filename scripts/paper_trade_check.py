"""Paper-trading harness for the Binance USDT-M Futures bot.

Runs the real strategy + risk pipeline against market data (live public or
offline mock) but **simulates** fills — no real orders, no API keys needed.
Goal: validate live plumbing before enabling real paper trading.

Usage::

    # Offline (default, safe):
    python scripts/paper_trade_check.py --mock --iterations 3

    # Against real public klines (no keys needed, read-only):
    python scripts/paper_trade_check.py --live-data --iterations 5
"""
from __future__ import annotations

import argparse
import time
from typing import Any, Optional

from src.analysis import indicators, signal_generator
from src.analysis.regime import detect_regime
from src.data.binance_client import BinanceClient
from src.data.data_manager import DataManager
from src.data.derivatives_feed import DerivativesFeed
from src.models import Direction, PositionState
from src.risk.exit_manager import ExitAction, ExitDecision, ExitManager
from src.risk.position_sizer import PositionSizer
from src.risk.risk_manager import RiskManager
from src.utils.config import load_config
from src.utils.logger import get_logger, setup_logging

log = get_logger("paper_trader")

# Taker fee applied to every simulated fill (open + close).
_DEFAULT_TAKER_FEE = 0.0004


def _sign(direction: Direction) -> int:
    return direction.sign


def _realized_pnl(pos: dict, exit_price: float, qty: float, fee: float) -> float:
    """PnL for closing `qty` of `pos` at `exit_price`, net of taker fee."""
    side: Direction = pos["side"]
    entry: float = pos["entry"]
    gross = (exit_price - entry) * _sign(side) * qty
    fees = (entry + exit_price) * qty * fee  # open + close leg fees
    return gross - fees


class PaperTrader:
    """Self-contained paper-trading loop.

    Portfolio accounting
    --------------------
    - ``equity``: starts at ``starting_equity``; adjusted on every close.
    - ``positions``: ``{symbol: dict}`` of open paper positions.
    - ``closed_trades``: list of dicts, each a completed paper trade.

    Invariant (checked by the test suite)::

        equity == starting_equity + sum(t["pnl"] for t in closed_trades)
                  + sum(unrealized_pnl for all open positions)

    The ``+unrealized`` term is mark-to-market only (not cashed out yet); the
    strict cash invariant is::

        equity == starting_equity + sum(realized pnl)
    """

    def __init__(
        self,
        base_url: str,
        starting_equity: float = 10_000.0,
        cache_dir: str = "/tmp/paper_cache",
        symbols: list[str] | None = None,
        settings: dict[str, Any] | None = None,
        timeframes: list[str] | None = None,
    ) -> None:
        """
        Args:
            base_url:         BinanceClient base URL (mock or live public).
            starting_equity:  Paper account starting balance in USDT.
            cache_dir:        Directory for DataManager parquet cache.
            symbols:          Override instrument list (default: from config).
            settings:         Override settings dict (default: from config file).
            timeframes:       Override timeframes (default: from settings).
        """
        self._cfg = load_config()
        self._settings: dict[str, Any] = settings if settings is not None else self._cfg.settings
        self._taker_fee: float = float(self._settings.get("taker_fee", _DEFAULT_TAKER_FEE))

        self.starting_equity: float = starting_equity
        self.equity: float = starting_equity

        # {symbol: dict(side, entry, qty, stop, tp, trailing, opened_at, liq, regime)}
        self.positions: dict[str, dict] = {}
        self.closed_trades: list[dict] = []

        tfs: list[str] = timeframes or self._settings.get("timeframes", ["5m", "15m", "1h", "4h"])
        self._entry_tf: str = self._settings.get("entry_timeframe", "15m")

        client = BinanceClient("paper-key", "paper-secret", base_url,
                               max_retries=2, retry_base_delay=0.1)
        self._data = DataManager(client, tfs, cache_dir=cache_dir, max_candles=500)
        self._derivs = DerivativesFeed(client)
        self._sizer = PositionSizer(self._settings)
        self._exits = ExitManager(self._settings)
        self._risk = RiskManager(self._settings,
                                 majors=self._cfg.majors_for_correlation,
                                 db_path=":memory:",
                                 starting_equity=starting_equity)

        self._symbols: list[str] = symbols or self._cfg.symbols
        self._leverage: int = int(self._settings.get("max_leverage", 10))
        self._filters: dict[str, dict] = {}

        # Optional journal (lazy import — don't fail if module absent or untested).
        self._journal: Any = None
        try:
            from src.utils.trade_journal import TradeJournal  # noqa: PLC0415
            self._journal = TradeJournal(db_path=":memory:")
            log.debug("TradeJournal wired in paper-trade mode")
        except Exception:  # noqa: BLE001
            pass

        log.info("PaperTrader init: equity=%.2f symbols=%s", starting_equity, self._symbols)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _build_snapshots(self, symbol: str) -> dict | None:
        """Return {tf: IndicatorSnapshot} or None when data is insufficient."""
        snaps: dict = {}
        for tf in self._data.timeframes:
            df = self._data.get(symbol, tf)
            if len(df) < indicators.MIN_ROWS:
                log.debug("Insufficient data for %s %s (%d rows)", symbol, tf, len(df))
                return None
            try:
                snaps[tf] = indicators.calculate_all(df)
            except ValueError as exc:
                log.debug("Indicator error %s %s: %s", symbol, tf, exc)
                return None
        return snaps

    def _mark_price(self, symbol: str) -> float:
        """Latest close price from the entry timeframe as the mark price."""
        df = self._data.get(symbol, self._entry_tf)
        if df.empty:
            return 0.0
        return float(df.iloc[-1]["close"])

    def _latest_bar(self, symbol: str) -> dict:
        """Return the latest bar's high/low/close for intrabar stop simulation."""
        df = self._data.get(symbol, self._entry_tf)
        if df.empty:
            return {"high": 0.0, "low": 0.0, "close": 0.0}
        row = df.iloc[-1]
        return {"high": float(row["high"]), "low": float(row["low"]),
                "close": float(row["close"])}

    def _pos_to_state(self, symbol: str, mark: float) -> PositionState:
        """Convert paper position dict → PositionState for exit_manager."""
        p = self.positions[symbol]
        side = p["side"]
        entry = p["entry"]
        qty = p["qty"]
        pnl = (mark - entry) * _sign(side) * qty
        return PositionState(
            symbol=symbol,
            side=side,
            entry=entry,
            qty=qty,
            mark_price=mark,
            unrealized_pnl=pnl,
            stop_price=float(p.get("stop", 0.0)),
            liquidation_price=float(p.get("liq", 0.0)),
            opened_at=int(p.get("opened_at", 0)),
        )

    def _close_position(self, symbol: str, exit_price: float,
                        close_ratio: float = 1.0, reason: str = "") -> None:
        """Realize PnL for closing ``close_ratio`` of the paper position."""
        if symbol not in self.positions:
            return
        p = self.positions[symbol]
        full_qty: float = p["qty"]
        close_qty = full_qty * close_ratio
        pnl = _realized_pnl(p, exit_price, close_qty, self._taker_fee)
        self.equity += pnl

        trade_rec = {
            "symbol": symbol,
            "side": p["side"].value,
            "entry": p["entry"],
            "exit": exit_price,
            "qty": close_qty,
            "pnl": pnl,
            "reason": reason,
            "opened_at": p.get("opened_at", 0),
            "closed_at": int(time.time() * 1000),
        }
        self.closed_trades.append(trade_rec)
        log.info("PAPER CLOSE %s %s %.4f @ %.4f | pnl=%.2f | %s",
                 symbol, p["side"].value, close_qty, exit_price, pnl, reason)

        if close_ratio >= 1.0:
            del self.positions[symbol]
            self._exits.on_closed(symbol)
        else:
            # Partial close: reduce qty.
            p["qty"] = full_qty - close_qty

        if self._journal:
            try:
                self._journal.record_trade(
                    symbol=symbol,
                    side=trade_rec["side"],
                    entry=trade_rec["entry"],
                    exit=exit_price,
                    qty=close_qty,
                    pnl=pnl,
                    regime=str(p.get("regime", "")),
                    funding_paid=0.0,
                    exit_reason=reason,
                    opened_at=trade_rec["opened_at"],
                    closed_at=trade_rec["closed_at"],
                )
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ #
    # Tick — one iteration of the paper loop
    # ------------------------------------------------------------------ #

    def tick(self) -> None:
        """Run one paper-trade iteration across all symbols.

        For each symbol:
          1. Update market data.
          2. Open paper positions: mark-to-market, run ExitManager, simulate
             intrabar stop/TP hits, and realize PnL on close decisions.
          3. Flat symbols: build indicator snapshots, detect regime, generate
             signal, size + gate, then open a paper position filled at mark.
        """
        self._risk.update_equity(self.equity)

        for symbol in self._symbols:
            try:
                self._data.update_all(symbol)
            except Exception as exc:  # noqa: BLE001
                log.warning("Data update failed %s: %s", symbol, exc)
                continue

            if symbol in self.positions:
                self._manage_open_position(symbol)
            else:
                self._seek_entry(symbol)

    def _manage_open_position(self, symbol: str) -> None:
        """Mark-to-market, intrabar stop simulation, and exit evaluation."""
        p = self.positions[symbol]
        mark = self._mark_price(symbol)
        if mark <= 0:
            return

        bar = self._latest_bar(symbol)
        stop: float = float(p.get("stop", 0.0))
        side: Direction = p["side"]

        # --- intrabar stop simulation ---
        stop_hit = (stop > 0 and side is Direction.LONG and bar["low"] <= stop) or \
                   (stop > 0 and side is Direction.SHORT and bar["high"] >= stop)
        if stop_hit:
            exit_px = stop  # fill exactly at stop (pessimistic but simple)
            self._close_position(symbol, exit_px, reason="stop_hit")
            return

        # --- intrabar TP simulation ---
        tp: Optional[float] = p.get("tp")
        if tp and tp > 0:
            tp_hit = (side is Direction.LONG and bar["high"] >= tp) or \
                     (side is Direction.SHORT and bar["low"] <= tp)
            if tp_hit:
                self._close_position(symbol, tp, reason="tp_hit")
                return

        # --- ExitManager evaluation ---
        snaps = self._build_snapshots(symbol)
        if snaps is None:
            return
        entry_snap = snaps.get(self._entry_tf)
        if entry_snap is None:
            return

        fr = self._derivs.get_funding(symbol).rate
        regime_state = detect_regime(snaps, self._settings, funding_rate=fr)
        pos_state = self._pos_to_state(symbol, mark)

        decision: ExitDecision = self._exits.evaluate(
            pos_state, entry_snap, regime_state.regime, fr,
            now_ms=int(time.time() * 1000),
            trailing=bool(p.get("trailing", True)),
            tp=p.get("tp"),
        )

        if decision.action is ExitAction.CLOSE:
            self._close_position(symbol, mark, reason=decision.reason)
        elif decision.action is ExitAction.PARTIAL_CLOSE and decision.close_ratio > 0:
            self._close_position(symbol, mark,
                                 close_ratio=decision.close_ratio,
                                 reason=decision.reason)
        elif decision.action is ExitAction.UPDATE_STOP and decision.new_stop:
            p["stop"] = decision.new_stop
            log.debug("PAPER STOP UPDATE %s -> %.4f (%s)",
                      symbol, decision.new_stop, decision.reason)

    def _seek_entry(self, symbol: str) -> None:
        """Build analysis pipeline and open a paper position if all gates pass."""
        snaps = self._build_snapshots(symbol)
        if snaps is None:
            return

        fr = self._derivs.get_funding(symbol).rate
        regime_state = detect_regime(snaps, self._settings, funding_rate=fr)
        tier = self._cfg.tier_of(symbol)

        signal = signal_generator.generate_signal(
            symbol, snaps, regime_state,
            funding_rate=fr, oi_bias=None,
            cfg=self._settings, tier=tier,
        )
        if signal is None:
            return

        if self._journal:
            try:
                self._journal.record_signal(
                    symbol=symbol,
                    direction=signal.direction.value,
                    confidence=signal.confidence,
                    executed=False,  # updated below if approved
                    reason="; ".join(signal.reasons) if signal.reasons else "signal",
                    regime=signal.regime.value if signal.regime else None,
                )
            except Exception:  # noqa: BLE001
                pass

        sizing = self._sizer.size(
            signal, self.equity * self._risk.size_multiplier(),
            leverage=self._leverage,
            symbol_filters=self._filters.get(symbol, {}),
            tier=tier,
        )
        if not sizing.approved:
            log.debug("Sizing rejected %s: %s", symbol, sizing.reason)
            return

        open_list = [
            {"symbol": s, "direction": p["side"], "notional": p["qty"] * p["entry"]}
            for s, p in self.positions.items()
        ]
        ok, reason = self._risk.can_trade(signal, open_list, sizing.notional)
        if not ok:
            log.info("Risk blocked %s: %s", symbol, reason)
            return

        # Simulate fill at latest mark price.
        fill_price = self._mark_price(symbol)
        if fill_price <= 0:
            fill_price = signal.entry

        self.positions[symbol] = {
            "side": signal.direction,
            "entry": fill_price,
            "qty": sizing.qty,
            "stop": signal.stop,
            "tp": signal.tp,
            "trailing": signal.trailing_flag,
            "opened_at": int(time.time() * 1000),
            "liq": sizing.liquidation_price,
            "regime": regime_state.regime.value,
        }

        # Register with ExitManager.
        pos_state = self._pos_to_state(symbol, fill_price)
        self._exits.register(pos_state, signal.stop)

        log.info("PAPER OPEN %s %s qty=%.4f @ %.4f stop=%.4f",
                 symbol, signal.direction.value, sizing.qty, fill_price, signal.stop)

    # ------------------------------------------------------------------ #
    # Run loop
    # ------------------------------------------------------------------ #

    def run(self, iterations: Optional[int] = None, sleep_sec: float = 20.0) -> None:
        """Execute the paper-trading loop.

        Args:
            iterations: Number of ticks to run (``None`` = infinite).
            sleep_sec:  Seconds to wait between ticks (ignored in test mode
                        when ``iterations`` is set — caller controls timing).
        """
        i = 0
        log.info("PaperTrader starting. iterations=%s sleep=%.1fs",
                 iterations if iterations is not None else "∞", sleep_sec)
        try:
            while iterations is None or i < iterations:
                self.tick()
                self._print_summary()
                i += 1
                if iterations is None or i < iterations:
                    time.sleep(sleep_sec)
        except KeyboardInterrupt:
            log.warning("KeyboardInterrupt — stopping paper loop.")
        log.info("PaperTrader stopped after %d tick(s). Final equity=%.2f", i, self.equity)

    def _print_summary(self) -> None:
        """Log a concise P&L snapshot."""
        n_closed = len(self.closed_trades)
        n_wins = sum(1 for t in self.closed_trades if t["pnl"] > 0)
        win_rate = (n_wins / n_closed * 100) if n_closed else 0.0
        log.info("[paper-summary] equity=%.2f open=%d closed=%d realized=%.2f win_rate=%.0f%%",
                 self.equity, len(self.positions), n_closed, self.realized_pnl(), win_rate)

    # ------------------------------------------------------------------ #
    # Portfolio accounting helper (used by tests)
    # ------------------------------------------------------------------ #

    def unrealized_pnl(self) -> float:
        """Sum of mark-to-market PnL across all open positions."""
        return sum(
            (self._mark_price(s) - p["entry"]) * _sign(p["side"]) * p["qty"]
            for s, p in self.positions.items()
            if self._mark_price(s) > 0
        )

    def realized_pnl(self) -> float:
        """Sum of all closed-trade PnL (after fees)."""
        return sum(t["pnl"] for t in self.closed_trades)


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #

def main() -> int:
    """Command-line interface for the paper-trading harness."""
    setup_logging("INFO")
    parser = argparse.ArgumentParser(
        description="Paper-trade harness — simulates fills, no real orders."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--mock", action="store_true", default=True,
        help="Use offline MockBinanceServer (default, safe).",
    )
    mode.add_argument(
        "--live-data", action="store_true", default=False,
        help="Use real public klines from fapi.binance.com (no keys needed).",
    )
    parser.add_argument(
        "--iterations", type=int, default=None,
        help="Number of ticks to run (omit for infinite loop).",
    )
    parser.add_argument(
        "--sleep", type=float, default=20.0,
        help="Seconds between ticks (default 20).",
    )
    args = parser.parse_args()

    if args.live_data:
        trader = PaperTrader(
            base_url="https://fapi.binance.com",
            cache_dir="/tmp/paper_cache_live",
        )
        trader.run(iterations=args.iterations, sleep_sec=args.sleep)
    else:
        # Default: fully offline mock (no network).
        from src.data.mock_binance import MockBinanceServer  # noqa: PLC0415
        import tempfile  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as tmpdir:
            server = MockBinanceServer()
            base_url = server.start()
            try:
                trader = PaperTrader(base_url=base_url, cache_dir=tmpdir)
                trader.run(iterations=args.iterations, sleep_sec=args.sleep)
            finally:
                server.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
