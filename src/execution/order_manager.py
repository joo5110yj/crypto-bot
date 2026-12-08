"""Order manager — translates a TradeSignal + approved qty into live exchange orders.

Sequence for every entry:
  1. set_leverage(symbol, leverage)
  2. set_margin_type(symbol, "ISOLATED")
  3. place_market_order(symbol, side, qty)   → entry fill
  4. place_stop_market(symbol, opp_side, stop_price, close_position=True)
  5. [mean-rev only] place_take_profit_market(symbol, opp_side, tp, close_position=True)

Any BinanceAPIError is caught, logged, and returned as a REJECTED OrderResult so
the caller never crashes from a transient exchange error.
"""
from __future__ import annotations

import time
from typing import Any

from src.data.binance_client import BinanceAPIError
from src.models import Direction, OrderResult, OrderStatus, TradeSignal
from src.utils.logger import get_logger

log = get_logger("order_manager")

# Error codes that warrant a specific warning message but are still non-fatal.
_ERR_INSUFFICIENT_MARGIN = -2019
_ERR_MIN_NOTIONAL = -4164   # min notional not met
_ERR_REDUCE_ONLY = -2022    # reduce-only order would increase position


class OrderManager:
    """Translates approved signals into Binance USDT-M Futures orders.

    Args:
        client: A BinanceClient (or compatible fake) instance.
        cfg:    Bot configuration dict (currently unused, reserved for future
                order-type overrides or slippage guards).
    """

    def __init__(self, client: Any, cfg: dict) -> None:
        if client is None:
            raise ValueError("client must not be None")
        self.client = client
        self.cfg = cfg

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def execute_signal(
        self, signal: TradeSignal, qty: float, leverage: int
    ) -> OrderResult:
        """Open a position for *signal* with *qty* contracts at *leverage*x.

        Returns an OrderResult whose .is_filled indicates success. On any
        BinanceAPIError the error message is captured and REJECTED is returned.
        """
        if qty <= 0:
            return self._rejected(signal.symbol, "qty must be positive")
        if leverage < 1:
            return self._rejected(signal.symbol, "leverage must be >= 1")

        symbol = signal.symbol
        side = "BUY" if signal.direction is Direction.LONG else "SELL"
        opp_side = "SELL" if signal.direction is Direction.LONG else "BUY"

        # ── 1. Configure leverage & margin mode ──────────────────────────
        try:
            self.client.set_leverage(symbol, leverage)
        except BinanceAPIError as exc:
            log.error("set_leverage failed for %s: %s", symbol, exc)
            return self._rejected(symbol, str(exc))

        try:
            self.client.set_margin_type(symbol, "ISOLATED")
        except BinanceAPIError as exc:
            log.error("set_margin_type failed for %s: %s", symbol, exc)
            return self._rejected(symbol, str(exc))

        # ── 2. Entry market order ─────────────────────────────────────────
        try:
            raw = self.client.place_market_order(symbol, side, qty)
        except BinanceAPIError as exc:
            self._log_entry_error(symbol, exc)
            return self._rejected(symbol, exc.msg)

        result = self._parse_order(raw, symbol)
        if result.is_rejected:
            return result

        # ── 3. Protective stop-loss ───────────────────────────────────────
        try:
            self.client.place_stop_market(
                symbol, opp_side, stop_price=signal.stop, close_position=True
            )
        except BinanceAPIError as exc:
            log.error(
                "Stop-loss placement failed for %s (position open, manual intervention "
                "required!): %s",
                symbol, exc,
            )
            # Position is open but unprotected — still return the fill so
            # caller can handle; error is appended to the result.
            result.error = f"SL placement failed: {exc.msg}"

        # ── 4. Take-profit (mean-reversion signals only) ─────────────────
        if signal.tp is not None:
            try:
                self.client.place_take_profit_market(
                    symbol, opp_side, stop_price=signal.tp, close_position=True
                )
            except BinanceAPIError as exc:
                log.error("TP placement failed for %s: %s", symbol, exc)
                if result.error:
                    result.error += f"; TP placement failed: {exc.msg}"
                else:
                    result.error = f"TP placement failed: {exc.msg}"

        log.info(
            "Executed %s %s qty=%.4f fill=%.4f lev=%dx stop=%.4f tp=%s",
            symbol, signal.direction.value, result.qty, result.fill_price,
            leverage, signal.stop, signal.tp,
        )
        return result

    def close_position(self, symbol: str, side: str, qty: float) -> OrderResult:
        """Market close of an open position (reduce-only).

        Args:
            symbol: e.g. "BTCUSDT"
            side:   "BUY" to close a SHORT, "SELL" to close a LONG.
            qty:    Absolute quantity to close.
        """
        if not symbol:
            return self._rejected(symbol or "", "symbol must not be empty")
        if qty <= 0:
            return self._rejected(symbol, "qty must be positive")
        if side not in ("BUY", "SELL"):
            return self._rejected(symbol, f"invalid side: {side!r}")

        try:
            raw = self.client.place_market_order(symbol, side, qty, reduce_only=True)
            result = self._parse_order(raw, symbol)
            log.info("Closed position %s %s qty=%.4f", symbol, side, qty)
            return result
        except BinanceAPIError as exc:
            log.error("close_position failed for %s: %s", symbol, exc)
            return self._rejected(symbol, exc.msg)

    def cancel_orders(self, symbol: str) -> bool:
        """Cancel all open orders for *symbol*. Returns True on success."""
        if not symbol:
            log.warning("cancel_orders called with empty symbol")
            return False
        try:
            self.client.cancel_all(symbol)
            log.info("Cancelled all orders for %s", symbol)
            return True
        except BinanceAPIError as exc:
            log.error("cancel_orders failed for %s: %s", symbol, exc)
            return False

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse_order(raw: dict, symbol: str) -> OrderResult:
        """Build an OrderResult from a raw Binance order response dict."""
        status_str = raw.get("status", "NEW")
        try:
            status = OrderStatus(status_str)
        except ValueError:
            status = OrderStatus.NEW

        fill_price = float(raw.get("avgPrice") or 0)
        qty = float(raw.get("executedQty") or 0)

        # Fee extraction — cumQuote is the filled notional; Binance doesn't
        # return a direct fee field on order response but some paths do.
        fees = float(raw.get("commission") or raw.get("cumFee") or 0)

        return OrderResult(
            order_id=str(raw.get("orderId", "")),
            symbol=symbol,
            status=status,
            fill_price=fill_price,
            qty=qty,
            fees=fees,
        )

    @staticmethod
    def _rejected(symbol: str, reason: str) -> OrderResult:
        return OrderResult(
            order_id="",
            symbol=symbol,
            status=OrderStatus.REJECTED,
            error=reason,
        )

    @staticmethod
    def _log_entry_error(symbol: str, exc: BinanceAPIError) -> None:
        if exc.code == _ERR_INSUFFICIENT_MARGIN:
            log.error(
                "Insufficient margin for %s (code %d): %s — check balance / leverage.",
                symbol, exc.code, exc.msg,
            )
        elif exc.code == _ERR_MIN_NOTIONAL:
            log.error(
                "Order below min notional for %s (code %d): %s.",
                symbol, exc.code, exc.msg,
            )
        elif exc.code == _ERR_REDUCE_ONLY:
            log.warning(
                "Reduce-only violation for %s (code %d): %s.",
                symbol, exc.code, exc.msg,
            )
        else:
            log.error(
                "Entry order rejected for %s (code %d): %s",
                symbol, exc.code, exc.msg,
            )
