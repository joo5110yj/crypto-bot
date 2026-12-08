"""Tests for OrderManager — uses a fake client (no network)."""
from __future__ import annotations

import pytest

from src.data.binance_client import BinanceAPIError
from src.execution.order_manager import OrderManager
from src.models import Direction, OrderStatus, TradeSignal


# --------------------------------------------------------------------------- #
# Fake client
# --------------------------------------------------------------------------- #

class FakeClient:
    """Records all calls; raises on demand."""

    def __init__(
        self,
        order_response: dict | None = None,
        raise_on: str | None = None,
        raise_exc: BinanceAPIError | None = None,
    ):
        self._order_resp = order_response or {
            "orderId": 123,
            "status": "FILLED",
            "avgPrice": "50000.00",
            "executedQty": "0.1",
        }
        self._raise_on = raise_on
        self._raise_exc = raise_exc or BinanceAPIError(-9999, "fake error", "/test")

        # Call logs
        self.leverages: list[tuple] = []
        self.margin_types: list[tuple] = []
        self.market_orders: list[tuple] = []
        self.stop_markets: list[tuple] = []
        self.take_profits: list[tuple] = []
        self.cancellations: list[str] = []

    def set_leverage(self, symbol, leverage):
        if self._raise_on == "set_leverage":
            raise self._raise_exc
        self.leverages.append((symbol, leverage))

    def set_margin_type(self, symbol, margin_type="ISOLATED"):
        if self._raise_on == "set_margin_type":
            raise self._raise_exc
        self.margin_types.append((symbol, margin_type))

    def place_market_order(self, symbol, side, quantity, reduce_only=False):
        if self._raise_on == "place_market_order":
            raise self._raise_exc
        self.market_orders.append((symbol, side, quantity, reduce_only))
        return self._order_resp

    def place_stop_market(self, symbol, side, stop_price, quantity=None,
                          close_position=True):
        if self._raise_on == "place_stop_market":
            raise self._raise_exc
        self.stop_markets.append((symbol, side, stop_price, close_position))

    def place_take_profit_market(self, symbol, side, stop_price, quantity=None,
                                 close_position=True):
        if self._raise_on == "place_take_profit_market":
            raise self._raise_exc
        self.take_profits.append((symbol, side, stop_price, close_position))

    def cancel_all(self, symbol):
        if self._raise_on == "cancel_all":
            raise self._raise_exc
        self.cancellations.append(symbol)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

CFG = {}

def _long_signal(tp=None):
    return TradeSignal(
        symbol="BTCUSDT",
        direction=Direction.LONG,
        entry=50_000.0,
        stop=48_000.0,
        confidence=70.0,
        tp=tp,
    )

def _short_signal(tp=None):
    return TradeSignal(
        symbol="ETHUSDT",
        direction=Direction.SHORT,
        entry=3_000.0,
        stop=3_200.0,
        confidence=65.0,
        tp=tp,
    )


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def test_long_entry_correct_call_sequence():
    """LONG signal → set_leverage, set_margin_type, BUY market, SELL stop-market."""
    client = FakeClient()
    om = OrderManager(client, CFG)
    signal = _long_signal()
    result = om.execute_signal(signal, qty=0.1, leverage=10)

    # Correct call order / args
    assert client.leverages == [("BTCUSDT", 10)]
    assert client.margin_types == [("BTCUSDT", "ISOLATED")]
    assert len(client.market_orders) == 1
    sym, side, qty, ro = client.market_orders[0]
    assert sym == "BTCUSDT" and side == "BUY" and qty == 0.1 and ro is False

    # Protective stop on opposite side
    assert len(client.stop_markets) == 1
    ssym, sside, stop_price, cp = client.stop_markets[0]
    assert ssym == "BTCUSDT" and sside == "SELL"
    assert stop_price == signal.stop
    assert cp is True

    # No TP for a trend signal
    assert client.take_profits == []

    # Result
    assert result.is_filled
    assert result.order_id == "123"
    assert result.fill_price == pytest.approx(50_000.0)
    assert result.qty == pytest.approx(0.1)


def test_short_entry_uses_sell_buy_sides():
    """SHORT signal → BUY market order, BUY protective stop is wrong; must be BUY stop."""
    client = FakeClient(order_response={
        "orderId": 456,
        "status": "FILLED",
        "avgPrice": "3000.00",
        "executedQty": "1.0",
    })
    om = OrderManager(client, CFG)
    signal = _short_signal()
    result = om.execute_signal(signal, qty=1.0, leverage=5)

    _, entry_side, _, _ = client.market_orders[0]
    assert entry_side == "SELL"

    _, stop_side, _, _ = client.stop_markets[0]
    assert stop_side == "BUY"

    assert result.is_filled


def test_meanrev_signal_with_tp_attaches_tp_order():
    """Mean-reversion signal (tp set) → TP order placed after stop."""
    client = FakeClient()
    om = OrderManager(client, CFG)
    signal = _long_signal(tp=51_000.0)
    om.execute_signal(signal, qty=0.1, leverage=10)

    assert len(client.take_profits) == 1
    tpsym, tpside, tp_price, cp = client.take_profits[0]
    assert tpsym == "BTCUSDT"
    assert tpside == "SELL"
    assert tp_price == 51_000.0
    assert cp is True


def test_rejection_on_insufficient_margin_returns_rejected_result():
    """BinanceAPIError -2019 (insufficient margin) → REJECTED, no crash."""
    exc = BinanceAPIError(-2019, "insufficient margin", "/fapi/v1/order")
    client = FakeClient(raise_on="place_market_order", raise_exc=exc)
    om = OrderManager(client, CFG)
    result = om.execute_signal(_long_signal(), qty=0.1, leverage=10)

    assert result.is_rejected
    assert "insufficient margin" in (result.error or "").lower()


def test_rejection_on_generic_api_error():
    """Any BinanceAPIError on entry → REJECTED OrderResult."""
    exc = BinanceAPIError(-1100, "bad parameter", "/fapi/v1/order")
    client = FakeClient(raise_on="place_market_order", raise_exc=exc)
    om = OrderManager(client, CFG)
    result = om.execute_signal(_long_signal(), qty=0.5, leverage=20)

    assert result.is_rejected
    assert result.error is not None


def test_close_position_sends_reduce_only_market_order():
    """close_position dispatches a reduce-only market order and returns filled."""
    client = FakeClient(order_response={
        "orderId": 789,
        "status": "FILLED",
        "avgPrice": "49000.00",
        "executedQty": "0.1",
    })
    om = OrderManager(client, CFG)
    result = om.close_position("BTCUSDT", "SELL", 0.1)

    assert len(client.market_orders) == 1
    sym, side, qty, ro = client.market_orders[0]
    assert sym == "BTCUSDT" and side == "SELL" and qty == 0.1 and ro is True
    assert result.is_filled


def test_cancel_orders_calls_cancel_all():
    """cancel_orders delegates to client.cancel_all and returns True."""
    client = FakeClient()
    om = OrderManager(client, CFG)
    ok = om.cancel_orders("BTCUSDT")
    assert ok is True
    assert "BTCUSDT" in client.cancellations


def test_invalid_qty_returns_rejected_without_calling_client():
    """Zero / negative qty must be rejected before touching the exchange."""
    client = FakeClient()
    om = OrderManager(client, CFG)
    result = om.execute_signal(_long_signal(), qty=0.0, leverage=10)
    assert result.is_rejected
    assert client.leverages == []   # no exchange calls made
