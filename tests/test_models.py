"""Tests for the shared interface in src/models.py.

These dataclasses cross every module boundary, so their validation is the one
thing in Phase 1 worth locking down with tests.
"""
import pytest

from src.models import (
    Direction,
    OrderResult,
    OrderStatus,
    PositionState,
    Regime,
    RegimeState,
    TradeSignal,
)


class TestDirection:
    def test_opposite(self):
        assert Direction.LONG.opposite is Direction.SHORT
        assert Direction.SHORT.opposite is Direction.LONG

    def test_sign(self):
        assert Direction.LONG.sign == 1
        assert Direction.SHORT.sign == -1


class TestTradeSignal:
    def test_valid_long(self):
        sig = TradeSignal("BTCUSDT", Direction.LONG, entry=100, stop=95, confidence=70)
        assert sig.risk_per_unit == 5
        assert sig.direction is Direction.LONG

    def test_string_direction_coerced(self):
        sig = TradeSignal("BTCUSDT", "SHORT", entry=100, stop=105, confidence=70)
        assert sig.direction is Direction.SHORT

    def test_long_stop_above_entry_rejected(self):
        with pytest.raises(ValueError, match="LONG stop"):
            TradeSignal("BTCUSDT", Direction.LONG, entry=100, stop=105, confidence=70)

    def test_short_stop_below_entry_rejected(self):
        with pytest.raises(ValueError, match="SHORT stop"):
            TradeSignal("BTCUSDT", Direction.SHORT, entry=100, stop=95, confidence=70)

    def test_confidence_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="confidence"):
            TradeSignal("BTCUSDT", Direction.LONG, entry=100, stop=95, confidence=150)

    def test_negative_price_rejected(self):
        with pytest.raises(ValueError, match="positive"):
            TradeSignal("BTCUSDT", Direction.LONG, entry=-1, stop=-2, confidence=70)

    def test_trend_signal_has_no_tp(self):
        sig = TradeSignal("ETHUSDT", Direction.LONG, entry=100, stop=95,
                          confidence=80, trailing_flag=True)
        assert sig.tp is None
        assert sig.trailing_flag is True


class TestRegimeState:
    def test_tradeable(self):
        assert RegimeState(Regime.TRENDING, 80).is_tradeable
        assert RegimeState(Regime.RANGING, 50).is_tradeable
        assert not RegimeState(Regime.CHAOTIC, 90).is_tradeable

    def test_strength_validated(self):
        with pytest.raises(ValueError):
            RegimeState(Regime.TRENDING, 101)

    def test_negative_candles_rejected(self):
        with pytest.raises(ValueError):
            RegimeState(Regime.TRENDING, 50, since_n_candles=-1)


class TestOrderResult:
    def test_filled(self):
        r = OrderResult("123", "BTCUSDT", OrderStatus.FILLED, fill_price=100, qty=1)
        assert r.is_filled and not r.is_rejected

    def test_rejected(self):
        r = OrderResult("0", "BTCUSDT", "REJECTED", error="insufficient margin")
        assert r.is_rejected and not r.is_filled


class TestPositionState:
    def test_notional_uses_mark_then_entry(self):
        p = PositionState("BTCUSDT", Direction.LONG, entry=100, qty=2)
        assert p.notional == 200  # falls back to entry when no mark
        p.mark_price = 110
        assert p.notional == 220

    def test_liquidation_distance(self):
        p = PositionState("BTCUSDT", Direction.LONG, entry=100, qty=1,
                          liquidation_price=90, mark_price=100)
        assert p.liquidation_distance_pct() == pytest.approx(0.10)

    def test_liquidation_distance_zero_when_unset(self):
        p = PositionState("BTCUSDT", Direction.LONG, entry=100, qty=1)
        assert p.liquidation_distance_pct() == 0.0
