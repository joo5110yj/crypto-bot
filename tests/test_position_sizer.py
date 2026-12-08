"""Tests for the fixed-risk position sizer and liquidation-buffer guard."""
from src.models import Direction, Regime, TradeSignal
from src.risk.position_sizer import PositionSizer, liquidation_price

CFG = {"risk_percent": 1.0, "risk_percent_hard_cap": 2.0, "tier2_risk_divisor": 2,
       "liquidation_buffer_pct": 0.60, "max_leverage": 10}

FILTERS = {"step_size": 0.001, "min_qty": 0.001, "min_notional": 5.0}


def _sig(entry=100.0, stop=98.0, direction=Direction.LONG, tier=1):
    return TradeSignal("BTCUSDT", direction, entry=entry, stop=stop,
                       confidence=70, regime=Regime.TRENDING, tier=tier)


def test_basic_sizing():
    s = PositionSizer(CFG)
    r = s.size(_sig(), equity=10_000, leverage=10, symbol_filters=FILTERS)
    assert r.approved
    # risk_amount = 1% of 10k = 100; risk/unit = 2 -> qty = 50 (rounded to step)
    assert r.risk_amount == 100.0
    assert abs(r.qty - 50.0) < 1e-6
    assert r.notional == r.qty * 100.0


def test_tier2_halves_risk():
    s = PositionSizer(CFG)
    r = s.size(_sig(tier=2), equity=10_000, leverage=10, symbol_filters=FILTERS)
    assert r.approved
    assert r.risk_amount == 50.0      # half of tier-1
    assert abs(r.qty - 25.0) < 1e-6


def test_liquidation_buffer_rejects_far_stop():
    # At 10x, liq is ~10% away. A stop 8% away exceeds 60% of that (~6%) -> reject.
    s = PositionSizer(CFG)
    r = s.size(_sig(entry=100, stop=92), equity=10_000, leverage=10, symbol_filters=FILTERS)
    assert not r.approved
    assert "liquidation" in r.reason.lower()


def test_lower_leverage_widens_buffer():
    # Same 8% stop is fine at 3x (liq ~33% away, 60% of that ~20%).
    s = PositionSizer(CFG)
    r = s.size(_sig(entry=100, stop=92), equity=10_000, leverage=3, symbol_filters=FILTERS)
    assert r.approved


def test_zero_risk_per_unit_rejected():
    s = PositionSizer(CFG)
    # entry == stop is invalid at the TradeSignal level, so test via a tiny gap
    # then monkeypatch-free: construct with minimal gap and a huge step to zero qty.
    r = s.size(_sig(entry=100, stop=99.999), equity=10, leverage=10,
               symbol_filters={"step_size": 1.0, "min_qty": 1.0})
    assert not r.approved


def test_min_notional_rejected():
    s = PositionSizer(CFG)
    r = s.size(_sig(), equity=10, leverage=10,
               symbol_filters={"step_size": 0.001, "min_qty": 0.001, "min_notional": 50.0})
    assert not r.approved
    assert "notional" in r.reason.lower()


def test_short_liquidation_above_entry():
    assert liquidation_price(Direction.LONG, 100, 10) < 100
    assert liquidation_price(Direction.SHORT, 100, 10) > 100


def test_non_positive_equity_rejected():
    s = PositionSizer(CFG)
    assert not s.size(_sig(), equity=0, leverage=10, symbol_filters=FILTERS).approved
