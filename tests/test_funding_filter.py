"""Tests for funding_filter.apply."""
from src.analysis import funding_filter
from src.models import Direction, Regime, TradeSignal

CFG = {"funding_expensive_threshold": 0.0005, "funding_cost_max_pct_of_move": 0.25}


def _long(conf=70.0):
    return TradeSignal("BTCUSDT", Direction.LONG, entry=100, stop=95,
                       confidence=conf, regime=Regime.TRENDING)


def test_long_into_crowded_funding_blocked():
    sig, reasons = funding_filter.apply(_long(), funding_rate=0.002, oi_bias=None, cfg=CFG)
    assert sig is None
    assert any("crowded" in r.lower() or "blocked" in r.lower() for r in reasons)


def test_mildly_crowded_funding_shrinks_confidence():
    sig, reasons = funding_filter.apply(_long(70), funding_rate=0.0006, oi_bias=None, cfg=CFG)
    assert sig is not None
    assert sig.confidence < 70
    assert any("shrunk" in r.lower() for r in reasons)


def test_oi_agreement_adds_bonus():
    sig, reasons = funding_filter.apply(_long(70), funding_rate=0.0, oi_bias="long_buildup", cfg=CFG)
    assert sig is not None
    assert sig.confidence == 80  # +10 bonus
    assert any("oi agrees" in r.lower() for r in reasons)


def test_funding_cost_gate_rejects():
    sig, reasons = funding_filter.apply(
        _long(), funding_rate=0.0, oi_bias=None, cfg=CFG,
        projected_cost=30.0, expected_move=100.0,  # 30 > 25% of 100
    )
    assert sig is None
    assert any("projected funding cost" in r.lower() for r in reasons)


def test_benign_funding_passes_through_unchanged():
    sig, reasons = funding_filter.apply(_long(70), funding_rate=0.0001, oi_bias=None, cfg=CFG)
    assert sig is not None
    assert sig.confidence == 70
    assert any("passed through" in r.lower() for r in reasons)


def test_input_signal_not_mutated():
    original = _long(70)
    funding_filter.apply(original, funding_rate=0.0006, oi_bias=None, cfg=CFG)
    assert original.confidence == 70  # apply() must not mutate in place
