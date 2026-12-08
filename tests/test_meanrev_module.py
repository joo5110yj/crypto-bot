"""Tests for meanrev_module.generate."""
from src.analysis import meanrev_module
from src.models import Direction
from tests.factories import make_snapshot

CFG = {"min_confidence": 60}


def test_short_fade_upper_band():
    snap = make_snapshot(close=105.0, bb_upper=104.0, bb_mid=100.0, bb_lower=96.0,
                         rsi=72.0, adx=12.0, atr=2.0)
    sig = meanrev_module.generate("BTCUSDT", {"15m": snap}, CFG)
    assert sig is not None
    assert sig.direction is Direction.SHORT
    assert sig.tp == 100.0                    # midline target
    assert sig.stop > sig.entry               # SHORT stop above entry
    assert sig.trailing_flag is False


def test_long_fade_lower_band():
    snap = make_snapshot(close=95.0, bb_upper=104.0, bb_mid=100.0, bb_lower=96.0,
                         rsi=28.0, adx=12.0, atr=2.0)
    sig = meanrev_module.generate("BTCUSDT", {"15m": snap}, CFG)
    assert sig is not None
    assert sig.direction is Direction.LONG
    assert sig.tp == 100.0
    assert sig.stop < sig.entry               # LONG stop below entry


def test_mid_band_returns_none():
    snap = make_snapshot(close=100.0, rsi=50.0)
    assert meanrev_module.generate("BTCUSDT", {"15m": snap}, CFG) is None


def test_upper_band_without_rsi_exhaustion_returns_none():
    # At the band but RSI not exhausted -> no fade.
    snap = make_snapshot(close=105.0, bb_upper=104.0, rsi=55.0, adx=12.0)
    assert meanrev_module.generate("BTCUSDT", {"15m": snap}, CFG) is None


def test_missing_15m_returns_none():
    assert meanrev_module.generate("BTCUSDT", {}, CFG) is None
