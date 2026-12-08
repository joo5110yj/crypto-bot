"""Tests for trend_module.generate."""
from src.analysis import trend_module
from src.models import Direction
from tests.factories import downtrend_snapshot, uptrend_snapshot

CFG = {"atr_stop_multiplier": 1.5, "min_confidence": 60}


def _long_setup():
    # 4h+1h aligned up; 15m supertrend up with price resumed above EMA9.
    entry15 = uptrend_snapshot(close=104.0, ema_9=103.0, supertrend_dir=1,
                               rsi=55.0, vol_ratio=1.3, atr=2.0)
    return {"4h": uptrend_snapshot(), "1h": uptrend_snapshot(), "15m": entry15}


def test_long_signal_generated():
    sig = trend_module.generate("BTCUSDT", _long_setup(), CFG)
    assert sig is not None
    assert sig.direction is Direction.LONG
    assert sig.trailing_flag is True
    assert sig.tp is None
    assert sig.stop < sig.entry              # LONG stop below entry
    assert sig.entry - sig.stop == 1.5 * 2.0  # atr_stop_multiplier * ATR
    assert sig.confidence >= 60


def test_short_signal_generated():
    entry15 = downtrend_snapshot(close=96.0, ema_9=97.0, supertrend_dir=-1,
                                 rsi=45.0, vol_ratio=1.3, atr=2.0)
    snaps = {"4h": downtrend_snapshot(), "1h": downtrend_snapshot(), "15m": entry15}
    sig = trend_module.generate("BTCUSDT", snaps, CFG)
    assert sig is not None
    assert sig.direction is Direction.SHORT
    assert sig.stop > sig.entry              # SHORT stop above entry


def test_conflicting_timeframes_returns_none():
    snaps = {"4h": uptrend_snapshot(), "1h": downtrend_snapshot(),
             "15m": uptrend_snapshot(close=104.0, ema_9=103.0)}
    assert trend_module.generate("BTCUSDT", snaps, CFG) is None


def test_missing_timeframe_returns_none():
    assert trend_module.generate("BTCUSDT", {"4h": uptrend_snapshot()}, CFG) is None


def test_exhausted_rsi_blocks_long():
    entry15 = uptrend_snapshot(close=104.0, ema_9=103.0, supertrend_dir=1,
                               rsi=80.0, vol_ratio=1.3)  # RSI > 70 exhausted
    snaps = {"4h": uptrend_snapshot(), "1h": uptrend_snapshot(), "15m": entry15}
    assert trend_module.generate("BTCUSDT", snaps, CFG) is None
