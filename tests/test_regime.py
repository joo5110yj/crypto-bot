"""Tests for regime.detect_regime using synthetic IndicatorSnapshots."""
from src.analysis.regime import detect_regime
from src.models import Regime
from tests.factories import downtrend_snapshot, ranging_snapshot, uptrend_snapshot

CFG = {
    "adx_trending_threshold": 25,
    "adx_ranging_threshold": 20,
    "atr_chaotic_multiplier": 2.0,
    "funding_extreme_threshold": 0.001,
}


def test_uptrend_is_trending():
    rs = detect_regime({"4h": uptrend_snapshot(), "1h": uptrend_snapshot()}, CFG)
    assert rs.regime is Regime.TRENDING
    assert rs.is_tradeable
    assert 0 <= rs.strength <= 100


def test_downtrend_is_trending():
    rs = detect_regime({"4h": downtrend_snapshot()}, CFG)
    assert rs.regime is Regime.TRENDING


def test_tight_range_is_ranging():
    rs = detect_regime({"4h": ranging_snapshot()}, CFG)
    assert rs.regime is Regime.RANGING
    assert rs.is_tradeable


def test_atr_spike_is_chaotic():
    # current ATR (10) far exceeds 2x the 20-period average (2).
    snap = uptrend_snapshot(atr=10.0)
    rs = detect_regime({"4h": snap}, CFG, atr_history_avg={"4h": 2.0})
    assert rs.regime is Regime.CHAOTIC
    assert not rs.is_tradeable


def test_extreme_funding_is_chaotic():
    rs = detect_regime({"4h": uptrend_snapshot()}, CFG, funding_rate=0.002)
    assert rs.regime is Regime.CHAOTIC


def test_no_snapshots_defaults_chaotic():
    rs = detect_regime({}, CFG)
    assert rs.regime is Regime.CHAOTIC
    assert rs.strength == 100.0


def test_ambiguous_defaults_chaotic():
    # ADX between ranging(20) and trending(25) thresholds, no clean stack.
    from tests.factories import make_snapshot
    rs = detect_regime({"4h": make_snapshot(adx=22.0, bb_width=0.08)}, CFG)
    assert rs.regime is Regime.CHAOTIC
