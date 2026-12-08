"""Tests for signal_generator.generate_signal.

The trend/meanrev modules are monkeypatched so routing, filtering, and the
confidence gate are tested in isolation from their internals.
"""
from src.analysis import meanrev_module, signal_generator, trend_module
from src.models import Direction, Regime, RegimeState, TradeSignal

CFG = {"min_confidence": 60, "funding_expensive_threshold": 0.0005,
       "funding_cost_max_pct_of_move": 0.25}


def _signal(direction=Direction.LONG, conf=75.0, regime=Regime.TRENDING):
    entry, stop = (100, 95) if direction is Direction.LONG else (100, 105)
    return TradeSignal("BTCUSDT", direction, entry=entry, stop=stop,
                       confidence=conf, regime=regime)


def _snaps():
    from tests.factories import uptrend_snapshot
    return {tf: uptrend_snapshot() for tf in ("5m", "15m", "1h", "4h")}


def test_chaotic_regime_stands_down():
    rs = RegimeState(Regime.CHAOTIC, 100)
    out = signal_generator.generate_signal("BTCUSDT", _snaps(), rs, 0.0, None, CFG)
    assert out is None


def test_trending_routes_to_trend_module(monkeypatch):
    called = {}
    def fake_trend(symbol, snaps, cfg, tier=1):
        called["trend"] = True
        return _signal(Direction.LONG, 75)
    monkeypatch.setattr(trend_module, "generate", fake_trend)
    monkeypatch.setattr(meanrev_module, "generate", lambda *a, **k: None)

    rs = RegimeState(Regime.TRENDING, 90)
    out = signal_generator.generate_signal("BTCUSDT", _snaps(), rs, 0.0001, None, CFG)
    assert called.get("trend")
    assert out is not None and out.direction is Direction.LONG


def test_ranging_routes_to_meanrev_module(monkeypatch):
    called = {}
    def fake_mr(symbol, snaps, cfg, tier=1):
        called["mr"] = True
        return _signal(Direction.SHORT, 75, Regime.RANGING)
    monkeypatch.setattr(meanrev_module, "generate", fake_mr)
    monkeypatch.setattr(trend_module, "generate", lambda *a, **k: None)

    rs = RegimeState(Regime.RANGING, 80)
    out = signal_generator.generate_signal("BTCUSDT", _snaps(), rs, 0.0, None, CFG)
    assert called.get("mr")
    assert out is not None and out.direction is Direction.SHORT


def test_low_confidence_rejected(monkeypatch):
    monkeypatch.setattr(trend_module, "generate", lambda *a, **k: _signal(Direction.LONG, 55))
    rs = RegimeState(Regime.TRENDING, 90)
    out = signal_generator.generate_signal("BTCUSDT", _snaps(), rs, 0.0, None, CFG)
    assert out is None  # 55 < min_confidence 60


def test_funding_block_rejects(monkeypatch):
    monkeypatch.setattr(trend_module, "generate", lambda *a, **k: _signal(Direction.LONG, 75))
    rs = RegimeState(Regime.TRENDING, 90)
    # strongly positive funding into a LONG -> blocked by funding_filter
    out = signal_generator.generate_signal("BTCUSDT", _snaps(), rs, 0.002, None, CFG)
    assert out is None


def test_mean_reversion_gate_disables_ranging(monkeypatch):
    called = {"mr": False}
    monkeypatch.setattr(meanrev_module, "generate",
                        lambda *a, **k: called.__setitem__("mr", True))
    cfg = dict(CFG, enable_mean_reversion=False)
    rs = RegimeState(Regime.RANGING, 80)
    out = signal_generator.generate_signal("BTCUSDT", _snaps(), rs, 0.0, None, cfg)
    assert out is None
    assert called["mr"] is False  # module never called when gated off


def test_module_returns_none_propagates(monkeypatch):
    monkeypatch.setattr(trend_module, "generate", lambda *a, **k: None)
    rs = RegimeState(Regime.TRENDING, 90)
    out = signal_generator.generate_signal("BTCUSDT", _snaps(), rs, 0.0, None, CFG)
    assert out is None
