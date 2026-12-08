"""Tests for the exit manager decisions."""
from tests.factories import make_snapshot
from src.models import Direction, PositionState, Regime
from src.risk.exit_manager import ExitAction, ExitManager

CFG = {"atr_trail_multiplier": 1.5, "breakeven_at_r": 1.0, "partial_exit_at_r": 2.0,
       "partial_exit_ratio": 0.30, "max_hold_hours": 48, "funding_extreme_threshold": 0.001}


def _pos(entry=100.0, side=Direction.LONG, mark=100.0, stop=98.0, opened_at=0):
    return PositionState(symbol="BTCUSDT", side=side, entry=entry, qty=1.0,
                         mark_price=mark, stop_price=stop, opened_at=opened_at)


def _em(pos, initial_stop=98.0):
    em = ExitManager(CFG)
    em.register(pos, initial_stop)
    return em


def test_hold_when_flat():
    pos = _pos(mark=100.5)
    d = _em(pos).evaluate(pos, make_snapshot(atr=2.0), Regime.TRENDING, 0.0001, now_ms=1000)
    assert d.action in (ExitAction.HOLD, ExitAction.UPDATE_STOP)


def test_breakeven_at_1r():
    pos = _pos(mark=102.0)   # +1R (risk=2)
    d = _em(pos).evaluate(pos, make_snapshot(atr=2.0), Regime.TRENDING, 0.0, now_ms=1000)
    assert d.action is ExitAction.UPDATE_STOP
    assert d.new_stop == 100.0


def test_partial_at_2r():
    pos = _pos(mark=104.0)   # +2R
    d = _em(pos).evaluate(pos, make_snapshot(atr=2.0), Regime.TRENDING, 0.0, now_ms=1000)
    assert d.action is ExitAction.PARTIAL_CLOSE
    assert d.close_ratio == 0.30


def test_chaotic_forces_close():
    pos = _pos(mark=103.0)
    d = _em(pos).evaluate(pos, make_snapshot(atr=8.0), Regime.CHAOTIC, 0.0, now_ms=1000)
    assert d.action is ExitAction.CLOSE
    assert "CHAOTIC" in d.reason


def test_funding_flip_forces_close():
    pos = _pos(mark=101.0)   # LONG, positive funding against us
    d = _em(pos).evaluate(pos, make_snapshot(atr=2.0), Regime.TRENDING,
                          funding_rate=0.003, now_ms=1000)
    assert d.action is ExitAction.CLOSE
    assert "funding" in d.reason


def test_max_hold_forces_close():
    pos = _pos(mark=100.5, opened_at=0)
    later = 49 * 3_600_000   # 49h > 48h cap
    d = _em(pos).evaluate(pos, make_snapshot(atr=2.0), Regime.TRENDING, 0.0, now_ms=later)
    assert d.action is ExitAction.CLOSE
    assert "max hold" in d.reason


def test_trailing_updates_stop():
    pos = _pos(mark=106.0, stop=100.0)   # well in profit, breakeven already done conceptually
    em = _em(pos)
    # first call arms breakeven; advance and call again for trailing
    em.evaluate(pos, make_snapshot(atr=2.0), Regime.TRENDING, 0.0, now_ms=1000)
    pos2 = _pos(mark=110.0, stop=100.0)
    em._mgmt["BTCUSDT"]["breakeven_done"] = True
    d = em.evaluate(pos2, make_snapshot(atr=2.0), Regime.TRENDING, 0.0, now_ms=2000)
    assert d.action is ExitAction.UPDATE_STOP
    assert d.new_stop > 100.0


def test_meanrev_holds_for_tp():
    pos = _pos(mark=99.0)
    d = _em(pos).evaluate(pos, make_snapshot(atr=2.0), Regime.RANGING, 0.0,
                          now_ms=1000, trailing=False, tp=100.0)
    assert d.action is ExitAction.HOLD
