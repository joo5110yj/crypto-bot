"""Tests for the portfolio risk manager (circuit breakers + guards)."""
from datetime import datetime, timedelta, timezone

from src.models import Direction, Regime, TradeSignal
from src.risk.risk_manager import RiskManager

CFG = {"daily_loss_limit": 4.0, "weekly_loss_limit": 8.0, "max_positions": 8,
       "max_same_direction_majors": 3, "max_total_notional_mult": 20}
MAJORS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]


def _rm(equity=10_000.0):
    return RiskManager(CFG, majors=MAJORS, db_path=":memory:", starting_equity=equity)


def _sig(symbol="XRPUSDT", direction=Direction.LONG):
    stop = 98 if direction is Direction.LONG else 102
    return TradeSignal(symbol, direction, entry=100, stop=stop, confidence=70,
                       regime=Regime.TRENDING)


def test_allows_trade_when_healthy():
    ok, reason = _rm().can_trade(_sig(), [])
    assert ok, reason


def test_daily_loss_breaker_blocks():
    rm = _rm(10_000)
    rm.update_equity(9_500)  # -5% > 4% daily limit
    ok, reason = rm.can_trade(_sig(), [])
    assert not ok and "daily loss" in reason


def test_daily_breaker_resets_next_utc_day():
    rm = _rm(10_000)
    rm.update_equity(9_500)
    assert not rm.can_trade(_sig(), [])[0]
    tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
    rm.update_equity(9_500, now=tomorrow)   # new day anchors at 9_500
    assert rm.can_trade(_sig(), [])[0]


def test_max_positions_blocks():
    rm = _rm()
    open_pos = [{"symbol": f"S{i}USDT", "direction": Direction.LONG, "notional": 100}
                for i in range(8)]
    ok, reason = rm.can_trade(_sig(), open_pos)
    assert not ok and "max positions" in reason


def test_correlation_guard_blocks_4th_major_same_dir():
    rm = _rm()
    longs = [{"symbol": s, "direction": Direction.LONG, "notional": 100}
             for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]
    ok, reason = rm.can_trade(_sig("BNBUSDT", Direction.LONG), longs)
    assert not ok and "correlation" in reason


def test_correlation_guard_allows_opposite_dir():
    rm = _rm()
    longs = [{"symbol": s, "direction": Direction.LONG, "notional": 100}
             for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]
    ok, _ = rm.can_trade(_sig("BNBUSDT", Direction.SHORT), longs)
    assert ok


def test_duplicate_symbol_blocked():
    rm = _rm()
    ok, reason = rm.can_trade(_sig("XRPUSDT"),
                              [{"symbol": "XRPUSDT", "direction": Direction.LONG, "notional": 100}])
    assert not ok and "already in a position" in reason


def test_notional_cap_blocks():
    rm = _rm(1_000)
    ok, reason = rm.can_trade(_sig(), [], new_notional=25_000)  # > 20x of 1000
    assert not ok and "notional" in reason


def test_weekly_soft_limit_halves_size():
    rm = _rm(10_000)
    assert rm.size_multiplier() == 1.0
    rm.update_equity(9_100)  # -9% > 8% weekly
    assert rm.size_multiplier() == 0.5


def test_state_persists_across_instances(tmp_path):
    db = str(tmp_path / "risk.db")
    rm1 = RiskManager(CFG, majors=MAJORS, db_path=db, starting_equity=10_000)
    rm1.update_equity(9_500)
    rm1.close()
    rm2 = RiskManager(CFG, majors=MAJORS, db_path=db)
    assert not rm2.can_trade(_sig(), [])[0]   # daily breaker state survived
