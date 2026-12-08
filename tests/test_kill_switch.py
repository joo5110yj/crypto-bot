"""Tests for the kill switch (file flag + auto-trip + flatten)."""
from src.risk.kill_switch import KillSwitch

CFG = {"daily_loss_limit": 4.0, "kill_daily_loss_multiplier": 2,
       "kill_drawdown_limit": 12.0, "max_consecutive_errors": 3}


class FakeClient:
    def __init__(self, positions):
        self._positions = positions
        self.cancelled = []
        self.closed = []

    def get_positions(self):
        return self._positions

    def cancel_all(self, symbol):
        self.cancelled.append(symbol)

    def place_market_order(self, symbol, side, qty, reduce_only=False):
        self.closed.append((symbol, side, qty, reduce_only))


def test_flag_lifecycle(tmp_path):
    ks = KillSwitch(CFG, flag_path=tmp_path / ".kill")
    assert not ks.is_active()
    ks.activate("manual test", close_positions=False)
    assert ks.is_active()
    assert "manual test" in ks.reason()
    ks.deactivate()
    assert not ks.is_active()


def test_flag_persists_across_instances(tmp_path):
    flag = tmp_path / ".kill"
    KillSwitch(CFG, flag_path=flag).activate("trip", close_positions=False)
    assert KillSwitch(CFG, flag_path=flag).is_active()


def test_auto_trip_on_daily_2x(tmp_path):
    ks = KillSwitch(CFG, flag_path=tmp_path / ".kill")
    # 2x daily breaker = 8%
    assert ks.check_auto_trip(daily_drawdown=0.085, drawdown_from_peak=0.05,
                              consecutive_errors=0)
    assert ks.is_active()


def test_auto_trip_on_drawdown(tmp_path):
    ks = KillSwitch(CFG, flag_path=tmp_path / ".kill")
    assert ks.check_auto_trip(0.0, drawdown_from_peak=0.13, consecutive_errors=0)


def test_auto_trip_on_errors(tmp_path):
    ks = KillSwitch(CFG, flag_path=tmp_path / ".kill")
    assert ks.check_auto_trip(0.0, 0.0, consecutive_errors=3)


def test_no_trip_when_healthy(tmp_path):
    ks = KillSwitch(CFG, flag_path=tmp_path / ".kill")
    assert not ks.check_auto_trip(0.03, 0.05, 1)
    assert not ks.is_active()


def test_flatten_closes_positions(tmp_path):
    positions = [
        {"symbol": "BTCUSDT", "positionAmt": "0.5"},    # long -> SELL to close
        {"symbol": "ETHUSDT", "positionAmt": "-2.0"},   # short -> BUY to close
        {"symbol": "SOLUSDT", "positionAmt": "0"},      # flat -> skip
    ]
    client = FakeClient(positions)
    ks = KillSwitch(CFG, flag_path=tmp_path / ".kill", client=client)
    ks.activate("flatten test")
    assert ("BTCUSDT", "SELL", 0.5, True) in client.closed
    assert ("ETHUSDT", "BUY", 2.0, True) in client.closed
    assert all(s != "SOLUSDT" for s, *_ in client.closed)   # flat skipped
    assert "BTCUSDT" in client.cancelled
