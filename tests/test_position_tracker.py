"""Tests for PositionTracker — uses a fake client (no network), in-memory SQLite."""
from __future__ import annotations

import time

import pytest

from src.execution.position_tracker import PositionTracker
from src.models import Direction


# --------------------------------------------------------------------------- #
# Fake client
# --------------------------------------------------------------------------- #

class FakeClient:
    """Returns canned get_positions() results; can be updated between syncs."""

    def __init__(self, positions: list[dict] | None = None):
        self._positions = positions or []

    def set_positions(self, positions: list[dict]) -> None:
        self._positions = positions

    def get_positions(self) -> list[dict]:
        return list(self._positions)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

CFG: dict = {}

def _pos(symbol="BTCUSDT", amt="0.1", entry="50000", mark="50500", liq="40000", upnl="50"):
    return {
        "symbol": symbol,
        "positionAmt": amt,
        "entryPrice": entry,
        "markPrice": mark,
        "liquidationPrice": liq,
        "unRealizedProfit": upnl,
    }


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def test_sync_builds_position_state_from_canned_data():
    """sync() correctly parses a long position from exchange data."""
    client = FakeClient([_pos()])
    tracker = PositionTracker(client, CFG)
    cache = tracker.sync()

    assert "BTCUSDT" in cache
    state = cache["BTCUSDT"]
    assert state.side is Direction.LONG
    assert state.entry == pytest.approx(50_000.0)
    assert state.qty == pytest.approx(0.1)
    assert state.mark_price == pytest.approx(50_500.0)
    assert state.liquidation_price == pytest.approx(40_000.0)
    assert state.unrealized_pnl == pytest.approx(50.0)


def test_sync_short_position_parsed_correctly():
    """Negative positionAmt → SHORT direction, qty is absolute value."""
    client = FakeClient([_pos(symbol="ETHUSDT", amt="-2.0", entry="3000",
                               mark="2950", liq="3800", upnl="100")])
    tracker = PositionTracker(client, CFG)
    tracker.sync()

    state = tracker.get("ETHUSDT")
    assert state is not None
    assert state.side is Direction.SHORT
    assert state.qty == pytest.approx(2.0)


def test_open_symbols_returns_tracked_symbols():
    """open_symbols() lists all symbols with a non-zero position."""
    positions = [
        _pos("BTCUSDT", amt="0.1"),
        _pos("ETHUSDT", amt="-1.0", entry="3000", mark="2900", liq="3800", upnl="100"),
        _pos("SOLUSDT", amt="0"),   # flat — should be excluded
    ]
    client = FakeClient(positions)
    tracker = PositionTracker(client, CFG)
    tracker.sync()
    syms = tracker.open_symbols()
    assert set(syms) == {"BTCUSDT", "ETHUSDT"}
    assert "SOLUSDT" not in syms


def test_position_disappearing_records_closed_trade():
    """A symbol that was open and is now gone triggers a closed-trade DB entry."""
    client = FakeClient([_pos()])
    tracker = PositionTracker(client, CFG)
    tracker.sync()                  # BTC is open

    client.set_positions([])        # BTC disappeared (SL/TP/liq hit exchange-side)
    tracker.sync()

    row = tracker._conn.execute(
        "SELECT symbol, side, pnl FROM closed_trades WHERE symbol='BTCUSDT'"
    ).fetchone()
    assert row is not None
    assert row[0] == "BTCUSDT"
    assert row[1] == "LONG"


def test_liquidation_detection_flags_when_mark_near_liq():
    """When the last mark price was within 0.5% of liquidation, reason='liquidation'."""
    # Mark ≈ liq: 40000 vs 40050 → proximity = 50/40050 ≈ 0.12 % < 0.5 %
    liq_pos = _pos(mark="40050", liq="40000", upnl="-9000")
    client = FakeClient([liq_pos])
    tracker = PositionTracker(client, CFG)
    tracker.sync()

    client.set_positions([])        # position wiped out
    tracker.sync()

    row = tracker._conn.execute(
        "SELECT reason FROM closed_trades WHERE symbol='BTCUSDT'"
    ).fetchone()
    assert row is not None
    assert row[0] == "liquidation"


def test_mfe_mae_updated_across_syncs():
    """MFE increases when price moves favourably; MAE tracks adverse moves."""
    client = FakeClient([_pos(mark="50500")])   # entry=50000, mark=50500 → +500 excursion
    tracker = PositionTracker(client, CFG)
    tracker.sync()
    assert tracker.get("BTCUSDT").mfe == pytest.approx(500.0)
    # MAE starts at 0 (no adverse move yet — mark is above entry for a LONG)
    assert tracker.get("BTCUSDT").mae == pytest.approx(0.0)

    # Price drops below entry → adverse excursion
    client.set_positions([_pos(mark="49000")])
    tracker.sync()
    state = tracker.get("BTCUSDT")
    # MFE should still be 500 (best so far)
    assert state.mfe == pytest.approx(500.0)
    # MAE should now reflect the -1000 excursion
    assert state.mae == pytest.approx(-1000.0)


def test_get_returns_none_for_unknown_symbol():
    """get() returns None if the symbol is not in the cache."""
    tracker = PositionTracker(FakeClient([]), CFG)
    tracker.sync()
    assert tracker.get("XRPUSDT") is None


def test_sync_handles_get_positions_exception_gracefully():
    """If get_positions raises, sync() returns the old cache without crashing."""

    class BrokenClient:
        def get_positions(self):
            raise RuntimeError("network dead")

    tracker = PositionTracker(BrokenClient(), CFG)
    # Pre-populate cache manually by building a successful sync first
    # then swap to broken client.
    good_client = FakeClient([_pos()])
    tracker.client = good_client
    tracker.sync()
    tracker.client = BrokenClient()

    old_cache = tracker.sync()  # should not raise
    assert "BTCUSDT" in old_cache   # old data preserved
