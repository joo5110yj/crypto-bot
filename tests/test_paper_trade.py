"""Tests for the Phase-5 paper-trading harness.

All tests run fully offline using MockBinanceServer — no real network calls.
They validate:
  - PaperTrader construction and basic API surface.
  - tick() runs without error (stable loop).
  - Portfolio invariant: equity == start + sum(realized_pnl).
  - open positions dict and closed trades list are consistent.
  - A paper position can be force-opened and then closed with correct PnL math.
  - run(iterations=N) completes without error for finite N.
"""
from __future__ import annotations

import tempfile
import time

import pytest

from src.data.mock_binance import MockBinanceServer
from scripts.paper_trade_check import PaperTrader, _realized_pnl
from src.models import Direction


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def mock_server():
    """Module-scoped mock Binance server to avoid repeated port allocation."""
    server = MockBinanceServer()
    url = server.start()
    yield url
    server.stop()


@pytest.fixture
def trader(mock_server, tmp_path):
    """Fresh PaperTrader pointing at the mock server, isolated cache."""
    # Use a single symbol to keep tests fast.
    return PaperTrader(
        base_url=mock_server,
        starting_equity=10_000.0,
        cache_dir=str(tmp_path),
        symbols=["BTCUSDT"],
    )


# --------------------------------------------------------------------------- #
# Test 1 — construction
# --------------------------------------------------------------------------- #

def test_construction(trader):
    """PaperTrader initialises with sane defaults."""
    assert trader.equity == pytest.approx(10_000.0)
    assert isinstance(trader.positions, dict)
    assert isinstance(trader.closed_trades, list)
    assert trader.starting_equity == pytest.approx(10_000.0)


# --------------------------------------------------------------------------- #
# Test 2 — tick() is stable
# --------------------------------------------------------------------------- #

def test_tick_runs_without_error(trader):
    """A single tick must not raise regardless of whether signals fire."""
    trader.tick()   # should not raise


# --------------------------------------------------------------------------- #
# Test 3 — portfolio invariant after multiple ticks
# --------------------------------------------------------------------------- #

def test_equity_invariant_after_ticks(trader):
    """equity == starting_equity + realized_pnl (cash invariant, no open positions)."""
    for _ in range(3):
        trader.tick()

    realized = trader.realized_pnl()
    # Cash invariant: equity reflects only closed-trade PnL.
    assert trader.equity == pytest.approx(trader.starting_equity + realized, rel=1e-9)

    # Consistency: closed_trades list matches realized_pnl() helper.
    sum_from_list = sum(t["pnl"] for t in trader.closed_trades)
    assert realized == pytest.approx(sum_from_list, rel=1e-9)


# --------------------------------------------------------------------------- #
# Test 4 — manual open + close
# --------------------------------------------------------------------------- #

def test_manual_open_close_pnl(trader):
    """Force a paper position open and close it; verify PnL accounting."""
    # Warm up data so we have a mark price.
    trader._data.update_all("BTCUSDT")
    mark = trader._mark_price("BTCUSDT")
    assert mark > 0, "mark price must be positive after data update"

    entry_price = mark
    qty = 0.01
    stop = entry_price * 0.98      # 2% below for LONG
    tp = entry_price * 1.05        # 5% above

    trader.positions["BTCUSDT"] = {
        "side": Direction.LONG,
        "entry": entry_price,
        "qty": qty,
        "stop": stop,
        "tp": tp,
        "trailing": True,
        "opened_at": int(time.time() * 1000),
        "liq": entry_price * 0.91,
        "regime": "TRENDING",
    }

    equity_before = trader.equity
    exit_price = entry_price * 1.02  # +2% move
    trader._close_position("BTCUSDT", exit_price, reason="test_close")

    assert "BTCUSDT" not in trader.positions, "position should be removed"
    assert len(trader.closed_trades) >= 1

    last_trade = trader.closed_trades[-1]
    assert last_trade["symbol"] == "BTCUSDT"
    assert last_trade["side"] == "LONG"
    assert last_trade["pnl"] == pytest.approx(
        _realized_pnl({"side": Direction.LONG, "entry": entry_price},
                      exit_price, qty, trader._taker_fee),
        rel=1e-6,
    )
    # Equity must have moved by exactly that PnL.
    assert trader.equity == pytest.approx(equity_before + last_trade["pnl"], rel=1e-9)


# --------------------------------------------------------------------------- #
# Test 5 — run(iterations=N) completes
# --------------------------------------------------------------------------- #

def test_run_finite_iterations(mock_server, tmp_path):
    """run(iterations=2) must complete and leave equity as a float."""
    t = PaperTrader(
        base_url=mock_server,
        starting_equity=5_000.0,
        cache_dir=str(tmp_path),
        symbols=["ETHUSDT"],
    )
    t.run(iterations=2, sleep_sec=0.0)
    assert isinstance(t.equity, float)
    assert t.equity > 0


# --------------------------------------------------------------------------- #
# Test 6 — stop-hit simulation closes at stop price
# --------------------------------------------------------------------------- #

def test_intrabar_stop_hit(trader):
    """A LONG position whose stop is above the bar's low must be closed at stop."""
    trader._data.update_all("BTCUSDT")
    mark = trader._mark_price("BTCUSDT")
    assert mark > 0

    # Place stop ABOVE the mark price to guarantee the intrabar check triggers
    # for a LONG (simulating low <= stop is always true when stop > mark).
    stop_price = mark * 1.10      # stop above current mark → low will be below stop
    entry = mark * 0.95           # entry below mark (already in profit conceptually)

    trader.positions["BTCUSDT"] = {
        "side": Direction.LONG,
        "entry": entry,
        "qty": 0.005,
        "stop": stop_price,
        "tp": None,
        "trailing": False,
        "opened_at": int(time.time() * 1000),
        "liq": entry * 0.85,
        "regime": "TRENDING",
    }

    equity_before = trader.equity
    trader._manage_open_position("BTCUSDT")

    # The stop_price > mark means bar["low"] (≈ mark * some_fraction) <= stop_price
    # triggers the stop. Position must be closed.
    assert "BTCUSDT" not in trader.positions, (
        "LONG stop above bar high must trigger stop_hit close"
    )
    last = trader.closed_trades[-1]
    assert last["reason"] == "stop_hit"
    # Equity adjusted by the recorded PnL.
    assert trader.equity == pytest.approx(equity_before + last["pnl"], rel=1e-9)
