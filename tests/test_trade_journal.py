"""Tests for TradeJournal — uses :memory: so no disk I/O."""
from __future__ import annotations

import time

import pytest

from src.utils.trade_journal import TradeJournal


# ------------------------------------------------------------------ #
# Fixtures
# ------------------------------------------------------------------ #

@pytest.fixture
def journal():
    """Fresh in-memory journal for each test."""
    j = TradeJournal(db_path=":memory:")
    yield j
    j.close()


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _ms(offset_ms: int = 0) -> int:
    """Current epoch-ms plus an optional offset."""
    return int(time.time() * 1000) + offset_ms


# ------------------------------------------------------------------ #
# Signal tests
# ------------------------------------------------------------------ #

class TestRecordSignal:
    def test_executed_signal_round_trip(self, journal):
        """An executed signal can be read back with correct field values."""
        ts = _ms()
        journal.record_signal(
            symbol="BTCUSDT",
            direction="LONG",
            confidence=75.5,
            executed=True,
            reason="trend_breakout",
            regime="TRENDING",
            ts=ts,
        )
        rows = journal.recent_signals(limit=10)
        assert len(rows) == 1
        row = rows[0]
        assert row["symbol"] == "BTCUSDT"
        assert row["direction"] == "LONG"
        assert row["confidence"] == pytest.approx(75.5)
        assert row["executed"] == 1          # stored as INTEGER
        assert row["reason"] == "trend_breakout"
        assert row["regime"] == "TRENDING"
        assert row["ts"] == ts

    def test_rejected_signal_stored(self, journal):
        """A rejected signal (executed=False) is stored and readable."""
        journal.record_signal(
            symbol="ETHUSDT",
            direction="SHORT",
            confidence=40.0,
            executed=False,
            reason="risk_limit",
        )
        rows = journal.recent_signals()
        assert len(rows) == 1
        assert rows[0]["executed"] == 0
        assert rows[0]["regime"] is None

    def test_signals_newest_first(self, journal):
        """recent_signals returns newest signal first."""
        journal.record_signal("BTCUSDT", "LONG", 50.0, True, "first",  ts=_ms(-2000))
        journal.record_signal("ETHUSDT", "SHORT", 60.0, False, "second", ts=_ms(-1000))
        journal.record_signal("SOLUSDT", None, None, False, "third",  ts=_ms())
        rows = journal.recent_signals()
        assert rows[0]["reason"] == "third"
        assert rows[1]["reason"] == "second"
        assert rows[2]["reason"] == "first"


# ------------------------------------------------------------------ #
# Trade tests
# ------------------------------------------------------------------ #

class TestRecordTrade:
    def _insert_trades(self, journal):
        """Insert three trades: two wins and one loss."""
        base = _ms(-10_000)
        journal.record_trade(
            symbol="BTCUSDT", side="LONG",
            entry=60_000.0, exit=62_000.0,
            qty=0.1, pnl=200.0,
            regime="TRENDING", funding_paid=1.5,
            exit_reason="trailing",
            opened_at=base, closed_at=base + 1_000,
        )
        journal.record_trade(
            symbol="ETHUSDT", side="LONG",
            entry=3_000.0, exit=3_100.0,
            qty=1.0, pnl=100.0,
            regime="TRENDING", funding_paid=0.5,
            exit_reason="tp",
            opened_at=base + 2_000, closed_at=base + 3_000,
        )
        journal.record_trade(
            symbol="SOLUSDT", side="SHORT",
            entry=150.0, exit=155.0,
            qty=10.0, pnl=-50.0,
            regime="RANGING", funding_paid=0.2,
            exit_reason="sl",
            opened_at=base + 4_000, closed_at=base + 5_000,
        )

    def test_recent_trades_newest_first(self, journal):
        """recent_trades returns rows ordered newest closed_at first."""
        self._insert_trades(journal)
        rows = journal.recent_trades()
        assert len(rows) == 3
        # SOLUSDT closed last (highest closed_at)
        assert rows[0]["symbol"] == "SOLUSDT"
        assert rows[1]["symbol"] == "ETHUSDT"
        assert rows[2]["symbol"] == "BTCUSDT"

    def test_stats_win_rate(self, journal):
        """stats() computes correct win_rate (2 wins / 3 trades = 0.667)."""
        self._insert_trades(journal)
        s = journal.stats()
        assert s["n_trades"] == 3
        assert s["n_wins"] == 2
        assert s["win_rate"] == pytest.approx(2 / 3)

    def test_stats_total_pnl(self, journal):
        """stats() computes correct total_pnl (200 + 100 - 50 = 250)."""
        self._insert_trades(journal)
        s = journal.stats()
        assert s["total_pnl"] == pytest.approx(250.0)

    def test_stats_total_funding_paid(self, journal):
        """stats() sums funding_paid across all trades (1.5 + 0.5 + 0.2 = 2.2)."""
        self._insert_trades(journal)
        s = journal.stats()
        assert s["total_funding_paid"] == pytest.approx(2.2)

    def test_recent_trades_limit(self, journal):
        """recent_trades respects the limit parameter."""
        self._insert_trades(journal)
        rows = journal.recent_trades(limit=2)
        assert len(rows) == 2


# ------------------------------------------------------------------ #
# Daily summary tests
# ------------------------------------------------------------------ #

class TestDailySummary:
    def test_upsert_same_day_updates_not_duplicates(self, journal):
        """Calling record_daily_summary twice for the same day updates the row."""
        journal.record_daily_summary("2025-01-15", 10_000.0, 200.0, 5, 0.6, 0.02)
        journal.record_daily_summary("2025-01-15", 10_500.0, 700.0, 8, 0.75, 0.01)
        rows = journal.daily_summaries()
        assert len(rows) == 1
        row = rows[0]
        assert row["equity"] == pytest.approx(10_500.0)
        assert row["pnl"] == pytest.approx(700.0)
        assert row["n_trades"] == 8
        assert row["win_rate"] == pytest.approx(0.75)
        assert row["max_drawdown"] == pytest.approx(0.01)

    def test_daily_summaries_newest_first(self, journal):
        """daily_summaries returns rows newest day first."""
        journal.record_daily_summary("2025-01-13", 9_800.0, -200.0, 3, 0.33, 0.05)
        journal.record_daily_summary("2025-01-14", 10_000.0, 200.0, 4, 0.5, 0.02)
        journal.record_daily_summary("2025-01-15", 10_300.0, 300.0, 6, 0.67, 0.01)
        rows = journal.daily_summaries()
        assert rows[0]["day"] == "2025-01-15"
        assert rows[1]["day"] == "2025-01-14"
        assert rows[2]["day"] == "2025-01-13"


# ------------------------------------------------------------------ #
# Empty-journal edge cases
# ------------------------------------------------------------------ #

class TestEmptyJournal:
    def test_stats_returns_zeros_when_no_trades(self, journal):
        """stats() on an empty journal returns sane zero values."""
        s = journal.stats()
        assert s["n_trades"] == 0
        assert s["n_wins"] == 0
        assert s["win_rate"] == 0.0
        assert s["total_pnl"] == 0.0
        assert s["avg_pnl"] == 0.0
        assert s["total_funding_paid"] == 0.0

    def test_recent_trades_empty(self, journal):
        assert journal.recent_trades() == []

    def test_recent_signals_empty(self, journal):
        assert journal.recent_signals() == []

    def test_daily_summaries_empty(self, journal):
        assert journal.daily_summaries() == []
