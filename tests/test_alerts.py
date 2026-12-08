"""Tests for src/utils/alerts.py and a smoke test of scripts/dashboard.py.

All tests are fully offline — no real network calls.
"""
from __future__ import annotations

import importlib
import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def alerter_no_telegram(monkeypatch):
    """Alerter with Telegram env-vars stripped out."""
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    # Re-import to pick up the clean environment.
    import importlib
    import src.utils.alerts as mod
    importlib.reload(mod)
    return mod.Alerter(cfg={})


@pytest.fixture()
def alerter_with_telegram(monkeypatch):
    """Alerter with fake Telegram credentials in env."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "fake-token-123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "99999")
    import importlib
    import src.utils.alerts as mod
    importlib.reload(mod)
    return mod.Alerter(cfg={})


# ---------------------------------------------------------------------------
# Stub journal for dashboard tests
# ---------------------------------------------------------------------------

class _StubJournal:
    def recent_trades(self, limit: int = 20) -> list[dict]:
        return [
            {
                "symbol": "BTCUSDT",
                "side": "LONG",
                "entry": 65_000.0,
                "exit": 66_000.0,
                "qty": 0.01,
                "pnl": 10.0,
                "exit_reason": "tp",
                "closed_at": "2026-06-08T10:00:00",
            }
        ]

    def daily_summaries(self, limit: int = 7) -> list[dict]:
        return [
            {
                "day": "2026-06-08",
                "equity": 1000.0,
                "pnl": 10.0,
                "n_trades": 3,
                "win_rate": 0.67,
                "max_drawdown": 0.02,
            }
        ]

    def stats(self) -> dict:
        return {
            "n_trades": 10,
            "win_rate": 0.60,
            "total_pnl": 45.0,
            "equity": 1045.0,
            "drawdown": 0.03,
        }


# ---------------------------------------------------------------------------
# Test 1 — Alerter.info does not raise and produces output
# ---------------------------------------------------------------------------

def test_info_does_not_raise(alerter_no_telegram, capsys):
    alerter_no_telegram.info("Hello info")
    captured = capsys.readouterr()
    assert "INFO" in captured.out
    assert "Hello info" in captured.out


# ---------------------------------------------------------------------------
# Test 2 — Alerter.warning does not raise and produces output
# ---------------------------------------------------------------------------

def test_warning_does_not_raise(alerter_no_telegram, capsys):
    alerter_no_telegram.warning("Watch out")
    captured = capsys.readouterr()
    assert "WARNING" in captured.out
    assert "Watch out" in captured.out


# ---------------------------------------------------------------------------
# Test 3 — send_telegram returns False when unconfigured (no env-vars)
# ---------------------------------------------------------------------------

def test_send_telegram_returns_false_when_unconfigured(alerter_no_telegram):
    result = alerter_no_telegram.send_telegram("test message")
    assert result is False


# ---------------------------------------------------------------------------
# Test 4 — send_telegram does not raise even when unconfigured
# ---------------------------------------------------------------------------

def test_send_telegram_does_not_raise_when_unconfigured(alerter_no_telegram):
    # Should silently return False, not raise.
    try:
        alerter_no_telegram.send_telegram("silent test")
    except Exception as exc:
        pytest.fail(f"send_telegram raised unexpectedly: {exc}")


# ---------------------------------------------------------------------------
# Test 5 — critical() without Telegram still logs (no raise)
# ---------------------------------------------------------------------------

def test_critical_without_telegram_does_not_raise(alerter_no_telegram, capsys):
    # Patch requests to make sure no real network call happens.
    with patch("requests.post") as mock_post:
        alerter_no_telegram.critical("Emergency!")
        # requests.post should NOT have been called (not configured).
        mock_post.assert_not_called()
    captured = capsys.readouterr()
    assert "CRITICAL" in captured.out
    assert "Emergency!" in captured.out


# ---------------------------------------------------------------------------
# Test 6 — critical() WITH Telegram configured calls requests.post and
#           returns True on 200, without hitting real network
# ---------------------------------------------------------------------------

def test_critical_with_telegram_calls_post(alerter_with_telegram):
    mock_resp = MagicMock()
    mock_resp.status_code = 200

    with patch("requests.post", return_value=mock_resp) as mock_post:
        result = alerter_with_telegram.send_telegram("Alert!")
        mock_post.assert_called_once()
        assert result is True


# ---------------------------------------------------------------------------
# Test 7 — send_telegram returns False on requests exception (no raise)
# ---------------------------------------------------------------------------

def test_send_telegram_returns_false_on_network_error(alerter_with_telegram):
    with patch("requests.post", side_effect=ConnectionError("network down")):
        result = alerter_with_telegram.send_telegram("fail gracefully")
    assert result is False


# ---------------------------------------------------------------------------
# Test 8 — build_dashboard returns a renderable with PositionState objects
# ---------------------------------------------------------------------------

def test_build_dashboard_returns_renderable():
    """Smoke test: build_dashboard must not raise and must return a Group."""
    from rich.console import Group
    from src.models import Direction, PositionState

    stats = {
        "n_trades": 5,
        "win_rate": 0.60,
        "total_pnl": 50.0,
        "equity": 1050.0,
        "drawdown": 0.04,
    }

    positions = [
        PositionState(
            symbol="BTCUSDT",
            side=Direction.LONG,
            entry=65_000.0,
            qty=0.01,
            liquidation_price=60_000.0,
            unrealized_pnl=10.0,
            mark_price=66_000.0,
        ),
        PositionState(
            symbol="ETHUSDT",
            side=Direction.SHORT,
            entry=3_500.0,
            qty=0.5,
            liquidation_price=3_800.0,
            unrealized_pnl=-5.0,
            mark_price=3_520.0,
        ),
    ]

    summaries = _StubJournal().daily_summaries()

    from scripts.dashboard import build_dashboard

    result = build_dashboard(
        stats=stats,
        positions=positions,
        summaries=summaries,
        regimes={"BTCUSDT": "TRENDING", "ETHUSDT": "RANGING"},
        settings={"daily_loss_limit": 4.0, "weekly_loss_limit": 8.0},
    )

    # Must be a Group (renderable).
    assert isinstance(result, Group)


# ---------------------------------------------------------------------------
# Test 9 — build_dashboard with empty data does not raise
# ---------------------------------------------------------------------------

def test_build_dashboard_empty_data():
    """Dashboard must handle all-empty inputs gracefully."""
    from scripts.dashboard import build_dashboard
    from rich.console import Group

    result = build_dashboard(stats={}, positions=[], summaries=[])
    assert isinstance(result, Group)
