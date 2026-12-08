"""Tests for the XS paper-forward dashboard data layer + render.

Verifies the dashboard reads the simulated state the xs_paper_trade.py bot writes
(tick log, daily CSV, stops JSONL, journal signals) — never a live account.
"""
from __future__ import annotations

from pathlib import Path

from rich.console import Group

from scripts.dashboard import (
    build_xs_dashboard, latest_book, load_xs_snapshot, recent_stops,
)


def test_snapshot_from_tick_log(tmp_path: Path):
    log = tmp_path / "f.log"
    log.write_text(
        "2026-06-09 03:00:00,000 INFO xs_paper_run: [xs-paper] eq=10000.00 ret=+0.00% "
        "dd=0.0% wkSharpe=0.00 legs=0 rebals=1 sat=1 stops=0 avgSlip=+0.00pp\n"
        "2026-06-09 04:00:00,000 INFO xs_paper_run: [xs-paper] eq=10850.00 ret=+8.50% "
        "dd=3.2% wkSharpe=1.30 legs=6 rebals=4 sat=1 stops=2 avgSlip=-3.50pp\n")
    snap = load_xs_snapshot(log_path=log, daily_path=tmp_path / "none.csv")
    assert snap["equity"] == 10850.0          # picks the LATEST tick line
    assert snap["open_legs"] == 6
    assert snap["weekly_sharpe"] == 1.30
    assert snap["n_stops"] == 2
    assert snap["source"] == "live tick log"


def test_snapshot_default_when_no_data(tmp_path: Path):
    snap = load_xs_snapshot(log_path=tmp_path / "x.log", daily_path=tmp_path / "x.csv",
                            starting_equity=10_000.0)
    assert snap["equity"] == 10_000.0         # simulated start, NOT a $0 live balance
    assert snap["open_legs"] == 0
    assert "default" in snap["source"]


def test_snapshot_from_daily_csv_fallback(tmp_path: Path):
    csv = tmp_path / "d.csv"
    csv.write_text(
        "day,equity,total_return,max_dd,weekly_sharpe,open_legs,rebalances,sat_out,"
        "closed_legs,n_stops,avg_slip_pp,worst_slip_pp\n"
        "2026-06-09,10250.00,0.0250,0.0410,0.950,6,3,1,4,1,-2.100,-2.100\n")
    snap = load_xs_snapshot(log_path=tmp_path / "no.log", daily_path=csv)
    assert snap["equity"] == 10250.0
    assert snap["open_legs"] == 6
    assert snap["source"] == "daily csv"


def test_latest_book_sit_out():
    class J:
        def recent_signals(self, limit=20):
            return [{"symbol": "XS_BOOK", "reason": "sit_out_low_dispersion"}]
    assert latest_book(J()) == ("SIT OUT", [], [])


def test_latest_book_open_parses_composition():
    class J:
        def recent_signals(self, limit=20):
            return [{"symbol": "XS_BOOK",
                     "reason": "rebalance L=['SOLUSDT', 'ETHUSDT'] S=['BTCUSDT', 'XRPUSDT']"}]
    status, longs, shorts = latest_book(J())
    assert status == "OPEN"
    assert longs == ["SOLUSDT", "ETHUSDT"]
    assert shorts == ["BTCUSDT", "XRPUSDT"]


def test_recent_stops_reads_jsonl(tmp_path: Path):
    p = tmp_path / "stops.jsonl"
    p.write_text(
        '{"symbol": "AAA", "side": "LONG", "assumed_loss": -0.20, "realized_loss": -0.235, "slippage_pp": -3.5}\n'
        '{"symbol": "BBB", "side": "SHORT", "assumed_loss": -0.20, "realized_loss": -0.21, "slippage_pp": -1.0}\n')
    stops = recent_stops(stops_path=p, limit=8)
    assert len(stops) == 2
    assert stops[0]["symbol"] == "BBB"        # newest first
    assert stops[1]["slippage_pp"] == -3.5


def test_build_xs_dashboard_sit_out_renders():
    snap = load_xs_snapshot(log_path=Path("/nonexistent.log"), daily_path=Path("/nonexistent.csv"))
    g = build_xs_dashboard(snap, ("SIT OUT", [], []), stops=[], recent_trades=[])
    assert isinstance(g, Group)


def test_build_xs_dashboard_open_book_renders():
    snap = {"equity": 10850.0, "total_return": 0.085, "max_dd": 0.032,
            "weekly_sharpe": 1.30, "open_legs": 4, "n_rebalances": 4, "sat_out": 1,
            "n_stops": 1, "source": "live tick log"}
    book = ("OPEN", ["SOLUSDT", "ETHUSDT"], ["BTCUSDT", "XRPUSDT"])
    stops = [{"symbol": "AAA", "side": "LONG", "assumed_loss": -0.20,
              "realized_loss": -0.235, "slippage_pp": -3.5}]
    trades = [{"symbol": "AAA", "side": "LONG", "entry": 1.0, "exit": 0.76,
               "pnl": -25.0, "exit_reason": "stop_-20pct"}]
    g = build_xs_dashboard(snap, book, stops, trades)
    assert isinstance(g, Group)
