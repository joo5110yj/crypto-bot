"""Tests for the XS momentum paper-trading engine (Phase 5 paper-forward).

Focus on the new execution mechanics that the backtester could not exercise:
intra-week per-leg stop firing, assumed-vs-realized fill (slippage) tracking,
half-size dollar-neutral sizing, dispersion sit-out, and the sleeve kill switch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.execution.xs_paper_trader import XSPaperConfig, XSPaperTrader
from src.models import Direction
from src.risk.kill_switch import KillSwitch


UNIVERSE = ["AAA", "BBB", "CCC", "DDD"]


def make_panel(n_bars: int = 130, drifts=None) -> pd.DataFrame:
    """Deterministic 4h close panel: each symbol a steady drift so momentum
    ranking is unambiguous (AAA strongest ... DDD weakest)."""
    drifts = drifts or {"AAA": 0.010, "BBB": 0.004, "CCC": -0.004, "DDD": -0.010}
    idx = pd.date_range("2025-01-01", periods=n_bars, freq="4h", tz="UTC")
    data = {s: 100.0 * np.cumprod(1 + np.full(n_bars, d)) for s, d in drifts.items()}
    return pd.DataFrame(data, index=idx)


def last_prices(panel: pd.DataFrame) -> dict:
    return {s: float(panel[s].iloc[-1]) for s in panel.columns}


def base_cfg(**kw) -> XSPaperConfig:
    # Small lookback/rebalance + dispersion OFF (pct=0) to isolate mechanics.
    defaults = dict(lookback_bars=20, k=2, rebalance_bars=3, disp_pct=0.0)
    defaults.update(kw)
    return XSPaperConfig(**defaults)


# --------------------------------------------------------------------------- #
def test_rebalance_builds_half_size_dollar_neutral_book():
    panel = make_panel()
    t = XSPaperTrader(UNIVERSE, base_cfg(), starting_equity=10_000.0)
    t.tick(last_prices(panel), panel, ts=1, new_bar=True)   # first tick rebalances

    longs = [s for s, lg in t.legs.items() if lg.side is Direction.LONG]
    shorts = [s for s, lg in t.legs.items() if lg.side is Direction.SHORT]
    assert sorted(longs) == ["AAA", "BBB"]      # strongest momentum -> long
    assert sorted(shorts) == ["CCC", "DDD"]     # weakest -> short

    # Half size: gross notional ~ 0.5 * equity, split evenly across 2k legs.
    gross = sum(lg.notional for lg in t.legs.values())
    assert gross == pytest.approx(10_000.0 * 0.5, rel=1e-6)
    for lg in t.legs.values():
        assert lg.notional == pytest.approx(10_000.0 * 0.5 / 4, rel=1e-6)


def test_per_leg_stop_fires_intra_week_and_tracks_slippage():
    panel = make_panel()
    t = XSPaperTrader(UNIVERSE, base_cfg(stop_pct=0.20), starting_equity=10_000.0)
    prices = last_prices(panel)
    t.tick(prices, panel, ts=1, new_bar=True)               # open book
    assert "AAA" in t.legs and t.legs["AAA"].side is Direction.LONG
    entry = t.legs["AAA"].entry

    # Crash the AAA long 25% — between rebalances (new_bar=False, no rebalance).
    crashed = dict(prices)
    crashed["AAA"] = entry * 0.75
    fired = t.check_stops(crashed, ts=2)

    assert len(fired) == 1 and fired[0].symbol == "AAA"
    ev = fired[0]
    assert ev.assumed_loss == pytest.approx(-0.20)
    assert ev.realized_loss == pytest.approx(-0.25, abs=1e-9)
    assert ev.slippage_pp == pytest.approx(-0.05, abs=1e-9)   # 5pp WORSE than assumed
    assert "AAA" not in t.legs                                # leg closed
    assert ev.assumed_fill == pytest.approx(entry * 0.80)
    assert ev.realized_fill == pytest.approx(entry * 0.75)


def test_short_leg_stop_uses_upside_breach():
    panel = make_panel()
    t = XSPaperTrader(UNIVERSE, base_cfg(stop_pct=0.20), starting_equity=10_000.0)
    prices = last_prices(panel)
    t.tick(prices, panel, ts=1, new_bar=True)
    assert t.legs["DDD"].side is Direction.SHORT
    entry = t.legs["DDD"].entry

    # Short squeezes UP 22% -> losing 22% -> stop fires.
    squeezed = dict(prices)
    squeezed["DDD"] = entry * 1.22
    fired = t.check_stops(squeezed, ts=2)
    assert len(fired) == 1 and fired[0].symbol == "DDD"
    assert fired[0].realized_loss == pytest.approx(-0.22, abs=1e-9)
    assert fired[0].assumed_fill == pytest.approx(entry * 1.20)


def test_no_stop_when_within_threshold():
    panel = make_panel()
    t = XSPaperTrader(UNIVERSE, base_cfg(stop_pct=0.20), starting_equity=10_000.0)
    prices = last_prices(panel)
    t.tick(prices, panel, ts=1, new_bar=True)
    nudged = dict(prices)
    nudged["AAA"] = t.legs["AAA"].entry * 0.85       # -15%, inside the -20% stop
    assert t.check_stops(nudged, ts=2) == []
    assert "AAA" in t.legs


def test_cash_accounting_round_trip_fee():
    """Open then immediately close at entry -> equity drops by exactly the
    round-trip fee (open + close), with zero gross PnL."""
    panel = make_panel()
    cfg = base_cfg()
    t = XSPaperTrader(UNIVERSE, cfg, starting_equity=10_000.0)
    prices = last_prices(panel)
    t.tick(prices, panel, ts=1, new_bar=True)
    gross_notional = sum(lg.notional for lg in t.legs.values())
    for s in list(t.legs.keys()):
        t._close_leg(s, prices[s], reason="test", ts=2)
    expected_fee = 2 * cfg.cost * gross_notional       # open + close on each leg
    assert t.equity == pytest.approx(10_000.0 - expected_fee, rel=1e-9)


def test_dispersion_filter_sits_out_when_low():
    panel = make_panel()
    # Force the filter ON and impossible to satisfy (pct=1.0 -> need >= max).
    t = XSPaperTrader(UNIVERSE, base_cfg(disp_pct=1.0, disp_win=40), starting_equity=10_000.0)
    t.tick(last_prices(panel), panel, ts=1, new_bar=True)
    assert t.legs == {}                 # sat out -> no book
    assert t.sat_out == 1


def test_kill_switch_flattens_on_sleeve_drawdown():
    panel = make_panel()
    ks = KillSwitch({"kill_drawdown_limit": 12.0}, flag_path="/tmp/.xs_test_kill", client=None)
    ks.deactivate()
    t = XSPaperTrader(UNIVERSE, base_cfg(stop_pct=0.99, size_fraction=1.0),
                      starting_equity=10_000.0, kill_switch=ks)
    prices = last_prices(panel)
    t.tick(prices, panel, ts=1, new_bar=True)
    assert len(t.legs) == 4

    # Drive a >12% book loss: crash both longs hard (stop_pct=0.99 so stops won't fire).
    crashed = dict(prices)
    crashed["AAA"] = t.legs["AAA"].entry * 0.40
    crashed["BBB"] = t.legs["BBB"].entry * 0.40
    t.tick(crashed, panel, ts=2, new_bar=False)
    assert ks.is_active()
    assert t.legs == {}                 # book flattened by the sleeve kill switch
    ks.deactivate()


def test_state_checkpoint_round_trip(tmp_path):
    """save_state -> load_state restores equity, open legs, counters, stop events."""
    panel = make_panel()
    t = XSPaperTrader(UNIVERSE, base_cfg(stop_pct=0.20), starting_equity=10_000.0)
    prices = last_prices(panel)
    t.tick(prices, panel, ts=1, new_bar=True)               # open a book
    crashed = dict(prices)
    crashed["AAA"] = t.legs["AAA"].entry * 0.74             # fire one stop
    t.check_stops(crashed, ts=2)
    path = tmp_path / "state.json"
    t.save_state(path)

    t2 = XSPaperTrader(UNIVERSE, base_cfg(stop_pct=0.20), starting_equity=10_000.0)
    assert t2.load_state(path) is True
    assert t2.equity == pytest.approx(t.equity)
    assert set(t2.legs.keys()) == set(t.legs.keys())
    assert t2.legs and all(t2.legs[s].entry == pytest.approx(t.legs[s].entry)
                           for s in t2.legs)
    assert t2.n_rebalances == t.n_rebalances
    assert len(t2.stop_events) == len(t.stop_events) == 1
    assert t2.stop_events[0].symbol == "AAA"
    assert t2.metrics()["n_stops"] == 1


def test_load_state_absent_is_fresh(tmp_path):
    t = XSPaperTrader(UNIVERSE, base_cfg(), starting_equity=10_000.0)
    assert t.load_state(tmp_path / "nope.json") is False
    assert t.equity == 10_000.0


def test_metrics_reports_slippage_and_weekly_sharpe():
    panel = make_panel()
    t = XSPaperTrader(UNIVERSE, base_cfg(stop_pct=0.20), starting_equity=10_000.0)
    prices = last_prices(panel)
    t.tick(prices, panel, ts=1, new_bar=True)
    crashed = dict(prices)
    crashed["AAA"] = t.legs["AAA"].entry * 0.76      # -24% -> -4pp slippage
    t.check_stops(crashed, ts=2)
    m = t.metrics()
    assert m["n_stops"] == 1
    assert m["assumed_stop_loss_pct"] == pytest.approx(-20.0)
    assert m["avg_stop_slippage_pp"] == pytest.approx(-4.0, abs=1e-6)
    assert "weekly_sharpe" in m and "max_drawdown" in m
