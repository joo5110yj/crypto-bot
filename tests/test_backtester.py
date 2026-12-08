"""Tests for the backtester: runs on mock data + checks liquidation accounting."""
import pandas as pd

from src.analysis.backtester import Backtester, _liq_price
from src.data.data_manager import KLINE_COLUMNS, NUMERIC
from src.data.mock_binance import generate_klines
from src.models import Direction, TradeSignal, Regime

CFG = {
    "taker_fee": 0.0004, "slippage_pct": 0.0005, "max_leverage": 10,
    "risk_percent": 1.0, "funding_interval_hours": 8, "atr_trail_multiplier": 1.5,
    "partial_exit_at_r": 2.0, "partial_exit_ratio": 0.30, "breakeven_at_r": 1.0,
    "max_hold_hours": 48, "min_confidence": 60,
    "adx_trending_threshold": 25, "adx_ranging_threshold": 20,
    "atr_chaotic_multiplier": 2.0, "funding_extreme_threshold": 0.001,
}


def _df(symbol, tf, limit, trend, seed):
    raw = generate_klines(symbol, tf, limit=limit, trend=trend, seed=seed)
    df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c])
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    return df


def test_run_completes_and_reports():
    data = {
        "BTCUSDT": {
            "4h": _df("BTCUSDT", "4h", 400, 0.004, 1),
            "1h": _df("BTCUSDT", "1h", 700, 0.003, 1),
            "15m": _df("BTCUSDT", "15m", 1000, 0.002, 1),
        }
    }
    bt = Backtester(CFG, tiers={"BTCUSDT": 1}, starting_equity=10_000, base_tf="1h")
    result = bt.run(data)
    assert "n_trades" in result.metrics
    assert len(result.equity_curve) >= 1
    assert isinstance(result.report(), str)
    assert "BACKTEST RESULT" in result.report()


def test_empty_data_safe():
    bt = Backtester(CFG)
    result = bt.run({"BTCUSDT": {}})  # missing base tf
    assert result.metrics.get("n_trades", 0) == 0


def test_liquidation_price_sides():
    long_liq = _liq_price(Direction.LONG, 100.0, 10)
    short_liq = _liq_price(Direction.SHORT, 100.0, 10)
    assert long_liq < 100 < short_liq
    # ~10% away at 10x (minus maintenance)
    assert 89 < long_liq < 91
    assert 109 < short_liq < 111


def test_no_intrabar_lookahead_breakeven_stop():
    """A bar that pokes above +1R then dips must NOT be breakeven-stopped on the
    same bar: the breakeven stop only rests AFTER the bar that triggered it.

    Root-cause regression test — the buggy ordering trailed/breakeven'd using the
    bar's high, then checked the bar's low against the just-raised stop (lookahead).
    """
    bt = Backtester(CFG)
    sig = TradeSignal("BTCUSDT", Direction.LONG, entry=100.0, stop=98.0,
                      confidence=70, regime=Regime.TRENDING)
    pos = bt._open(sig, t=0)
    # Bar: opens 100.5, spikes to 102.5 (> +1R), dips to 99.5, closes 101.
    # The original resting stop is ~98 (entry-side), nowhere near 99.5.
    out = bt._manage(pos, "BTCUSDT", t=3_600_000, open_=100.5, high=102.5,
                     low=99.5, close=101.0, fr_times=None, fr_rates=None)
    assert out is None, f"falsely exited intrabar: {out}"
    # breakeven should now be armed for the NEXT bar.
    assert pos["breakeven_done"] is True
    assert pos["stop"] >= pos["entry"] - 1e-9


def test_real_stop_still_triggers():
    """Sanity: a bar that genuinely trades through the resting stop still exits."""
    bt = Backtester(CFG)
    sig = TradeSignal("BTCUSDT", Direction.LONG, entry=100.0, stop=98.0,
                      confidence=70, regime=Regime.TRENDING)
    pos = bt._open(sig, t=0)
    out = bt._manage(pos, "BTCUSDT", t=3_600_000, open_=99.5, high=99.8,
                     low=97.0, close=97.5, fr_times=None, fr_rates=None)
    assert out is not None and out.exit_reason in ("stop", "gap_stop")


def test_liquidation_recorded_as_large_loss():
    bt = Backtester(CFG)
    sig = TradeSignal("BTCUSDT", Direction.LONG, entry=100, stop=98,
                      confidence=70, regime=Regime.TRENDING)
    pos = bt._open(sig, t=0)
    trade = bt._realize(pos, exit_price=pos["liq"], t=1, reason="gap_stop", liquidated=True)
    assert trade.liquidated
    assert trade.r_multiple < -1.0   # worse than a normal -1R stop-out
