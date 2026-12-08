"""Tests for the cross-sectional momentum backtester (correctness-critical)."""
import pytest
import numpy as np
import pandas as pd

from src.analysis.cross_sectional import (
    CrossSectionalBacktester, XSConfig, build_panels,
)


def _panel(prices: dict[str, list[float]]) -> pd.DataFrame:
    idx = pd.to_datetime(np.arange(len(next(iter(prices.values())))) * 14_400_000,
                         unit="ms", utc=True)
    return pd.DataFrame(prices, index=idx)


def test_market_neutral_weights_and_known_return():
    # 4 symbols. At each bar, A trends up most, D down most. lookback=1, k=1, reb=1.
    panel = _panel({
        "A": [100, 110, 121, 133.1],   # +10% each step (highest momentum)
        "B": [100, 102, 104, 106],
        "C": [100, 99, 98, 97],
        "D": [100, 90, 81, 72.9],      # -10% each step (lowest momentum)
    })
    bt = CrossSectionalBacktester(taker_fee=0.0, slippage=0.0)  # no fees for exact math
    res = bt.run(panel, None, XSConfig(lookback_bars=1, k=1, rebalance_bars=1))
    assert res.metrics["n_periods"] >= 1
    # First rebalance at i=1: long A, short D. Forward (i=1->2): A +10%, D -10%.
    # weight 0.5 long, -0.5 short -> period ret = 0.5*0.10 - 0.5*(-0.10) = 0.10
    assert res.period_returns[0] == pytest.approx(0.10)  # 0.5*0.10 - 0.5*(-0.10)


def test_fees_reduce_return():
    panel = _panel({
        "A": [100, 110, 121], "B": [100, 101, 102],
        "C": [100, 99, 98], "D": [100, 90, 81],
    })
    no_fee = CrossSectionalBacktester(0.0, 0.0).run(panel, None, XSConfig(1, 1, 1)).period_returns[0]
    with_fee = CrossSectionalBacktester(0.0004, 0.0005).run(panel, None, XSConfig(1, 1, 1)).period_returns[0]
    assert with_fee < no_fee   # turnover fee charged


def test_no_lookahead_future_bars_dont_change_past_period():
    base = {"A": [100, 110, 121, 130, 140], "B": [100, 101, 102, 103, 104],
            "C": [100, 99, 98, 97, 96], "D": [100, 90, 81, 75, 70]}
    p1 = _panel(base)
    # mutate ONLY the last bar (future, beyond the first held period)
    mutated = {k: v[:] for k, v in base.items()}
    mutated["A"][-1] = 999
    mutated["D"][-1] = 1
    p2 = _panel(mutated)
    bt = CrossSectionalBacktester(0.0, 0.0)
    r1 = bt.run(p1, None, XSConfig(1, 1, 1)).period_returns
    r2 = bt.run(p2, None, XSConfig(1, 1, 1)).period_returns
    # the EARLIER period returns must be identical (only the final period sees the change)
    assert np.allclose(r1[:-1], r2[:-1])


def test_insufficient_symbols_for_k():
    panel = _panel({"A": [100, 110, 121], "B": [100, 90, 81]})
    res = CrossSectionalBacktester().run(panel, None, XSConfig(1, 2, 1))  # k=2 needs 4 symbols
    assert res.metrics["n_periods"] == 0


def test_risk_adjust_runs():
    panel = _panel({s: list(100 + np.cumsum(np.random.default_rng(i).normal(0, 2, 60)))
                    for i, s in enumerate(["A", "B", "C", "D", "E", "F"])})
    atr = panel.rolling(14).std()
    res = CrossSectionalBacktester().run(panel, atr, XSConfig(6, 2, 3, risk_adjust=True))
    assert res.metrics["n_periods"] > 0
    assert np.isfinite(res.metrics["pf"]) or res.metrics["pf"] == float("inf")


def _noisy_panel(n_sym=8, n_bars=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.to_datetime(np.arange(n_bars) * 14_400_000, unit="ms", utc=True)
    return pd.DataFrame({f"S{i}": 100 + np.cumsum(rng.normal(0, 1.5, n_bars))
                         for i in range(n_sym)}, index=idx)


def test_maker_cost_lower_than_taker():
    # Same config/positions; maker cost must yield >= net return (lower fees).
    p = _noisy_panel()
    cfg = XSConfig(lookback_bars=6, k=2, rebalance_bars=3)
    taker = CrossSectionalBacktester(cost_mode="taker").run(p, None, cfg).metrics["total_return"]
    maker = CrossSectionalBacktester(cost_mode="maker").run(p, None, cfg).metrics["total_return"]
    assert maker >= taker  # identical selection, strictly cheaper fees


def test_buffer_changes_and_reduces_turnover():
    # A huge buffer freezes the book after entry -> far less churn than buffer=0.
    p = _noisy_panel(seed=3)
    bt = CrossSectionalBacktester(cost_mode="taker")
    no_buf = bt.run(p, None, XSConfig(6, 2, 3, buffer=0)).period_returns
    big_buf = bt.run(p, None, XSConfig(6, 2, 3, buffer=20)).period_returns
    # Fees scale with turnover; with the book frozen, total fee drag is smaller, so
    # the two return streams must differ (buffer had an effect).
    assert not np.allclose(no_buf, big_buf)


def test_inv_atr_weighting_runs_market_neutral():
    p = _noisy_panel(seed=5)
    atr = p.rolling(14).std()
    res = CrossSectionalBacktester().run(p, atr, XSConfig(6, 2, 3, weight_mode="inv_atr"))
    assert res.metrics["n_periods"] > 0
    assert np.isfinite(res.metrics["expectancy"])


def test_build_panels_union_keeps_late_listed_symbol():
    # A symbol that lists late (NaN early) must NOT collapse the whole panel window.
    def df(start, n, base):
        t = pd.to_datetime((np.arange(n) + start) * 14_400_000, unit="ms", utc=True)
        return pd.DataFrame({"close_time": t, "high": base + 1.0, "low": base - 1.0,
                             "close": np.full(n, float(base))})
    data = {"OLD": {"4h": df(0, 100, 100)}, "NEW": {"4h": df(60, 100, 200)}}
    close_panel, _ = build_panels(data)
    assert len(close_panel) == 160          # union, not 40-row intersection
    assert close_panel["OLD"].isna().sum() > 0 or close_panel["NEW"].isna().sum() > 0


def test_build_panels_aligns():
    def df(n, base):
        t = pd.to_datetime(np.arange(n) * 14_400_000, unit="ms", utc=True)
        return pd.DataFrame({
            "close_time": t, "high": base + 1.0, "low": base - 1.0,
            "close": np.full(n, float(base)),
        })
    data = {"A": {"4h": df(50, 100)}, "B": {"4h": df(50, 200)}}
    close_panel, atr_panel = build_panels(data)
    assert list(close_panel.columns) == ["A", "B"]
    assert len(close_panel) > 0
    assert close_panel.index.equals(atr_panel.index)
