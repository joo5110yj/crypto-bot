"""Tests for src/ml/order_flow.py — synthetic data only, no live files."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.order_flow import (
    build_order_flow_panel,
    cvd,
    cvd_change,
    taker_delta,
    taker_delta_smooth,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TZ = "UTC"


def _make_df(
    volume: list[float],
    taker_buy_base: list[float],
    n_bars: int | None = None,
) -> pd.DataFrame:
    """Construct a minimal synthetic OHLCV-style DataFrame."""
    n = n_bars or len(volume)
    close_times = pd.date_range(
        "2024-01-01", periods=n, freq="4h", tz=_TZ
    )
    return pd.DataFrame(
        {
            "close_time": close_times,
            "volume": volume,
            "taker_buy_base": taker_buy_base,
        }
    )


# ---------------------------------------------------------------------------
# taker_delta
# ---------------------------------------------------------------------------

class TestTakerDelta:
    def test_all_buy(self):
        """Bar where all volume is taker-buy → delta = +1."""
        df = _make_df([100.0], [100.0])
        result = taker_delta(df)
        assert result.iloc[0] == pytest.approx(1.0)

    def test_all_sell(self):
        """Bar where taker_buy_base == 0 → delta = -1."""
        df = _make_df([100.0], [0.0])
        result = taker_delta(df)
        assert result.iloc[0] == pytest.approx(-1.0)

    def test_balanced(self):
        """Balanced bar (50/50) → delta = 0."""
        df = _make_df([100.0], [50.0])
        result = taker_delta(df)
        assert result.iloc[0] == pytest.approx(0.0)

    def test_bounded(self):
        """Values are always within [-1, 1] even with edge inputs."""
        df = _make_df([100.0, 100.0, 0.0], [200.0, -50.0, 0.0])
        result = taker_delta(df)
        assert (result >= -1.0).all()
        assert (result <= 1.0).all()

    def test_zero_volume_no_div_error(self):
        """Zero-volume bar must return 0.0 without raising."""
        df = _make_df([0.0], [0.0])
        result = taker_delta(df)
        assert result.iloc[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# cvd
# ---------------------------------------------------------------------------

class TestCVD:
    def test_monotone_increasing_on_net_buy(self):
        """Consistent net-buy bars → CVD is monotonically non-decreasing."""
        vols = [100.0] * 5
        buys = [70.0] * 5   # net +40 each bar
        df = _make_df(vols, buys)
        result = cvd(df)
        diffs = result.diff().dropna()
        assert (diffs > 0).all(), "CVD should increase for net-buy bars"

    def test_monotone_decreasing_on_net_sell(self):
        """Consistent net-sell bars → CVD is monotonically non-increasing."""
        vols = [100.0] * 5
        buys = [30.0] * 5   # net -40 each bar
        df = _make_df(vols, buys)
        result = cvd(df)
        diffs = result.diff().dropna()
        assert (diffs < 0).all(), "CVD should decrease for net-sell bars"

    def test_cumulative_value(self):
        """Manual check: 3 bars with net +20, -10, +30 → 20, 10, 40."""
        # net delta per bar: 2*buy - vol
        # bar0: 2*60-100=+20, bar1: 2*45-100=-10, bar2: 2*65-100=+30
        df = _make_df([100.0, 100.0, 100.0], [60.0, 45.0, 65.0])
        result = cvd(df)
        expected = [20.0, 10.0, 40.0]
        for i, exp in enumerate(expected):
            assert result.iloc[i] == pytest.approx(exp)


# ---------------------------------------------------------------------------
# cvd_change
# ---------------------------------------------------------------------------

class TestCVDChange:
    def test_one_bar_difference(self):
        """cvd_change(1) equals the per-bar net delta normalised by volume."""
        vols = [100.0, 100.0, 100.0]
        buys = [60.0, 45.0, 65.0]
        df = _make_df(vols, buys)
        result = cvd_change(df, n=1)
        # bar0: cvd diff = 20, roll_vol = 100 → 0.2 (shift gives NaN → delta=nan→0 or finite)
        # bar1: cvd diff = 10-20 = -10, roll_vol = 100 → -0.10
        # bar2: cvd diff = 40-10 = 30, roll_vol = 100 → 0.30
        assert result.iloc[1] == pytest.approx(-0.10, abs=1e-9)
        assert result.iloc[2] == pytest.approx(0.30, abs=1e-9)

    def test_zero_volume_guard(self):
        """Zero-volume bars must not produce inf or NaN."""
        df = _make_df([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        result = cvd_change(df, n=1)
        assert result.isna().sum() == 0
        assert np.isfinite(result.values).all()

    def test_invalid_n_raises(self):
        """n < 1 must raise ValueError."""
        df = _make_df([100.0], [50.0])
        with pytest.raises(ValueError):
            cvd_change(df, n=0)


# ---------------------------------------------------------------------------
# No-lookahead guarantee
# ---------------------------------------------------------------------------

class TestNoLookahead:
    """Feature value at bar t must be unchanged when future bars are appended."""

    def _base_df(self, n: int = 10) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        vols = rng.uniform(50, 200, n).tolist()
        buys = [rng.uniform(0, v) for v in vols]
        return _make_df(vols, buys)

    def test_taker_delta_no_lookahead(self):
        base = self._base_df(10)
        extra = self._base_df(5)
        extended = pd.concat([base, extra], ignore_index=True)
        # Reindex close_time to be contiguous
        extended["close_time"] = pd.date_range(
            "2024-01-01", periods=15, freq="4h", tz=_TZ
        )

        short = taker_delta(base)
        full  = taker_delta(extended)
        pd.testing.assert_series_equal(
            short.reset_index(drop=True),
            full.iloc[:10].reset_index(drop=True),
            check_names=False,
        )

    def test_cvd_change_no_lookahead(self):
        base = self._base_df(10)
        extra = self._base_df(5)
        extended = pd.concat([base, extra], ignore_index=True)
        extended["close_time"] = pd.date_range(
            "2024-01-01", periods=15, freq="4h", tz=_TZ
        )

        short = cvd_change(base, n=3)
        full  = cvd_change(extended, n=3)
        pd.testing.assert_series_equal(
            short.reset_index(drop=True),
            full.iloc[:10].reset_index(drop=True),
            check_names=False,
        )


# ---------------------------------------------------------------------------
# build_order_flow_panel
# ---------------------------------------------------------------------------

class TestBuildOrderFlowPanel:
    _EXPECTED_COLUMNS = {
        "taker_delta",
        "taker_delta_smooth3",
        "cvd",
        "cvd_change_1",
        "cvd_change_6",
    }

    def _make_symbol_df(self, n: int = 50, seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        vols = rng.uniform(100, 500, n)
        buys = rng.uniform(0, 1, n) * vols
        close_times = pd.date_range("2024-01-01", periods=n, freq="4h", tz=_TZ)
        return pd.DataFrame(
            {
                "close_time": close_times,
                "volume": vols,
                "taker_buy_base": buys,
            }
        )

    def test_single_symbol_columns_and_index(self):
        df = self._make_symbol_df(50)
        data = {"BTCUSDT": {"4h": df}}
        panels = build_order_flow_panel(data)

        assert "BTCUSDT" in panels
        panel = panels["BTCUSDT"]

        # Correct columns
        assert set(panel.columns) == self._EXPECTED_COLUMNS

        # Index is close_time (tz-aware UTC)
        assert panel.index.name == "close_time"
        assert panel.index.tz is not None
        assert str(panel.index.tz) == "UTC"

    def test_no_nan_after_warmup(self):
        """After the 6-bar warmup window, no NaN should appear in the panel."""
        df = self._make_symbol_df(100)
        data = {"ETHUSDT": {"4h": df}}
        panels = build_order_flow_panel(data)
        panel = panels["ETHUSDT"]
        # cvd_change_6 needs 6 bars; after that everything finite
        tail = panel.iloc[6:]
        assert tail.isna().sum().sum() == 0, (
            f"Unexpected NaNs after warmup:\n{tail.isna().sum()}"
        )

    def test_multi_symbol(self):
        """Panel is built independently for each symbol."""
        data = {
            sym: {"4h": self._make_symbol_df(30, seed=i)}
            for i, sym in enumerate(["BTCUSDT", "ETHUSDT", "SOLUSDT"])
        }
        panels = build_order_flow_panel(data)
        assert set(panels.keys()) == {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
        for sym, panel in panels.items():
            assert set(panel.columns) == self._EXPECTED_COLUMNS
            assert len(panel) == 30

    def test_missing_timeframe_skipped(self):
        """Symbol with no base_tf entry is silently skipped."""
        data = {"BTCUSDT": {"1h": self._make_symbol_df(30)}}
        panels = build_order_flow_panel(data, base_tf="4h")
        assert "BTCUSDT" not in panels
