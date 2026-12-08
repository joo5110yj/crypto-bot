"""Tests for src/ml/dataset.py.

Uses small deterministic synthetic OHLCV frames to verify:
- Output DataFrame contract columns
- Triple-barrier labeling correctness (label=1 when target hit first)
- label=0 when stop hit first
- Timeout → label=0
- Same-candle tie-break: stop wins → label=0
- r_distance = abs(entry_price - stop_price)
- No-lookahead: appending future bars does not change entry detection
- base_rate returns mean label
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.ml.dataset import _EVENT_COLS, _label_triple_barrier, base_rate, build_events
from src.models import Direction

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_4H_MS = 14_400_000   # 4h in milliseconds
_1H_MS = 3_600_000    # 1h in milliseconds
_BASE_EPOCH_MS = 1_700_000_000_000  # ~ Nov 2023

# Seeds (1, 2) + trend=0.004 + vol=0.012 confirmed to fire signals (7+ in warmup+30)
_SEED_4H = 1
_SEED_1H = 2
_N_4H = 260
_N_1H = 1040


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------

def _make_kline_df(symbol: str, tf: str, n: int, trend: float,
                   vol: float = 0.012, seed: int = 1) -> pd.DataFrame:
    """Build a DataFrame in the shared contract format using mock_binance."""
    from src.data.mock_binance import generate_klines
    from src.data.data_manager import KLINE_COLUMNS, NUMERIC

    raw = generate_klines(symbol, tf, limit=n, trend=trend, vol=vol, seed=seed)
    df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c])
    df["open_time"]  = pd.to_datetime(df["open_time"],  unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for c in ["quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]:
        df[c] = pd.to_numeric(df[c])
    return df


def _make_uptrend_data() -> dict:
    """One symbol, strong consistent uptrend (seeds 1/2, confirmed to fire signals)."""
    df4h = _make_kline_df("TESTUSDT", "4h", _N_4H, trend=0.004, vol=0.012, seed=_SEED_4H)
    df1h = _make_kline_df("TESTUSDT", "1h", _N_1H, trend=0.004, vol=0.012, seed=_SEED_1H)
    return {"TESTUSDT": {"4h": df4h, "1h": df1h}}


def _make_cfg() -> dict:
    """ML dataset config: mean-reversion off, entry TF = 1h."""
    from src.utils.config import load_config
    cfg = dict(load_config().settings)
    cfg["enable_mean_reversion"] = False
    cfg["entry_timeframe"] = "1h"
    return cfg


# ---------------------------------------------------------------------------
# Unit tests for _label_triple_barrier helper
# ---------------------------------------------------------------------------

def _make_bars(highs: list, lows: list, start_ms: int = _BASE_EPOCH_MS,
               interval_ms: int = _1H_MS):
    """Build (close_times, highs, lows) numpy arrays for _label_triple_barrier."""
    n = len(highs)
    cts = np.array([start_ms + i * interval_ms for i in range(n)], dtype="int64")
    return cts, np.array(highs, dtype="float64"), np.array(lows, dtype="float64")


def test_label_long_target_hit_first():
    """LONG: bar HIGH >= entry+r before any LOW <= entry-r → label=1."""
    entry, r = 100.0, 2.0
    # bar0 neutral, bar1 target (high=102.5 >= 102)
    cts, h, lo = _make_bars([101.0, 102.5, 100.0], [99.0, 99.0, 98.0])
    label, lt = _label_triple_barrier(cts, h, lo, entry, r, Direction.LONG, 10)
    assert label == 1
    assert lt == int(cts[1])


def test_label_long_stop_hit_first():
    """LONG: bar LOW <= entry-r before HIGH reaches target → label=0."""
    entry, r = 100.0, 2.0
    # bar1 low=97.9 <= 98 triggers stop
    cts, h, lo = _make_bars([101.0, 101.5, 103.0], [99.0, 97.9, 99.0])
    label, lt = _label_triple_barrier(cts, h, lo, entry, r, Direction.LONG, 10)
    assert label == 0
    assert lt == int(cts[1])


def test_label_long_timeout():
    """LONG: neither barrier hit within max_hold_bars → label=0, label_time=last bar."""
    entry, r = 100.0, 10.0  # very wide barriers — won't trigger on 3 bars
    cts, h, lo = _make_bars([101.0, 101.5, 102.0], [99.0, 98.5, 98.0])
    label, lt = _label_triple_barrier(cts, h, lo, entry, r, Direction.LONG, 3)
    assert label == 0
    assert lt == int(cts[2])  # last checked bar


def test_label_same_candle_tiebreak_conservative():
    """Same candle crosses both barriers → stop wins (conservative) → label=0."""
    entry, r = 100.0, 2.0
    # One bar: high=103 (>= +1R=102) AND low=97 (<= -1R=98) — both hit
    cts, h, lo = _make_bars([103.0], [97.0])
    label, lt = _label_triple_barrier(cts, h, lo, entry, r, Direction.LONG, 10)
    assert label == 0
    assert lt == int(cts[0])


def test_label_short_target_hit_first():
    """SHORT: bar LOW <= entry-r (target) before HIGH >= entry+r (stop) → label=1."""
    entry, r = 100.0, 2.0
    # SHORT +1R target = low <= 98; -1R stop = high >= 102
    # bar1: low=97.8 <= 98
    cts, h, lo = _make_bars([101.0, 100.5, 99.0], [99.0, 97.8, 97.0])
    label, lt = _label_triple_barrier(cts, h, lo, entry, r, Direction.SHORT, 10)
    assert label == 1
    assert lt == int(cts[1])


def test_label_short_stop_hit_first():
    """SHORT: bar HIGH >= entry+r (stop) before reaching target → label=0."""
    entry, r = 100.0, 2.0
    # bar1 high=102.5 >= 102 triggers stop
    cts, h, lo = _make_bars([101.0, 102.5, 99.0], [99.0, 99.0, 97.0])
    label, lt = _label_triple_barrier(cts, h, lo, entry, r, Direction.SHORT, 10)
    assert label == 0
    assert lt == int(cts[1])


# ---------------------------------------------------------------------------
# Integration tests on build_events (require signals to fire)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def events_fixture():
    """Shared events DataFrame built once for the integration tests."""
    cfg  = _make_cfg()
    data = _make_uptrend_data()
    evts = build_events(data, {}, cfg)
    return evts


def test_build_events_output_columns(events_fixture):
    """events must have EXACTLY the contract columns in the declared order."""
    assert list(events_fixture.columns) == _EVENT_COLS


def test_build_events_has_signals(events_fixture):
    """Uptrend data with seeds 1/2 must fire at least one signal."""
    assert len(events_fixture) > 0, (
        "Expected signals from strong uptrend data — check synthetic data generation"
    )


def test_build_events_r_distance(events_fixture):
    """r_distance must equal abs(entry_price - stop_price) for every row."""
    diff = (events_fixture["entry_price"] - events_fixture["stop_price"]).abs()
    pd.testing.assert_series_equal(
        diff, events_fixture["r_distance"],
        check_names=False, rtol=1e-9,
    )


def test_build_events_label_values(events_fixture):
    """Labels are integers 0 or 1 only."""
    assert set(events_fixture["label"].unique()).issubset({0, 1})


def test_build_events_sorted_by_entry_time(events_fixture):
    """Output rows must be sorted ascending by entry_time."""
    et = events_fixture["entry_time"].tolist()
    assert et == sorted(et)


def test_build_events_no_lookahead():
    """Appending future bars must not change entry detection on the original window.

    entry_time, entry_price, stop_price, direction must be identical for all
    rows whose entry_time falls within the original data window.
    """
    cfg  = _make_cfg()
    data = _make_uptrend_data()

    # Build events on the original data (no extra future bars)
    events_orig = build_events(copy.deepcopy(data), {}, cfg)

    # Extend each timeframe by 20 (4h) / 80 (1h) bars with a price jump
    symbol  = "TESTUSDT"
    df4h_orig = data[symbol]["4h"]
    df1h_orig = data[symbol]["1h"]

    last4h_ct = int(df4h_orig["close_time"].iloc[-1].value // 1_000_000)
    last1h_ct = int(df1h_orig["close_time"].iloc[-1].value // 1_000_000)

    extra_4h = _make_kline_df("TESTUSDT", "4h", 20, trend=0.005, seed=99)
    extra_1h = _make_kline_df("TESTUSDT", "1h", 80, trend=0.005, seed=100)

    # Re-stamp extra bars to start immediately after original data
    # (mock data uses current-time epoch; we force correct timestamps)
    for df_extra, last_ct, interval in [
        (extra_4h, last4h_ct, _4H_MS),
        (extra_1h, last1h_ct, _1H_MS),
    ]:
        n = len(df_extra)
        new_ot = [last_ct + 1 + i * interval for i in range(n)]
        new_ct = [last_ct + interval + i * interval for i in range(n)]
        df_extra["open_time"]  = pd.to_datetime(new_ot,  unit="ms", utc=True)
        df_extra["close_time"] = pd.to_datetime(new_ct,  unit="ms", utc=True)

    data_ext = copy.deepcopy(data)
    data_ext[symbol]["4h"] = pd.concat([df4h_orig, extra_4h], ignore_index=True)
    data_ext[symbol]["1h"] = pd.concat([df1h_orig, extra_1h], ignore_index=True)

    events_ext = build_events(data_ext, {}, cfg)

    # Filter extended events to within the original time window
    max_t = int(df4h_orig["close_time"].iloc[-1].value // 1_000_000)
    orig_in_window = events_orig[events_orig["entry_time"] <= max_t].reset_index(drop=True)
    ext_in_window  = events_ext[events_ext["entry_time"] <= max_t].reset_index(drop=True)

    entry_cols = ["symbol", "entry_time", "entry_price", "stop_price", "direction"]
    pd.testing.assert_frame_equal(
        orig_in_window[entry_cols],
        ext_in_window[entry_cols],
        check_like=False,
    )


def test_base_rate_returns_mean_label(events_fixture):
    """base_rate(events) must equal events['label'].mean() to float precision."""
    expected = float(events_fixture["label"].mean())
    assert abs(base_rate(events_fixture) - expected) < 1e-9


def test_base_rate_empty():
    """base_rate on an empty DataFrame returns NaN."""
    import math
    empty = pd.DataFrame(columns=_EVENT_COLS)
    assert math.isnan(base_rate(empty))
