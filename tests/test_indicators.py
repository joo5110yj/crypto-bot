"""Tests for indicators.calculate_all against synthetic OHLCV.

Uses the mock kline generator to build trending / ranging / volatile series and
checks the directional tags, supertrend direction, and NaN/row guards.
"""
import math

import pandas as pd
import pytest

from src.analysis.contracts import Tag
from src.analysis.indicators import MIN_ROWS, calculate_all
from src.data.data_manager import KLINE_COLUMNS, NUMERIC
from src.data.mock_binance import generate_klines


def _df(symbol="BTCUSDT", tf="1h", limit=320, trend=0.0, vol=0.01, seed=7):
    raw = generate_klines(symbol, tf, limit=limit, trend=trend, vol=vol, seed=seed)
    df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c])
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    return df


def test_all_fields_finite():
    snap = calculate_all(_df(trend=0.002))
    for name in ("close", "ema_9", "ema_200", "macd", "supertrend", "adx",
                 "rsi", "atr", "bb_upper", "bb_mid", "bb_lower", "kc_mid", "vol_ratio"):
        val = getattr(snap, name)
        assert isinstance(val, float) and math.isfinite(val), f"{name}={val}"


def test_uptrend_tags_and_supertrend():
    snap = calculate_all(_df(trend=0.006, seed=1))
    assert snap.tags["ema_stack"] is Tag.BULLISH
    assert snap.supertrend_dir == 1
    assert snap.ema_stack_bullish


def test_downtrend_tags_and_supertrend():
    snap = calculate_all(_df(trend=-0.006, seed=2))
    assert snap.tags["ema_stack"] is Tag.BEARISH
    assert snap.supertrend_dir == -1
    assert snap.ema_stack_bearish


def test_adx_stronger_on_trend_than_range():
    trending = calculate_all(_df(trend=0.008, vol=0.004, seed=3))
    ranging = calculate_all(_df(trend=0.0, vol=0.004, seed=3))
    assert trending.adx > ranging.adx


def test_bb_width_larger_when_volatile():
    calm = calculate_all(_df(trend=0.0, vol=0.003, seed=4))
    wild = calculate_all(_df(trend=0.0, vol=0.03, seed=4))
    assert wild.bb_width > calm.bb_width


def test_vol_ratio_positive():
    snap = calculate_all(_df())
    assert snap.vol_ratio > 0


def test_too_few_rows_raises():
    with pytest.raises(ValueError, match=f">= {MIN_ROWS} rows"):
        calculate_all(_df(limit=MIN_ROWS - 50))


def test_tags_cover_all_groups():
    snap = calculate_all(_df(trend=0.002))
    assert set(snap.tags) == {"ema_stack", "macd", "supertrend", "adx",
                              "rsi", "stochrsi", "roc", "bbands", "volume"}
    assert all(isinstance(v, Tag) for v in snap.tags.values())
