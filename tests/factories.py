"""Test factories for analysis-layer objects.

make_snapshot() returns a neutral IndicatorSnapshot (price ~100, ranging) that
tests override field-by-field to construct trending / ranging / extreme cases.
"""
from __future__ import annotations

from src.analysis.contracts import IndicatorSnapshot


def make_snapshot(**overrides) -> IndicatorSnapshot:
    base = dict(
        close=100.0,
        ema_9=100.0, ema_21=100.0, ema_50=100.0, ema_200=100.0,
        macd=0.0, macd_signal=0.0, macd_hist=0.0,
        supertrend=98.0, supertrend_dir=1,
        adx=15.0, di_plus=20.0, di_minus=20.0,
        rsi=50.0, stochrsi_k=50.0, stochrsi_d=50.0, roc=0.0,
        atr=2.0,
        bb_upper=104.0, bb_mid=100.0, bb_lower=96.0, bb_width=0.08,
        kc_upper=104.0, kc_mid=100.0, kc_lower=96.0,
        vol_sma=1000.0, vol_ratio=1.0,
        tags={}, raw={}, timestamp=0,
    )
    base.update(overrides)
    return IndicatorSnapshot(**base)


def uptrend_snapshot(**overrides) -> IndicatorSnapshot:
    """Strong, aligned uptrend: EMA stack 9>21>50, supertrend up, high ADX."""
    d = dict(ema_9=103.0, ema_21=102.0, ema_50=100.0, supertrend_dir=1,
             adx=32.0, di_plus=30.0, di_minus=10.0, macd_hist=0.5,
             rsi=55.0, vol_ratio=1.3, close=103.0)
    d.update(overrides)
    return make_snapshot(**d)


def downtrend_snapshot(**overrides) -> IndicatorSnapshot:
    """Strong, aligned downtrend: EMA stack 9<21<50, supertrend down, high ADX."""
    d = dict(ema_9=97.0, ema_21=98.0, ema_50=100.0, supertrend_dir=-1,
             adx=32.0, di_plus=10.0, di_minus=30.0, macd_hist=-0.5,
             rsi=45.0, vol_ratio=1.3, close=97.0)
    d.update(overrides)
    return make_snapshot(**d)


def ranging_snapshot(**overrides) -> IndicatorSnapshot:
    """Tight range: low ADX, narrow Bollinger band."""
    d = dict(adx=12.0, bb_width=0.02)
    d.update(overrides)
    return make_snapshot(**d)
