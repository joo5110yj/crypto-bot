"""Technical indicators → IndicatorSnapshot.

Wraps pandas-ta (0.4.71b0). Two hazards that shaped this code:
  1. pandas-ta 0.4.x changed positional signatures — every call here uses
     KEYWORD args (e.g. supertrend(..., length=10, multiplier=3.0)).
  2. Returned column names carry parameter suffixes that vary by version
     (e.g. 'SUPERT_10_3.0', 'MACDh_12_26_9'). We select columns by PREFIX,
     never by full literal name.

`indicator_frame(df)` computes every indicator as a full aligned series ONCE
(used by the backtester to avoid O(n^2) recompute). `calculate_all(df)` builds
a single IndicatorSnapshot from the latest bar and is the live entry point.

Producer of the contract in src/analysis/contracts.py.
"""
from __future__ import annotations

import math

import pandas as pd
import pandas_ta as ta

from src.analysis.contracts import IndicatorSnapshot, Tag
from src.utils.logger import get_logger

log = get_logger("indicators")

# Longest lookback (EMA 200) — need at least this many bars for a stable read.
MIN_ROWS = 200

# Fields that must be non-NaN for a snapshot to be valid/tradeable.
_CRITICAL = ("ema_200", "macd", "supertrend", "adx", "rsi", "atr", "bb_mid")


def _col(df: pd.DataFrame, prefix: str) -> pd.Series:
    """Return the first column whose name starts with `prefix` (case-insensitive)."""
    for name in df.columns:
        if str(name).upper().startswith(prefix.upper()):
            return df[name]
    raise KeyError(f"no column starting with {prefix!r} in {list(df.columns)}")


def indicator_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all indicators as full aligned series. NaN in the warmup region.

    Columns match IndicatorSnapshot scalar fields. Computed once; the backtester
    indexes rows from it, `calculate_all` takes the last row.
    """
    high, low, close, volume = df["high"], df["low"], df["close"], df["volume"]
    out = pd.DataFrame(index=df.index)
    out["close"] = close

    out["ema_9"] = ta.ema(close, length=9)
    out["ema_21"] = ta.ema(close, length=21)
    out["ema_50"] = ta.ema(close, length=50)
    out["ema_200"] = ta.ema(close, length=200)

    macd_df = ta.macd(close, fast=12, slow=26, signal=9)
    out["macd"] = _col(macd_df, "MACD_").values
    out["macd_signal"] = _col(macd_df, "MACDs_").values
    out["macd_hist"] = _col(macd_df, "MACDh_").values

    st_df = ta.supertrend(high, low, close, length=10, multiplier=3.0)
    out["supertrend"] = _col(st_df, "SUPERT_").values
    out["supertrend_dir"] = _col(st_df, "SUPERTd_").values

    adx_df = ta.adx(high, low, close, length=14)
    out["adx"] = _col(adx_df, "ADX_").values
    out["di_plus"] = _col(adx_df, "DMP_").values
    out["di_minus"] = _col(adx_df, "DMN_").values

    out["rsi"] = ta.rsi(close, length=14)
    stoch_df = ta.stochrsi(close)
    out["stochrsi_k"] = _col(stoch_df, "STOCHRSIk_").values
    out["stochrsi_d"] = _col(stoch_df, "STOCHRSId_").values
    out["roc"] = ta.roc(close, length=10)

    out["atr"] = ta.atr(high, low, close, length=14)
    bb_df = ta.bbands(close, length=20, std=2)
    out["bb_lower"] = _col(bb_df, "BBL_").values
    out["bb_mid"] = _col(bb_df, "BBM_").values
    out["bb_upper"] = _col(bb_df, "BBU_").values
    out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / out["bb_mid"]

    kc_df = ta.kc(high, low, close, length=20, scalar=2)
    out["kc_lower"] = _col(kc_df, "KCL").values
    out["kc_mid"] = _col(kc_df, "KCB").values
    out["kc_upper"] = _col(kc_df, "KCU").values

    vol_sma = ta.sma(volume, length=20)
    out["vol_sma"] = vol_sma
    out["vol_ratio"] = volume / vol_sma

    # TTM-style squeeze: Bollinger bands compressed INSIDE the Keltner channel.
    # squeeze_release fires on the bar volatility re-expands (BB exits KC).
    out["squeeze_on"] = (out["bb_lower"] > out["kc_lower"]) & (out["bb_upper"] < out["kc_upper"])
    out["squeeze_release"] = out["squeeze_on"].shift(1, fill_value=False) & (~out["squeeze_on"])
    return out


def _tags_for(r) -> dict:
    """Directional/fade tags from a row of indicator values."""
    def tag(bull: bool, bear: bool) -> Tag:
        return Tag.BULLISH if bull else (Tag.BEARISH if bear else Tag.NEUTRAL)

    return {
        "ema_stack": tag(r["ema_9"] > r["ema_21"] > r["ema_50"],
                         r["ema_9"] < r["ema_21"] < r["ema_50"]),
        "macd": tag(r["macd_hist"] > 0, r["macd_hist"] < 0),
        "supertrend": tag(r["supertrend_dir"] == 1, r["supertrend_dir"] == -1),
        "adx": Tag.BULLISH if r["adx"] > 25 else Tag.NEUTRAL,
        "rsi": tag(r["rsi"] < 30, r["rsi"] > 70),
        "stochrsi": tag(r["stochrsi_k"] > r["stochrsi_d"], r["stochrsi_k"] < r["stochrsi_d"]),
        "roc": tag(r["roc"] > 0, r["roc"] < 0),
        "bbands": tag(r["close"] < r["bb_lower"], r["close"] > r["bb_upper"]),
        "volume": Tag.BULLISH if r["vol_ratio"] > 1 else Tag.NEUTRAL,
    }


def snapshot_from_row(r, timestamp_ms: int = 0) -> IndicatorSnapshot | None:
    """Build an IndicatorSnapshot from an indicator_frame row. None if NaN (warmup)."""
    if any(r[k] is None or (isinstance(r[k], float) and math.isnan(r[k])) for k in _CRITICAL):
        return None
    return IndicatorSnapshot(
        close=float(r["close"]),
        ema_9=float(r["ema_9"]), ema_21=float(r["ema_21"]),
        ema_50=float(r["ema_50"]), ema_200=float(r["ema_200"]),
        macd=float(r["macd"]), macd_signal=float(r["macd_signal"]), macd_hist=float(r["macd_hist"]),
        supertrend=float(r["supertrend"]), supertrend_dir=int(r["supertrend_dir"]),
        adx=float(r["adx"]), di_plus=float(r["di_plus"]), di_minus=float(r["di_minus"]),
        rsi=float(r["rsi"]), stochrsi_k=float(r["stochrsi_k"]), stochrsi_d=float(r["stochrsi_d"]),
        roc=float(r["roc"]), atr=float(r["atr"]),
        bb_upper=float(r["bb_upper"]), bb_mid=float(r["bb_mid"]),
        bb_lower=float(r["bb_lower"]), bb_width=float(r["bb_width"]),
        kc_upper=float(r["kc_upper"]), kc_mid=float(r["kc_mid"]), kc_lower=float(r["kc_lower"]),
        vol_sma=float(r["vol_sma"]), vol_ratio=float(r["vol_ratio"]),
        tags=_tags_for(r),
        raw={"squeeze_on": bool(r.get("squeeze_on", False)),
             "squeeze_release": bool(r.get("squeeze_release", False))},
        timestamp=timestamp_ms,
    )


def calculate_all(df: pd.DataFrame) -> IndicatorSnapshot:
    """Compute every indicator from the latest CLOSED bar of `df` (live entry point).

    Raises ValueError if there are too few rows or the final readings are NaN.
    """
    if len(df) < MIN_ROWS:
        raise ValueError(
            f"calculate_all needs >= {MIN_ROWS} rows for stable indicators, got {len(df)}"
        )
    frame = indicator_frame(df)
    ts = int(df["close_time"].iloc[-1].value // 1_000_000) if "close_time" in df else 0
    snap = snapshot_from_row(frame.iloc[-1], ts)
    if snap is None:
        raise ValueError("indicator(s) NaN at final bar (insufficient/garbage data?)")
    return snap
