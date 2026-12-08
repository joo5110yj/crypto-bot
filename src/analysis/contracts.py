"""Analysis-layer contracts shared by the Phase-2 parallel modules.

`indicators.py` PRODUCES an IndicatorSnapshot; `regime.py`, `trend_module.py`,
and `meanrev_module.py` CONSUME it. Locking this here lets those modules be
built and unit-tested in parallel against synthetic snapshots, without waiting
on the indicators implementation.

Pairs with src/models.py (TradeSignal / RegimeState / Direction / Regime).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Tag(str, Enum):
    """Per-indicator directional read."""
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


@dataclass
class IndicatorSnapshot:
    """All indicators for ONE symbol on ONE timeframe, at the latest closed bar.

    Producer: indicators.calculate_all(df) -> IndicatorSnapshot.
    Values are the most-recent closed-bar readings. `tags` holds the
    bullish/bearish/neutral read per indicator group (keys below). `raw` is an
    escape hatch for extra series/values a consumer might want without growing
    this contract.

    Standard `tags` keys: "ema_stack", "macd", "supertrend", "adx", "rsi",
    "stochrsi", "roc", "bbands", "volume".
    """
    close: float

    # --- trend ---
    ema_9: float
    ema_21: float
    ema_50: float
    ema_200: float
    macd: float
    macd_signal: float
    macd_hist: float
    supertrend: float
    supertrend_dir: int          # +1 uptrend, -1 downtrend
    adx: float
    di_plus: float
    di_minus: float

    # --- momentum ---
    rsi: float
    stochrsi_k: float
    stochrsi_d: float
    roc: float

    # --- volatility ---
    atr: float
    bb_upper: float
    bb_mid: float
    bb_lower: float
    bb_width: float              # (upper-lower)/mid, regime uses this
    kc_upper: float
    kc_mid: float
    kc_lower: float

    # --- volume ---
    vol_sma: float
    vol_ratio: float             # current volume / vol_sma

    # --- meta ---
    tags: dict[str, Tag] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    timestamp: int = 0

    @property
    def ema_stack_bullish(self) -> bool:
        return self.ema_9 > self.ema_21 > self.ema_50

    @property
    def ema_stack_bearish(self) -> bool:
        return self.ema_9 < self.ema_21 < self.ema_50
