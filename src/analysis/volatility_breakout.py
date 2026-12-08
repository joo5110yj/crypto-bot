"""Volatility-breakout strategy (research idea #2).

Thesis: explosive moves follow compression. Detect a Bollinger "squeeze"
(bands compressed inside the Keltner channel), then enter when volatility
re-expands (squeeze releases) AND a volume spike confirms conviction. Direction
is the breakout direction (close vs the bands / mid). Ride it with a trailing
stop — we want the explosive move, not trend continuation.

Uses snapshot.raw["squeeze_release"] (computed in indicators.indicator_frame).
Same signature as signal_generator.generate_signal (pluggable signal_fn).
"""
from __future__ import annotations

from typing import Optional

from src.analysis.contracts import IndicatorSnapshot
from src.models import Direction, RegimeState, TradeSignal
from src.utils.logger import get_logger

log = get_logger("volatility_breakout")


def generate_signal(symbol: str, snapshots: dict[str, IndicatorSnapshot],
                    regime_state: RegimeState, funding_rate: float,
                    oi_bias: Optional[str], cfg: dict, tier: int = 1) -> Optional[TradeSignal]:
    # Use the base/confirmation timeframe (1h) so the squeeze-release bar isn't
    # missed by sparse alignment.
    snap = snapshots.get(cfg.get("breakout_timeframe", "1h")) or snapshots.get("15m")
    if snap is None:
        return None

    if not snap.raw.get("squeeze_release", False):
        return None

    vol_spike = float(cfg.get("vb_vol_spike", 1.5))
    if snap.vol_ratio < vol_spike:
        return None

    # Direction = breakout side. Prefer an actual band break; else side of mid.
    if snap.close > snap.bb_upper:
        direction = Direction.LONG
    elif snap.close < snap.bb_lower:
        direction = Direction.SHORT
    else:
        direction = Direction.LONG if snap.close > snap.bb_mid else Direction.SHORT

    entry = snap.close
    atr = snap.atr
    stop_mult = float(cfg.get("vb_stop_atr", 1.5))
    risk = stop_mult * atr
    stop = entry - direction.sign * risk
    if stop <= 0:
        return None

    confidence = min(60.0 + (snap.vol_ratio - vol_spike) * 20.0, 100.0)
    reasons = [
        "Squeeze release (BB exited Keltner)",
        f"Volume spike vol_ratio={snap.vol_ratio:.2f} (>{vol_spike})",
        f"Breakout {direction.value}, trail stop {stop_mult}xATR",
    ]
    return TradeSignal(symbol=symbol, direction=direction, entry=entry, stop=stop,
                       confidence=confidence, trailing_flag=True, tp=None,
                       reasons=reasons, regime=regime_state.regime, tier=tier)
