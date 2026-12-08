"""Mean-reversion signal generator for the RANGING regime.

Caller guarantees the regime is RANGING. Strategy: fade Bollinger-band
extremes back toward the midline.
  - SHORT when price pushes the upper band AND RSI confirms exhaustion.
  - LONG  when price pushes the lower band AND RSI confirms oversold.
Exit is an explicit take-profit at the band midline (no trailing); the stop
sits just past the band so a real breakout takes us out cheaply.

Returns None when there is no extreme / no exhaustion / required data missing.
"""
from __future__ import annotations

from typing import Optional

from src.analysis.contracts import IndicatorSnapshot
from src.models import Direction, Regime, TradeSignal
from src.utils.logger import get_logger

log = get_logger("meanrev_module")

_FADE_TF = "15m"               # timeframe the fade is read on
_RSI_SHORT_MIN = 65.0          # need RSI this high to fade the top
_RSI_LONG_MAX = 35.0           # need RSI this low to fade the bottom
_STOP_ATR_BUFFER = 0.5         # stop sits this many ATRs beyond the band
_BASE_CONFIDENCE = 50.0
_ADX_RANGING_CONFIRM = 20.0


def _compute_confidence(snap: IndicatorSnapshot, direction: Direction) -> float:
    """Base + bonuses for RSI extremity, band penetration depth, and low ADX."""
    confidence = _BASE_CONFIDENCE

    # RSI extremity bonus.
    if direction is Direction.SHORT:
        confidence += min((snap.rsi - _RSI_SHORT_MIN), 20.0) if snap.rsi > _RSI_SHORT_MIN else 0.0
    else:
        confidence += min((_RSI_LONG_MAX - snap.rsi), 20.0) if snap.rsi < _RSI_LONG_MAX else 0.0

    # Depth past the band (relative to band width) bonus.
    band = snap.bb_upper - snap.bb_lower
    if band > 0:
        if direction is Direction.SHORT:
            depth = (snap.close - snap.bb_upper) / band
        else:
            depth = (snap.bb_lower - snap.close) / band
        if depth > 0:
            confidence += min(depth * 100.0, 15.0)

    # Low ADX confirms the range (mean reversion likelier to hold).
    if snap.adx < _ADX_RANGING_CONFIRM:
        confidence += 10.0

    return min(confidence, 100.0)


def generate(
    symbol: str,
    snapshots: dict[str, IndicatorSnapshot],
    cfg: dict,
    tier: int = 1,
) -> Optional[TradeSignal]:
    """Generate a mean-reversion TradeSignal or return None.

    cfg keys: min_confidence (default 60). Stop buffer is ATR-based.
    """
    snap = snapshots.get(_FADE_TF)
    if snap is None:
        log.debug("meanrev [%s]: missing %s snapshot", symbol, _FADE_TF)
        return None

    # --- decide which extreme, if any, we are fading ---
    at_upper = snap.close >= snap.bb_upper and snap.rsi >= _RSI_SHORT_MIN
    at_lower = snap.close <= snap.bb_lower and snap.rsi <= _RSI_LONG_MAX

    if at_upper:
        direction = Direction.SHORT
    elif at_lower:
        direction = Direction.LONG
    else:
        log.debug(
            "meanrev [%s]: no fade setup (close=%.4f bb_u=%.4f bb_l=%.4f rsi=%.1f)",
            symbol, snap.close, snap.bb_upper, snap.bb_lower, snap.rsi,
        )
        return None

    entry = snap.close
    tp = snap.bb_mid  # target the midline

    # Stop sits just past the band, clamped so it stays on the losing side of entry.
    if direction is Direction.SHORT:
        stop = max(snap.bb_upper, entry) + _STOP_ATR_BUFFER * snap.atr
    else:
        stop = min(snap.bb_lower, entry) - _STOP_ATR_BUFFER * snap.atr

    if stop <= 0:
        log.warning("meanrev [%s]: computed stop <= 0, skipping", symbol)
        return None
    # Midline must be a real profit target relative to entry.
    if direction is Direction.SHORT and tp >= entry:
        return None
    if direction is Direction.LONG and tp <= entry:
        return None

    confidence = _compute_confidence(snap, direction)
    min_conf = float(cfg.get("min_confidence", 60.0))
    if confidence < min_conf:
        log.debug("meanrev [%s]: confidence %.1f below %.1f", symbol, confidence, min_conf)
        return None

    reasons = [
        f"Fade {'upper' if direction is Direction.SHORT else 'lower'} BB band",
        f"RSI={snap.rsi:.1f} confirms {'exhaustion' if direction is Direction.SHORT else 'oversold'}",
        f"TP at midline {tp:.4f}",
        f"ADX={snap.adx:.1f} (range)",
    ]

    signal = TradeSignal(
        symbol=symbol, direction=direction, entry=entry, stop=stop,
        confidence=confidence, trailing_flag=False, tp=tp,
        reasons=reasons, regime=Regime.RANGING, tier=tier,
    )
    log.info(
        "meanrev [%s]: %s fade @ entry=%.4f stop=%.4f tp=%.4f conf=%.1f",
        symbol, direction.value, entry, stop, tp, confidence,
    )
    return signal
