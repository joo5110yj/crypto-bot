"""Funding-driven contrarian strategy (research idea #1).

Thesis (crypto-native, flagged in the design spec): extreme funding marks a
crowded side paying to hold. Fade it — SHORT when funding is strongly positive
(crowded longs), LONG when strongly negative (crowded shorts) — but only with a
confirmation that the move is exhausted, so we don't fade a healthy trend.

NOTE on OI divergence: Binance only retains ~30 days of open-interest history,
far short of the 6-month walk-forward window, so OI cannot be backtested here.
We substitute RSI exhaustion (price stalling at an extreme) as the entry trigger
— a reasonable proxy for "the crowded side is running out of steam".

Same signature as signal_generator.generate_signal so it drops into the
backtester's pluggable signal_fn.
"""
from __future__ import annotations

from typing import Optional

from src.analysis.contracts import IndicatorSnapshot
from src.models import Direction, RegimeState, TradeSignal
from src.utils.logger import get_logger

log = get_logger("funding_contrarian")


def generate_signal(symbol: str, snapshots: dict[str, IndicatorSnapshot],
                    regime_state: RegimeState, funding_rate: float,
                    oi_bias: Optional[str], cfg: dict, tier: int = 1) -> Optional[TradeSignal]:
    thresh = float(cfg.get("fc_funding_threshold", 0.0005))
    if abs(funding_rate) < thresh:
        return None

    snap = snapshots.get(cfg.get("entry_timeframe", "15m")) or snapshots.get("1h")
    if snap is None:
        return None

    rsi_short = float(cfg.get("fc_rsi_short", 68))
    rsi_long = float(cfg.get("fc_rsi_long", 32))

    # Crowded longs (funding +) → fade short, needs overbought RSI.
    if funding_rate >= thresh and snap.rsi >= rsi_short:
        direction = Direction.SHORT
    # Crowded shorts (funding −) → fade long, needs oversold RSI.
    elif funding_rate <= -thresh and snap.rsi <= rsi_long:
        direction = Direction.LONG
    else:
        return None

    entry = snap.close
    atr = snap.atr
    stop_mult = float(cfg.get("fc_stop_atr", 1.0))
    tp_r = float(cfg.get("fc_tp_r", 1.5))           # reward:risk for the fade
    risk = stop_mult * atr
    if direction is Direction.LONG:
        stop, tp = entry - risk, entry + tp_r * risk
    else:
        stop, tp = entry + risk, entry - tp_r * risk

    if stop <= 0 or tp <= 0:
        return None

    confidence = min(60.0 + (abs(funding_rate) / thresh) * 5.0, 100.0)
    reasons = [
        f"Fade crowded funding {funding_rate:+.5f} (|f|>{thresh})",
        f"RSI={snap.rsi:.1f} confirms exhaustion",
        f"TP {tp_r}R, stop {stop_mult}xATR",
    ]
    return TradeSignal(symbol=symbol, direction=direction, entry=entry, stop=stop,
                       confidence=confidence, trailing_flag=False, tp=tp,
                       reasons=reasons, regime=regime_state.regime, tier=tier)
