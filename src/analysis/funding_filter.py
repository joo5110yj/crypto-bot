"""Funding-rate / open-interest filter applied to raw trade signals.

Funding is a first-class signal here: we avoid joining the crowded side (paying
to hold), lean in when open interest confirms our direction, and reject trades
whose projected funding cost would eat too much of the expected move.

apply() returns (possibly-adjusted signal or None, reasons[]). It never mutates
the input signal in place; when it shrinks confidence it builds a new signal.
"""
from __future__ import annotations

import dataclasses
from typing import Optional

from src.models import Direction, TradeSignal
from src.utils.logger import get_logger

log = get_logger("funding_filter")

_SHRINK_PENALTY = 15.0   # confidence points removed when funding is mildly crowded
_OI_BONUS = 10.0         # confidence points added when OI agrees with direction


def _with_confidence(signal: TradeSignal, new_conf: float) -> TradeSignal:
    """Clone a signal with a clamped confidence (TradeSignal validates 0–100)."""
    return dataclasses.replace(signal, confidence=max(0.0, min(100.0, new_conf)))


def apply(
    signal: TradeSignal,
    funding_rate: float,
    oi_bias: Optional[str],
    cfg: dict,
    projected_cost: Optional[float] = None,
    expected_move: Optional[float] = None,
) -> tuple[Optional[TradeSignal], list[str]]:
    """Filter/adjust a raw signal against funding and open interest.

    - Crowded funding: positive funding = crowded longs paying shorts. A new
      LONG into strongly positive funding is the crowded side → block; mildly
      crowded → shrink confidence. Symmetric for SHORT into negative funding.
    - OI agreement: oi_bias "long_buildup" + LONG (or "short_buildup" + SHORT)
      adds a confidence bonus.
    - Funding-cost gate: if projected_cost and expected_move are given and the
      cost exceeds funding_cost_max_pct_of_move × expected_move → reject.

    cfg keys: funding_expensive_threshold (0.0005), funding_cost_max_pct_of_move (0.25).
    """
    reasons: list[str] = []
    threshold = float(cfg.get("funding_expensive_threshold", 0.0005))
    cost_max_pct = float(cfg.get("funding_cost_max_pct_of_move", 0.25))

    # --- crowded-side check ---
    # LONG is crowded when funding strongly positive; SHORT when strongly negative.
    crowded = (
        (signal.direction is Direction.LONG and funding_rate >= threshold)
        or (signal.direction is Direction.SHORT and funding_rate <= -threshold)
    )
    if crowded:
        # Hard block when funding is at least 2x the expensive threshold.
        if abs(funding_rate) >= 2 * threshold:
            reasons.append(
                f"Blocked: {signal.direction.value} into crowded funding "
                f"{funding_rate:.5f} (>= 2x {threshold})"
            )
            log.info("funding_filter [%s]: %s", signal.symbol, reasons[-1])
            return None, reasons
        # Otherwise shrink confidence.
        signal = _with_confidence(signal, signal.confidence - _SHRINK_PENALTY)
        reasons.append(
            f"Shrunk: {signal.direction.value} funding {funding_rate:.5f} crowded "
            f"(-{_SHRINK_PENALTY} conf)"
        )

    # --- open-interest agreement bonus ---
    if oi_bias:
        agrees = (
            (oi_bias == "long_buildup" and signal.direction is Direction.LONG)
            or (oi_bias == "short_buildup" and signal.direction is Direction.SHORT)
        )
        if agrees:
            signal = _with_confidence(signal, signal.confidence + _OI_BONUS)
            reasons.append(f"OI agrees ({oi_bias}): +{_OI_BONUS} conf")

    # --- funding-cost gate ---
    if projected_cost is not None and expected_move is not None and expected_move > 0:
        budget = cost_max_pct * expected_move
        if projected_cost > budget:
            reasons.append(
                f"Rejected: projected funding cost {projected_cost:.4f} > "
                f"{cost_max_pct:.0%} of expected move {expected_move:.4f}"
            )
            log.info("funding_filter [%s]: %s", signal.symbol, reasons[-1])
            return None, reasons

    if not reasons:
        reasons.append("Funding/OI neutral — passed through")
    return signal, reasons
