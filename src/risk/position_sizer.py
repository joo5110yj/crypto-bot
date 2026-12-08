"""Fixed-risk position sizing with a mandatory liquidation-buffer check.

Sizing philosophy (disciplined): risk a fixed fraction of equity per trade,
derive quantity from the stop distance, and REJECT any trade whose stop sits too
close to the isolated liquidation price. The buffer check is the single most
important line of defence against account death — a stop must trigger long
before liquidation does.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.models import Direction, TradeSignal
from src.utils.logger import get_logger

log = get_logger("position_sizer")

_MAINT_MARGIN_RATE = 0.005   # rough isolated maintenance margin rate


@dataclass
class SizingResult:
    approved: bool
    qty: float = 0.0
    notional: float = 0.0
    risk_amount: float = 0.0
    liquidation_price: float = 0.0
    reason: str = ""


def _round_step(qty: float, step: float) -> float:
    """Round DOWN to the symbol's quantity step size."""
    if step <= 0:
        return qty
    return math.floor(qty / step) * step


def liquidation_price(direction: Direction, entry: float, leverage: float) -> float:
    """Approximate isolated-margin liquidation price."""
    if direction is Direction.LONG:
        return entry * (1 - 1 / leverage + _MAINT_MARGIN_RATE)
    return entry * (1 + 1 / leverage - _MAINT_MARGIN_RATE)


class PositionSizer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.risk_percent = float(cfg.get("risk_percent", 1.0))
        self.risk_cap = float(cfg.get("risk_percent_hard_cap", 2.0))
        self.tier2_divisor = float(cfg.get("tier2_risk_divisor", 2))
        self.buffer_pct = float(cfg.get("liquidation_buffer_pct", 0.60))
        self.max_leverage = float(cfg.get("max_leverage", 10))

    def size(self, signal: TradeSignal, equity: float, leverage: float | None = None,
             symbol_filters: dict | None = None, tier: int | None = None) -> SizingResult:
        """Compute an approved, exchange-valid quantity for `signal`, or reject.

        symbol_filters: {"step_size", "min_qty", "min_notional"} from exchangeInfo.
        """
        leverage = float(leverage or self.max_leverage)
        tier = tier if tier is not None else signal.tier
        filters = symbol_filters or {}
        step = float(filters.get("step_size", 0.0))
        min_qty = float(filters.get("min_qty", 0.0))
        min_notional = float(filters.get("min_notional", 0.0))

        if equity <= 0:
            return SizingResult(False, reason="non-positive equity")

        # Effective risk %: hard-capped, halved for tier-2 alts.
        risk_pct = min(self.risk_percent, self.risk_cap)
        if tier >= 2:
            risk_pct /= self.tier2_divisor
        risk_amount = equity * risk_pct / 100.0

        risk_per_unit = signal.risk_per_unit
        if risk_per_unit <= 0:
            return SizingResult(False, reason="zero risk-per-unit (entry == stop)")

        # --- mandatory liquidation-buffer check ---
        liq = liquidation_price(signal.direction, signal.entry, leverage)
        liq_distance = abs(signal.entry - liq)
        if liq_distance <= 0:
            return SizingResult(False, reason="degenerate liquidation distance")
        if risk_per_unit > self.buffer_pct * liq_distance:
            return SizingResult(
                False, liquidation_price=liq,
                reason=(f"stop too close to liquidation: risk/unit {risk_per_unit:.4f} > "
                        f"{self.buffer_pct:.0%} of liq distance {liq_distance:.4f} "
                        f"(reduce leverage or widen the gap)"),
            )

        # --- quantity from fixed risk ---
        qty = _round_step(risk_amount / risk_per_unit, step)
        if qty <= 0 or qty < min_qty:
            return SizingResult(False, liquidation_price=liq,
                                reason=f"qty {qty} below min_qty {min_qty} after rounding")

        notional = qty * signal.entry
        if min_notional and notional < min_notional:
            return SizingResult(False, liquidation_price=liq,
                                reason=f"notional {notional:.2f} below min {min_notional}")

        # Cap notional by available leverage (margin can't exceed equity).
        if notional > equity * leverage:
            return SizingResult(False, liquidation_price=liq,
                                reason=f"notional {notional:.2f} exceeds equity*leverage")

        log.debug("sized %s: qty=%s notional=%.2f risk=%.2f liq=%.4f",
                  signal.symbol, qty, notional, risk_amount, liq)
        return SizingResult(True, qty=qty, notional=notional, risk_amount=risk_amount,
                            liquidation_price=liq, reason="approved")
