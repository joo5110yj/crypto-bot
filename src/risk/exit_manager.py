"""Exit manager — how open positions are managed and closed.

Returns an ExitDecision per evaluation (called every 15–30s on a separate tick
from signal generation); the execution layer carries it out. Keeps its own
per-symbol management state (initial risk, best price, breakeven/partial flags)
so the shared PositionState model stays clean.

Rules (design spec §Exit Manager):
  - Trend trades: trail by atr_trail × ATR; move to breakeven at +1R; scale out
    partial_exit_ratio at +partial_exit_at_r, remainder trails.
  - Mean-reversion trades: exit at the midline TP (handled by the resting TP
    order); the exit manager only intervenes for emergencies / max hold.
  - Emergency close: regime turns CHAOTIC (ATR spike) or funding flips violently
    against the position.
  - Max hold time cap to stop funding bleed on stalled positions.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.analysis.contracts import IndicatorSnapshot
from src.models import Direction, PositionState, Regime
from src.utils.logger import get_logger

log = get_logger("exit_manager")


class ExitAction(str, Enum):
    HOLD = "HOLD"
    UPDATE_STOP = "UPDATE_STOP"
    PARTIAL_CLOSE = "PARTIAL_CLOSE"
    CLOSE = "CLOSE"


@dataclass
class ExitDecision:
    action: ExitAction
    new_stop: float | None = None
    close_ratio: float = 0.0
    reason: str = ""


class ExitManager:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.atr_trail = float(cfg.get("atr_trail_multiplier", 1.5))
        self.breakeven_r = float(cfg.get("breakeven_at_r", 1.0))
        self.partial_at_r = float(cfg.get("partial_exit_at_r", 2.0))
        self.partial_ratio = float(cfg.get("partial_exit_ratio", 0.30))
        self.max_hold_hours = float(cfg.get("max_hold_hours", 48))
        self.funding_extreme = float(cfg.get("funding_extreme_threshold", 0.001))
        self._mgmt: dict[str, dict] = {}

    # ------------------------------------------------------------------ #
    def register(self, position: PositionState, initial_stop: float) -> None:
        """Record a freshly opened position's management state."""
        self._mgmt[position.symbol] = {
            "initial_risk": max(abs(position.entry - initial_stop), 1e-9),
            "best": position.entry,
            "breakeven_done": False,
            "partial_done": False,
        }

    def on_closed(self, symbol: str) -> None:
        self._mgmt.pop(symbol, None)

    # ------------------------------------------------------------------ #
    def evaluate(self, position: PositionState, snapshot: IndicatorSnapshot,
                 regime: Regime, funding_rate: float, now_ms: int,
                 trailing: bool = True, tp: float | None = None) -> ExitDecision:
        """Decide what to do with one open position this tick."""
        mgmt = self._mgmt.get(position.symbol)
        if mgmt is None:
            self.register(position, position.stop_price or position.entry)
            mgmt = self._mgmt[position.symbol]

        d = position.side
        sign = d.sign
        mark = position.mark_price or position.entry

        # --- emergency: regime turned chaotic ---
        if regime is Regime.CHAOTIC:
            return ExitDecision(ExitAction.CLOSE, reason="emergency: regime CHAOTIC")

        # --- emergency: funding flips violently against the position ---
        # LONG pays when funding positive; SHORT pays when negative.
        funding_cost_sign = funding_rate * sign      # >0 means we are paying
        if funding_cost_sign >= 2 * self.funding_extreme:
            return ExitDecision(ExitAction.CLOSE,
                                reason=f"emergency: funding {funding_rate:.5f} against position")

        # --- max hold time ---
        if (now_ms - position.opened_at) / 3_600_000 >= self.max_hold_hours:
            return ExitDecision(ExitAction.CLOSE, reason="max hold time reached")

        # --- mean-reversion: TP order rests on the exchange; otherwise hold ---
        if not trailing:
            return ExitDecision(ExitAction.HOLD, reason="meanrev: TP rests on exchange")

        # --- trend management ---
        mgmt["best"] = max(mgmt["best"], mark) if d is Direction.LONG else min(mgmt["best"], mark)
        risk = mgmt["initial_risk"]
        r_now = (mark - position.entry) * sign / risk

        # partial scale-out (once)
        if not mgmt["partial_done"] and r_now >= self.partial_at_r:
            mgmt["partial_done"] = True
            return ExitDecision(ExitAction.PARTIAL_CLOSE, close_ratio=self.partial_ratio,
                                reason=f"partial {self.partial_ratio:.0%} at +{self.partial_at_r}R")

        # breakeven move (once)
        if not mgmt["breakeven_done"] and r_now >= self.breakeven_r:
            mgmt["breakeven_done"] = True
            return ExitDecision(ExitAction.UPDATE_STOP, new_stop=position.entry,
                                reason="move to breakeven at +1R")

        # trailing stop
        trail = mgmt["best"] - sign * self.atr_trail * snapshot.atr
        improves = (d is Direction.LONG and trail > position.stop_price) or \
                   (d is Direction.SHORT and trail < position.stop_price)
        if improves:
            return ExitDecision(ExitAction.UPDATE_STOP, new_stop=trail,
                                reason=f"trail to {trail:.4f}")

        return ExitDecision(ExitAction.HOLD, reason="hold")
