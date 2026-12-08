"""Signal generator — the analysis pipeline's single entry point.

regime → route to the allowed module → apply the funding/OI filter → enforce
the minimum-confidence threshold. Every produced signal and every rejection is
logged with a reason (the signals table in the journal mirrors this).
"""
from __future__ import annotations

from typing import Optional

from src.analysis import funding_filter, meanrev_module, trend_module
from src.analysis.contracts import IndicatorSnapshot
from src.models import Regime, RegimeState, TradeSignal
from src.utils.logger import get_logger

log = get_logger("signal_generator")


def generate_signal(
    symbol: str,
    snapshots: dict[str, IndicatorSnapshot],
    regime_state: RegimeState,
    funding_rate: float,
    oi_bias: Optional[str],
    cfg: dict,
    tier: int = 1,
    projected_cost: Optional[float] = None,
    expected_move: Optional[float] = None,
) -> Optional[TradeSignal]:
    """Produce a final, filtered TradeSignal for `symbol`, or None to stand down.

    Flow:
      1. Non-tradeable regime (CHAOTIC) → stand down.
      2. Route: TRENDING → trend_module, RANGING → meanrev_module.
      3. funding_filter.apply on the raw signal (may block / shrink / boost).
      4. Reject if final confidence < cfg["min_confidence"].
    """
    if not regime_state.is_tradeable:
        log.info("signal_gen [%s]: sit out — regime %s", symbol, regime_state.regime.value)
        return None

    # --- route by regime ---
    if regime_state.regime is Regime.TRENDING:
        raw = trend_module.generate(symbol, snapshots, cfg, tier=tier)
    elif regime_state.regime is Regime.RANGING:
        if not cfg.get("enable_mean_reversion", True):
            log.info("signal_gen [%s]: sit out RANGING — mean-reversion disabled", symbol)
            return None
        raw = meanrev_module.generate(symbol, snapshots, cfg, tier=tier)
    else:  # defensive: is_tradeable already excludes this
        log.info("signal_gen [%s]: unhandled regime %s", symbol, regime_state.regime.value)
        return None

    if raw is None:
        log.debug("signal_gen [%s]: %s module produced no signal", symbol, regime_state.regime.value)
        return None

    # --- funding / OI filter ---
    filtered, reasons = funding_filter.apply(
        raw, funding_rate, oi_bias, cfg,
        projected_cost=projected_cost, expected_move=expected_move,
    )
    if filtered is None:
        log.info("signal_gen [%s]: rejected by funding filter — %s", symbol, "; ".join(reasons))
        return None

    # --- minimum-confidence gate ---
    min_conf = float(cfg.get("min_confidence", 60.0))
    if filtered.confidence < min_conf:
        log.info(
            "signal_gen [%s]: rejected — confidence %.1f < %.1f",
            symbol, filtered.confidence, min_conf,
        )
        return None

    # carry filter reasoning into the signal for the journal
    filtered.reasons = list(filtered.reasons) + reasons
    log.info(
        "signal_gen [%s]: %s %s @ %.4f stop %.4f conf %.1f",
        symbol, regime_state.regime.value, filtered.direction.value,
        filtered.entry, filtered.stop, filtered.confidence,
    )
    return filtered
