"""Market-regime detector for the Binance USDT-M Futures bot.

Primary classification logic
=============================
Direction is read from the **4h** snapshot first; if absent, falls back to
**1h**.  Entry-level confirmation from 15m/5m is not used here — the regime
module is intentionally coarse-grained.

Regime priority (evaluated in order)
--------------------------------------
1. CHAOTIC  — overrides everything; bot sits out entirely.
   Triggered by any of:
   a. ATR spike: current ATR > atr_chaotic_multiplier × 20-period avg ATR
      (supplied via `atr_history_avg`; falls back to snapshot.raw["atr_avg"]
       when the kwarg is absent; if neither is available, condition is skipped).
   b. Extreme funding: |funding_rate| ≥ funding_extreme_threshold.
   c. Liquidation wick: bar range (high–low) ≥ 3× |close−open| AND the
      absolute range > 1× ATR.  (Proxy for high-impact, wick-heavy bars where
      liquidations drove price but closed near open.)

2. TRENDING — adx > adx_trending_threshold AND EMA stack aligned (9>21>50 for
   bull, 9<21<50 for bear) AND supertrend_dir agrees with the EMA direction.

3. RANGING  — adx < adx_ranging_threshold AND bb_width < RANGING_BB_WIDTH_MAX
   (0.04, i.e. ≤4% band-width relative to mid — a "tight, stable" band).

4. Default  — CHAOTIC (sit out when ambiguous / between thresholds).

Strength (0–100)
-----------------
- TRENDING:  scaled linearly from adx_trending_threshold (→0) to 50 (→100),
  capped at 100.  Bonus +10 if supertrend_dir and EMA stack agree.
- RANGING:   inversely scaled from adx_ranging_threshold (→0) down to 0
  (→100). Capped at 100.
- CHAOTIC:   always 100 (we are maximally uncertain).

`since_n_candles` is always 0; the caller (regime persistence tracker) must
maintain duration.
"""
from __future__ import annotations

from typing import Optional

from src.analysis.contracts import IndicatorSnapshot
from src.models import Regime, RegimeState
from src.utils.logger import get_logger

log = get_logger(__name__)

# Timeframe preference order for the primary direction read.
_DIRECTION_TF_PRIORITY = ("4h", "1h", "15m", "5m")

# Ranging: Bollinger band-width relative to mid must be below this threshold
# for the market to be considered "tight / stable".  0.04 = 4% of mid price.
_RANGING_BB_WIDTH_MAX: float = 0.04

# Liquidation-wick heuristic parameters.
# A bar is flagged as wick-driven when both conditions hold:
#   range_ratio  ≥ WICK_RANGE_RATIO  (range / body  ≥ 3)
#   range_abs_atr ≥ 1.0              (range ≥ 1× ATR — ensures it is material)
_WICK_RANGE_BODY_RATIO: float = 3.0
_WICK_RANGE_ATR_RATIO: float = 1.0


def _pick_primary_snapshot(
    snapshots: dict[str, IndicatorSnapshot],
) -> Optional[IndicatorSnapshot]:
    """Return the highest-priority available snapshot for regime classification."""
    for tf in _DIRECTION_TF_PRIORITY:
        if tf in snapshots:
            return snapshots[tf]
    return None


def _get_atr_avg(
    tf: str,
    snap: IndicatorSnapshot,
    atr_history_avg: Optional[dict[str, float]],
) -> Optional[float]:
    """Resolve the 20-period ATR average for a given timeframe.

    Resolution order:
    1. `atr_history_avg[tf]` kwarg (caller computed it externally).
    2. `snap.raw["atr_avg"]` escape-hatch field.
    3. None → ATR-spike chaotic condition is skipped.
    """
    if atr_history_avg and tf in atr_history_avg:
        return atr_history_avg[tf]
    if "atr_avg" in snap.raw:
        return float(snap.raw["atr_avg"])
    return None


def _is_chaotic(
    snap: IndicatorSnapshot,
    tf: str,
    funding_rate: Optional[float],
    atr_history_avg: Optional[dict[str, float]],
    atr_chaotic_mult: float,
    funding_threshold: float,
) -> tuple[bool, str]:
    """Return (is_chaotic, reason_string)."""
    # --- a. ATR spike ---
    atr_avg = _get_atr_avg(tf, snap, atr_history_avg)
    if atr_avg is not None and atr_avg > 0:
        if snap.atr > atr_chaotic_mult * atr_avg:
            return True, (
                f"ATR spike: {snap.atr:.4f} > {atr_chaotic_mult}×avg({atr_avg:.4f})"
            )

    # --- b. Extreme funding rate ---
    if funding_rate is not None and abs(funding_rate) >= funding_threshold:
        return True, f"Extreme funding: |{funding_rate}| ≥ {funding_threshold}"

    # --- c. Liquidation wick heuristic ---
    # We need a rough bar range.  Reconstruct from bb_width when raw OHLC is
    # absent: fall back gracefully so the check only fires when ATR is
    # meaningful.  If raw "high" and "low" are available, use them directly.
    high = snap.raw.get("high")
    low = snap.raw.get("low")
    open_ = snap.raw.get("open")
    if high is not None and low is not None and open_ is not None:
        bar_range = float(high) - float(low)
        body = abs(snap.close - float(open_))
        if body > 0 and bar_range >= _WICK_RANGE_BODY_RATIO * body:
            if snap.atr > 0 and bar_range >= _WICK_RANGE_ATR_RATIO * snap.atr:
                return True, (
                    f"Liquidation wick: range({bar_range:.4f}) ≥ "
                    f"{_WICK_RANGE_BODY_RATIO}× body({body:.4f}) "
                    f"and ≥ {_WICK_RANGE_ATR_RATIO}× ATR({snap.atr:.4f})"
                )

    return False, ""


def _trending_strength(snap: IndicatorSnapshot, adx_threshold: float) -> float:
    """Compute 0–100 strength for a TRENDING classification."""
    # Scale ADX: threshold → 0, threshold+25 → 100, capped at 100.
    raw = (snap.adx - adx_threshold) / 25.0 * 100.0
    strength = min(max(raw, 0.0), 100.0)

    # Bonus for supertrend agreement with EMA stack direction.
    bullish = snap.ema_stack_bullish and snap.supertrend_dir == 1
    bearish = snap.ema_stack_bearish and snap.supertrend_dir == -1
    if bullish or bearish:
        strength = min(strength + 10.0, 100.0)

    return round(strength, 2)


def _ranging_strength(snap: IndicatorSnapshot, adx_ranging_threshold: float) -> float:
    """Compute 0–100 strength for a RANGING classification.

    The lower the ADX (relative to ranging threshold) and the tighter the
    Bollinger band, the stronger the ranging signal.
    """
    # ADX component: adx_ranging_threshold → 0 strength, 0 → 100 strength.
    adx_component = (1.0 - snap.adx / adx_ranging_threshold) * 100.0
    adx_component = min(max(adx_component, 0.0), 100.0)

    # BB-width component: 0 → tight (100), RANGING_BB_WIDTH_MAX → 0.
    bb_component = (1.0 - snap.bb_width / _RANGING_BB_WIDTH_MAX) * 100.0
    bb_component = min(max(bb_component, 0.0), 100.0)

    strength = (adx_component + bb_component) / 2.0
    return round(strength, 2)


def detect_regime(
    snapshots: dict[str, IndicatorSnapshot],
    cfg: dict,
    funding_rate: float | None = None,
    atr_history_avg: dict[str, float] | None = None,
) -> RegimeState:
    """Classify the current market regime from multi-timeframe indicator snapshots.

    Parameters
    ----------
    snapshots:
        Keyed by timeframe string ("5m", "15m", "1h", "4h").  Only the primary
        timeframe (4h → 1h → 15m → 5m, first available) is used for
        classification; the rest are reserved for future multi-TF confirmation.
    cfg:
        Flat dict of settings (from config/settings.yaml).  Keys consumed:
        adx_trending_threshold, adx_ranging_threshold,
        atr_chaotic_multiplier, funding_extreme_threshold.
    funding_rate:
        Latest perpetual funding rate (e.g. 0.0003).  Pass None to skip
        the funding-rate chaotic check.
    atr_history_avg:
        Maps timeframe → 20-period average ATR.  Used for the ATR-spike
        chaotic check.  Absent key → falls back to snap.raw["atr_avg"];
        if that is also absent, ATR spike check is skipped for that TF.

    Returns
    -------
    RegimeState with regime, strength (0–100), since_n_candles=0.
    """
    # Pull tunables from cfg with spec-documented defaults.
    adx_trending = float(cfg.get("adx_trending_threshold", 25))
    adx_ranging = float(cfg.get("adx_ranging_threshold", 20))
    atr_mult = float(cfg.get("atr_chaotic_multiplier", 2.0))
    funding_thresh = float(cfg.get("funding_extreme_threshold", 0.001))

    snap = _pick_primary_snapshot(snapshots)
    if snap is None:
        log.warning("detect_regime: no snapshots provided; defaulting to CHAOTIC")
        return RegimeState(regime=Regime.CHAOTIC, strength=100.0, since_n_candles=0)

    # Determine which timeframe was selected (for ATR-avg lookup).
    primary_tf = next(
        (tf for tf in _DIRECTION_TF_PRIORITY if tf in snapshots), "unknown"
    )

    # ------------------------------------------------------------------
    # 1. CHAOTIC — highest priority; overrides all other classifications.
    # ------------------------------------------------------------------
    chaotic, reason = _is_chaotic(
        snap, primary_tf, funding_rate, atr_history_avg,
        atr_mult, funding_thresh,
    )
    if chaotic:
        log.debug("CHAOTIC (%s): %s", primary_tf, reason)
        return RegimeState(regime=Regime.CHAOTIC, strength=100.0, since_n_candles=0)

    # ------------------------------------------------------------------
    # 2. TRENDING — ADX above threshold + aligned EMA stack + supertrend.
    # ------------------------------------------------------------------
    ema_aligned = snap.ema_stack_bullish or snap.ema_stack_bearish
    supertrend_agrees = (
        (snap.ema_stack_bullish and snap.supertrend_dir == 1)
        or (snap.ema_stack_bearish and snap.supertrend_dir == -1)
    )
    if snap.adx > adx_trending and ema_aligned and supertrend_agrees:
        strength = _trending_strength(snap, adx_trending)
        log.debug(
            "TRENDING (%s): adx=%.1f ema_bullish=%s ema_bearish=%s "
            "st_dir=%d strength=%.1f",
            primary_tf, snap.adx,
            snap.ema_stack_bullish, snap.ema_stack_bearish,
            snap.supertrend_dir, strength,
        )
        return RegimeState(regime=Regime.TRENDING, strength=strength, since_n_candles=0)

    # ------------------------------------------------------------------
    # 3. RANGING — low ADX + tight Bollinger band width.
    # ------------------------------------------------------------------
    if snap.adx < adx_ranging and snap.bb_width < _RANGING_BB_WIDTH_MAX:
        strength = _ranging_strength(snap, adx_ranging)
        log.debug(
            "RANGING (%s): adx=%.1f bb_width=%.4f strength=%.1f",
            primary_tf, snap.adx, snap.bb_width, strength,
        )
        return RegimeState(regime=Regime.RANGING, strength=strength, since_n_candles=0)

    # ------------------------------------------------------------------
    # 4. Default — ambiguous conditions; sit out.
    # ------------------------------------------------------------------
    log.debug(
        "CHAOTIC (default/ambiguous) (%s): adx=%.1f trending_thresh=%.1f "
        "ranging_thresh=%.1f ema_aligned=%s st_agrees=%s bb_width=%.4f",
        primary_tf, snap.adx, adx_trending, adx_ranging,
        ema_aligned, supertrend_agrees, snap.bb_width,
    )
    return RegimeState(regime=Regime.CHAOTIC, strength=100.0, since_n_candles=0)
