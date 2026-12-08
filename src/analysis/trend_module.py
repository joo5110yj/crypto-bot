"""Trend-following signal generator for TRENDING regime.

Caller guarantees the regime is TRENDING. This module:
  1. Uses 4h + 1h snapshots to establish directional bias via EMA-stack
     and supertrend agreement.
  2. Uses the 15m (entry_timeframe) snapshot to detect an entry trigger:
     pullback-then-resume OR a supertrend flip in the trend direction.
  3. Confirms with RSI (not exhausted) and vol_ratio > 1 (rising volume).
  4. Returns a TradeSignal with trailing_flag=True and tp=None (let winners run).

Returns None when:
  - Required timeframes are missing from `snapshots`.
  - Higher-TF direction is ambiguous or conflicting.
  - Entry trigger is absent on the 15m.
  - Confirmation filters fail (RSI exhausted, low volume).
"""
from __future__ import annotations

from typing import Optional

from src.analysis.contracts import IndicatorSnapshot
from src.models import Direction, Regime, TradeSignal
from src.utils.logger import get_logger

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
#  Constants / defaults
# --------------------------------------------------------------------------- #
_DIRECTION_TFS = ("4h", "1h")
_ENTRY_TF = "15m"
_RSI_OVERBOUGHT = 70.0
_RSI_OVERSOLD = 30.0
_VOL_RATIO_MIN = 1.0
_BASE_CONFIDENCE = 50.0
_ADX_STRONG = 25.0


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #

def _ema_direction(snap: IndicatorSnapshot) -> Optional[Direction]:
    """Return LONG if ema_stack_bullish, SHORT if bearish, else None."""
    if snap.ema_stack_bullish:
        return Direction.LONG
    if snap.ema_stack_bearish:
        return Direction.SHORT
    return None


def _supertrend_direction(snap: IndicatorSnapshot) -> Optional[Direction]:
    """Supertrend: +1 → LONG, -1 → SHORT."""
    if snap.supertrend_dir == 1:
        return Direction.LONG
    if snap.supertrend_dir == -1:
        return Direction.SHORT
    return None


def _tf_direction(snap: IndicatorSnapshot) -> Optional[Direction]:
    """Agree on direction only when EMA stack AND supertrend agree."""
    ema_dir = _ema_direction(snap)
    st_dir = _supertrend_direction(snap)
    if ema_dir is not None and ema_dir == st_dir:
        return ema_dir
    return None


def _higher_tf_direction(
    snapshots: dict[str, IndicatorSnapshot],
) -> Optional[Direction]:
    """Both 4h and 1h must agree; any conflict → None."""
    directions = []
    for tf in _DIRECTION_TFS:
        snap = snapshots.get(tf)
        if snap is None:
            log.debug("trend_module: missing higher-TF snapshot '%s'", tf)
            return None
        d = _tf_direction(snap)
        if d is None:
            log.debug(
                "trend_module: %s has no clear direction (ema_bullish=%s ema_bearish=%s st_dir=%d)",
                tf,
                snap.ema_stack_bullish,
                snap.ema_stack_bearish,
                snap.supertrend_dir,
            )
            return None
        directions.append(d)

    if len(set(directions)) != 1:
        log.debug("trend_module: 4h/1h direction conflict: %s", directions)
        return None
    return directions[0]


def _entry_trigger(
    snap15m: IndicatorSnapshot,
    direction: Direction,
) -> bool:
    """
    Entry trigger on 15m:
      LONG  → price >= supertrend (st_dir==+1 means bullish, i.e. price above supertrend line)
              OR supertrend just flipped to +1.
      SHORT → price <= supertrend (st_dir==-1) OR supertrend just flipped to -1.

    Practical check: supertrend_dir agrees with the higher-TF direction AND
    price is within the band (close vs. supertrend level).
    Pullback-resume: price pulled back but is now above the 15m EMA-9 for longs.
    """
    if direction is Direction.LONG:
        # Supertrend is bullish on 15m
        st_bullish = snap15m.supertrend_dir == 1
        # Price resumed above ema_9 (pullback-resume signal)
        pullback_resume = snap15m.close > snap15m.ema_9
        return st_bullish and pullback_resume
    else:
        # SHORT
        st_bearish = snap15m.supertrend_dir == -1
        pullback_resume = snap15m.close < snap15m.ema_9
        return st_bearish and pullback_resume


def _compute_confidence(
    snapshots: dict[str, IndicatorSnapshot],
    direction: Direction,
    snap15m: IndicatorSnapshot,
) -> float:
    """
    Start from base confidence and add bonuses:
      +10  strong ADX on 1h
      +10  MACD histogram agrees with direction on 1h
      +10  volume rising on 15m (vol_ratio > 1.2)
      +10  RSI in healthy range (40-65 for longs, 35-60 for shorts)
      +5   supertrend agrees on 4h
    Cap at 100.
    """
    confidence = _BASE_CONFIDENCE

    snap1h = snapshots.get("1h")
    snap4h = snapshots.get("4h")

    # ADX strength bonus
    if snap1h is not None and snap1h.adx >= _ADX_STRONG:
        confidence += 10.0

    # MACD histogram agreement
    if snap1h is not None:
        if direction is Direction.LONG and snap1h.macd_hist > 0:
            confidence += 10.0
        elif direction is Direction.SHORT and snap1h.macd_hist < 0:
            confidence += 10.0

    # Volume bonus on entry TF
    if snap15m.vol_ratio > 1.2:
        confidence += 10.0
    elif snap15m.vol_ratio >= _VOL_RATIO_MIN:
        confidence += 5.0

    # RSI healthy range
    if direction is Direction.LONG and 40.0 <= snap15m.rsi <= 65.0:
        confidence += 10.0
    elif direction is Direction.SHORT and 35.0 <= snap15m.rsi <= 60.0:
        confidence += 10.0

    # 4h supertrend bonus
    if snap4h is not None:
        st_4h = _supertrend_direction(snap4h)
        if st_4h == direction:
            confidence += 5.0

    return min(confidence, 100.0)


# --------------------------------------------------------------------------- #
#  Public API
# --------------------------------------------------------------------------- #

def generate(
    symbol: str,
    snapshots: dict[str, IndicatorSnapshot],
    cfg: dict,
    tier: int = 1,
) -> Optional[TradeSignal]:
    """Generate a trend-following TradeSignal or return None.

    Parameters
    ----------
    symbol:
        Trading pair, e.g. "BTCUSDT".
    snapshots:
        Keyed by timeframe string ("5m", "15m", "1h", "4h"). At minimum
        "4h", "1h", and "15m" must be present.
    cfg:
        Parsed settings dict. Expected keys:
          - atr_stop_multiplier (default 1.5)
          - min_confidence      (default 60)
    tier:
        Liquidity tier (1 = majors, 2 = alts).

    Returns
    -------
    TradeSignal | None
        None when no valid setup exists.
    """
    # ── 1. Validate required timeframes ─────────────────────────────────────
    entry_tf = cfg.get("entry_timeframe", _ENTRY_TF)   # configurable (15m or 1h)
    missing = [tf for tf in (*_DIRECTION_TFS, entry_tf) if tf not in snapshots]
    if missing:
        log.debug("trend_module [%s]: missing snapshots for %s", symbol, missing)
        return None

    snap15m = snapshots[entry_tf]   # entry-trigger snapshot (name kept for brevity)

    # ── 2. Establish higher-TF direction ────────────────────────────────────
    direction = _higher_tf_direction(snapshots)
    if direction is None:
        log.debug("trend_module [%s]: no clear higher-TF direction", symbol)
        return None

    # ── 2b. Macro-trend filter (config-gated): only trade WITH the 4h EMA-200.
    # Skips counter-trend entries that whipsaw in choppy markets.
    if cfg.get("require_macro_alignment", False):
        snap4h = snapshots.get("4h")
        if snap4h is not None:
            macro_up = snap4h.close > snap4h.ema_200
            if (direction is Direction.LONG and not macro_up) or \
               (direction is Direction.SHORT and macro_up):
                log.debug("trend_module [%s]: blocked by macro filter (4h EMA200)", symbol)
                return None

    # ── 3. Entry trigger on 15m ──────────────────────────────────────────────
    if not _entry_trigger(snap15m, direction):
        log.debug(
            "trend_module [%s]: no 15m entry trigger for %s", symbol, direction
        )
        return None

    # ── 4. RSI exhaustion filter ─────────────────────────────────────────────
    if direction is Direction.LONG and snap15m.rsi > _RSI_OVERBOUGHT:
        log.debug(
            "trend_module [%s]: LONG rejected — RSI exhausted %.1f",
            symbol, snap15m.rsi,
        )
        return None
    if direction is Direction.SHORT and snap15m.rsi < _RSI_OVERSOLD:
        log.debug(
            "trend_module [%s]: SHORT rejected — RSI oversold %.1f",
            symbol, snap15m.rsi,
        )
        return None

    # ── 5. Volume filter ─────────────────────────────────────────────────────
    if snap15m.vol_ratio < _VOL_RATIO_MIN:
        log.debug(
            "trend_module [%s]: volume too low vol_ratio=%.2f",
            symbol, snap15m.vol_ratio,
        )
        return None

    # ── 6. Compute entry / stop ──────────────────────────────────────────────
    atr_mult = float(cfg.get("atr_stop_multiplier", 1.5))
    entry = snap15m.close
    atr = snap15m.atr

    if direction is Direction.LONG:
        stop = entry - atr_mult * atr
    else:
        stop = entry + atr_mult * atr

    # Guard: stop must be positive (ATR can't push it ≤ 0 in practice, but check)
    if stop <= 0:
        log.warning("trend_module [%s]: computed stop <= 0, skipping", symbol)
        return None

    # ── 7. Confidence ────────────────────────────────────────────────────────
    confidence = _compute_confidence(snapshots, direction, snap15m)
    min_conf = float(cfg.get("min_confidence", 60.0))
    if confidence < min_conf:
        log.debug(
            "trend_module [%s]: confidence %.1f below minimum %.1f",
            symbol, confidence, min_conf,
        )
        return None

    # ── 8. Build reasons ─────────────────────────────────────────────────────
    reasons: list[str] = [
        f"MTF direction aligned {direction.value} (4h+1h EMA+supertrend)",
        f"15m entry trigger: supertrend {direction.value} + price > EMA9"
        if direction is Direction.LONG
        else f"15m entry trigger: supertrend {direction.value} + price < EMA9",
        f"RSI={snap15m.rsi:.1f} not exhausted",
        f"vol_ratio={snap15m.vol_ratio:.2f} > {_VOL_RATIO_MIN}",
        f"ATR stop {atr_mult}x ATR={atr:.4f}",
    ]

    snap1h = snapshots.get("1h")
    if snap1h is not None and snap1h.adx >= _ADX_STRONG:
        reasons.append(f"ADX={snap1h.adx:.1f} strong trend on 1h")

    # ── 9. Construct & return ────────────────────────────────────────────────
    signal = TradeSignal(
        symbol=symbol,
        direction=direction,
        entry=entry,
        stop=stop,
        confidence=confidence,
        trailing_flag=True,
        tp=None,
        reasons=reasons,
        regime=Regime.TRENDING,
        tier=tier,
    )
    log.info(
        "trend_module [%s]: %s signal @ entry=%.4f stop=%.4f conf=%.1f",
        symbol, direction.value, entry, stop, confidence,
    )
    return signal
