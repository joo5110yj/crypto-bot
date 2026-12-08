"""Information Coefficient (IC) analysis for quant signal probes.

IC = Spearman rank correlation between a predictor at time t (data ≤ t only)
and the forward return from t to t+h.  |IC| > 0.03, stable across folds,
is the threshold for a tradeable signal.

NO LOOKAHEAD: features must be constructed from data ≤ t; forward_return
legitimately uses future close prices only as the regression *target*.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

_MIN_PAIRS: int = 30  # minimum aligned pairs to return a valid IC


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------

def forward_return(close: pd.Series, horizon_bars: int) -> pd.Series:
    """Return series: fwd_ret[t] = close[t+h] / close[t] - 1.

    Last ``horizon_bars`` rows are NaN (no future data available).
    """
    if horizon_bars < 1:
        raise ValueError(f"horizon_bars must be >= 1, got {horizon_bars}")
    return close.shift(-horizon_bars) / close - 1


def spearman_ic(feature: pd.Series, fwd_ret: pd.Series) -> float:
    """Spearman rank IC between *feature* and *fwd_ret*, aligned by index.

    Drops NaN rows after alignment. Returns ``np.nan`` when fewer than
    ``_MIN_PAIRS`` (30) valid pairs remain.
    """
    aligned = pd.concat([feature.rename("f"), fwd_ret.rename("r")], axis=1).dropna()
    n = len(aligned)
    if n < _MIN_PAIRS:
        logger.debug("spearman_ic: %d pairs < %d minimum — returning nan", n, _MIN_PAIRS)
        return np.nan
    corr, _ = spearmanr(aligned["f"].values, aligned["r"].values)
    return float(corr)


# ---------------------------------------------------------------------------
# Symbol-level and pooled IC
# ---------------------------------------------------------------------------

def ic_by_symbol(
    feature_by_sym: dict[str, pd.Series],
    close_by_sym: dict[str, pd.Series],
    horizon_bars: int,
) -> dict[str, float]:
    """Per-symbol Spearman IC (feature vs forward_return at horizon_bars)."""
    result: dict[str, float] = {}
    for sym in feature_by_sym:
        if sym not in close_by_sym:
            logger.warning("ic_by_symbol: %s missing from close_by_sym — skipping", sym)
            result[sym] = np.nan
            continue
        fwd = forward_return(close_by_sym[sym], horizon_bars)
        result[sym] = spearman_ic(feature_by_sym[sym], fwd)
    return result


def pooled_ic(
    feature_by_sym: dict[str, pd.Series],
    close_by_sym: dict[str, pd.Series],
    horizon_bars: int,
) -> float:
    """Single Spearman IC over all symbols' (feature, fwd_ret) pairs concatenated.

    Cross-sectional pooling reduces noise vs. averaging per-symbol ICs.
    """
    f_parts: list[pd.Series] = []
    r_parts: list[pd.Series] = []
    for sym in feature_by_sym:
        if sym not in close_by_sym:
            continue
        fwd = forward_return(close_by_sym[sym], horizon_bars)
        f_parts.append(feature_by_sym[sym])
        r_parts.append(fwd)
    if not f_parts:
        return np.nan
    return spearman_ic(pd.concat(f_parts), pd.concat(r_parts))


# ---------------------------------------------------------------------------
# Decay and stability diagnostics
# ---------------------------------------------------------------------------

def ic_decay(
    feature_by_sym: dict[str, pd.Series],
    close_by_sym: dict[str, pd.Series],
    horizons: list[int],
) -> dict[int, float]:
    """Pooled IC at each horizon to measure how quickly the signal decays.

    Example on 4-h bars: horizons=[1, 2, 6] -> IC at 4 h, 8 h, 24 h.
    """
    return {h: pooled_ic(feature_by_sym, close_by_sym, h) for h in horizons}


def ic_stability(
    feature_by_sym: dict[str, pd.Series],
    close_by_sym: dict[str, pd.Series],
    horizon_bars: int,
    fold_boundaries: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> list[float]:
    """Pooled IC within each (start, end) fold window [start, end).

    Each symbol's series is sliced to the window via its DatetimeIndex.
    Returns one IC per fold (``np.nan`` for windows with < 30 pairs).
    """
    per_fold: list[float] = []
    for start, end in fold_boundaries:
        w_feat: dict[str, pd.Series] = {}
        w_close: dict[str, pd.Series] = {}
        for sym in feature_by_sym:
            if sym not in close_by_sym:
                continue
            idx_f = feature_by_sym[sym].index
            idx_c = close_by_sym[sym].index
            f_win = feature_by_sym[sym].loc[(idx_f >= start) & (idx_f < end)]
            c_win = close_by_sym[sym].loc[(idx_c >= start) & (idx_c < end)]
            if len(f_win) > 0 and len(c_win) > 0:
                w_feat[sym] = f_win
                w_close[sym] = c_win
        ic = pooled_ic(w_feat, w_close, horizon_bars) if w_feat else np.nan
        per_fold.append(ic)
    return per_fold


# ---------------------------------------------------------------------------
# Gate check — go / no-go decision
# ---------------------------------------------------------------------------

def gate_check(
    per_fold_ic: list[float],
    pooled: float,
    threshold: float = 0.03,
) -> dict[str, Union[bool, float, str]]:
    """Hard gate: feature passes iff all three conditions hold.

    Conditions (all required)
    -------------------------
    1. ``|pooled| > threshold``
    2. ``median(|per_fold_ic|) > threshold``  (NaNs excluded)
    3. ``sign_consistency >= 0.60`` — fraction of non-NaN folds whose sign
       matches the sign of *pooled* (guards against sign-flip across regimes).

    Returns
    -------
    dict: passes, pooled_ic, median_abs_fold_ic, sign_consistency, reason.
    """
    valid = [ic for ic in per_fold_ic if not np.isnan(ic)]

    if np.isnan(pooled) or not valid:
        return {
            "passes": False,
            "pooled_ic": pooled,
            "median_abs_fold_ic": np.nan,
            "sign_consistency": np.nan,
            "reason": "Insufficient data: pooled IC or all fold ICs are NaN.",
        }

    median_abs = float(np.median([abs(ic) for ic in valid]))
    psign = np.sign(pooled)
    sign_consistency = sum(1 for ic in valid if np.sign(ic) == psign) / len(valid)

    cond_pooled = abs(pooled) > threshold
    cond_median = median_abs > threshold
    cond_sign   = sign_consistency >= 0.60
    passes      = cond_pooled and cond_median and cond_sign

    if passes:
        reason = (
            f"PASS: |pooled|={abs(pooled):.4f}>{threshold}, "
            f"median|fold|={median_abs:.4f}>{threshold}, "
            f"sign_consistency={sign_consistency:.2f}>=0.60."
        )
    else:
        bad = []
        if not cond_pooled:
            bad.append(f"|pooled|={abs(pooled):.4f}<={threshold}")
        if not cond_median:
            bad.append(f"median|fold|={median_abs:.4f}<={threshold}")
        if not cond_sign:
            bad.append(f"sign_consistency={sign_consistency:.2f}<0.60")
        reason = "FAIL: " + "; ".join(bad) + "."

    logger.info("gate_check: %s", reason)
    return {
        "passes": passes,
        "pooled_ic": pooled,
        "median_abs_fold_ic": median_abs,
        "sign_consistency": sign_consistency,
        "reason": reason,
    }
