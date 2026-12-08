"""Purged walk-forward cross-validation with embargo for ML classifiers.

Each labeled sample spans a time interval:
  entry_time : feature observation time (epoch ms)
  label_time : when the +1R/-1R barrier resolved (epoch ms)

PURGE  — remove train samples with label_time >= test_start.
         Their outcome was determined by prices in the test period (leakage).
EMBARGO — also remove train samples with entry_time > (test_start - embargo_days).
          Autocorrelated state bleeds across the boundary for a few days.

Reference: Lopez de Prado, "Advances in Financial Machine Learning", Ch. 7.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

_MS_PER_NS: int = 1_000_000  # pd.Timestamp.value is nanoseconds; epoch ms = value // 1_000_000


# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------

@dataclass
class PurgedFold:
    """One purged walk-forward fold.

    Attributes
    ----------
    fold : int
        1-based fold index.
    train_idx : np.ndarray
        Integer positions (iloc) into the events DataFrame for training.
    test_idx : np.ndarray
        Integer positions (iloc) into the events DataFrame for testing.
    train_start : pd.Timestamp
        Inclusive start of the training window (UTC).
    train_end : pd.Timestamp
        Exclusive end of the training window == test_start (UTC).
    test_start : pd.Timestamp
        Inclusive start of the test window (UTC).
    test_end : pd.Timestamp
        Exclusive end of the test window (UTC).
    n_purged : int
        Number of training candidates removed by the purge + embargo steps.
    """
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_purged: int


# ---------------------------------------------------------------------------
# Rolling window generation (mirrors scripts/walkforward.generate_folds exactly)
# ---------------------------------------------------------------------------

def _generate_windows(data_start: pd.Timestamp, data_end: pd.Timestamp,
                      train_months: int, test_months: int,
                      step_months: int) -> list[tuple[pd.Timestamp, pd.Timestamp,
                                                      pd.Timestamp, pd.Timestamp]]:
    """Generate rolling train/test window boundaries.

    Produces the same sequence as scripts/walkforward.generate_folds:
      - train window : [train_start, train_end)
      - test window  : [test_start, test_end)  where test_start == train_end
      - advance by step_months each fold
      - only include folds where test_end <= data_end

    Returns
    -------
    list of (train_start, train_end, test_start, test_end) tuples (all UTC Timestamps)
    """
    windows: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []

    def _ensure_utc(ts: pd.Timestamp) -> pd.Timestamp:
        """Return ts as UTC-aware, regardless of whether it was already tz-aware."""
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")

    cur = data_start
    while True:
        train_start = _ensure_utc(cur)
        train_end = _ensure_utc(cur + pd.DateOffset(months=train_months))
        test_start = train_end          # test_start == train_end (no gap between windows)
        test_end = _ensure_utc(test_start + pd.DateOffset(months=test_months))
        if test_end > data_end:
            break
        windows.append((train_start, train_end, test_start, test_end))
        cur = cur + pd.DateOffset(months=step_months)
    return windows


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def purged_walk_forward(
    events: pd.DataFrame,
    n_folds: int = 8,
    train_months: int = 12,
    test_months: int = 3,
    step_months: int = 3,
    embargo_days: int = 3,
) -> list[PurgedFold]:
    """Build purged walk-forward folds with embargo.

    Parameters
    ----------
    events : pd.DataFrame
        One row per labeled sample.  Required columns:
          - entry_time  : int epoch milliseconds (feature observation time)
          - label_time  : int epoch milliseconds (when the label resolved)
          - label       : int 0 or 1
        Additional columns (symbol, entry_price, stop_price, direction,
        r_distance, tier) are passed through unchanged.
    n_folds : int
        Target number of folds (informational; actual count depends on data span).
    train_months : int
        Length of each training window in calendar months (default 12).
    test_months : int
        Length of each test window in calendar months (default 3).
    step_months : int
        How many months to advance the window each fold (default 3).
    embargo_days : int
        Number of days before test_start within which training samples are
        additionally removed to prevent autocorrelation bleed (default 3).

    Returns
    -------
    list[PurgedFold]
        Valid folds (non-empty train AND test sets).  Folds with an empty train
        or test set are skipped and logged as warnings.

    Notes
    -----
    Purge rule  : remove train candidate if label_time >= test_start
    Embargo rule: remove train candidate if entry_time > (test_start - embargo_days)
    Both are applied; n_purged counts the union of removed samples.
    """
    if events.empty:
        logger.warning("purged_walk_forward: events DataFrame is empty, returning []")
        return []

    required_cols = {"entry_time", "label_time"}
    missing = required_cols - set(events.columns)
    if missing:
        raise ValueError(f"events DataFrame missing required columns: {missing}")

    # --- Raw integer epoch-ms arrays for all comparisons (avoids tz-comparison issues) ---
    entry_ms: np.ndarray = events["entry_time"].to_numpy(dtype=np.int64)
    label_ms: np.ndarray = events["label_time"].to_numpy(dtype=np.int64)

    # --- Derive data span from entry_time as UTC Timestamps (for window generation) ---
    data_start_ts: pd.Timestamp = (
        pd.to_datetime(int(entry_ms.min()), unit="ms", utc=True).normalize()
    )
    data_end_ts: pd.Timestamp = pd.to_datetime(int(entry_ms.max()), unit="ms", utc=True)

    logger.info(
        "purged_walk_forward: %d events  span %s → %s",
        len(events), data_start_ts.date(), data_end_ts.date(),
    )

    windows = _generate_windows(data_start_ts, data_end_ts, train_months, test_months, step_months)
    logger.info("purged_walk_forward: %d candidate windows generated", len(windows))

    folds: list[PurgedFold] = []

    for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(windows, start=1):
        # Convert Timestamp boundaries → integer epoch ms for array comparisons
        train_start_ms = int(train_start.value // _MS_PER_NS)
        train_end_ms   = int(train_end.value   // _MS_PER_NS)
        test_start_ms  = int(test_start.value  // _MS_PER_NS)
        test_end_ms    = int(test_end.value    // _MS_PER_NS)
        embargo_ms     = test_start_ms - embargo_days * 86_400_000  # ms in one day

        # ------------------------------------------------------------------
        # TEST set: entry_time in [test_start, test_end)
        # ------------------------------------------------------------------
        test_mask: np.ndarray = (entry_ms >= test_start_ms) & (entry_ms < test_end_ms)
        test_positions = np.where(test_mask)[0]

        # ------------------------------------------------------------------
        # TRAIN candidates: entry_time in [train_start, test_start)
        # ------------------------------------------------------------------
        train_candidate_mask: np.ndarray = (
            (entry_ms >= train_start_ms) & (entry_ms < test_start_ms)
        )
        n_train_candidates = int(train_candidate_mask.sum())

        # ------------------------------------------------------------------
        # PURGE: remove candidates whose label_time >= test_start
        # Their outcome was resolved using price data from the test period.
        # ------------------------------------------------------------------
        purge_mask: np.ndarray = label_ms >= test_start_ms

        # ------------------------------------------------------------------
        # EMBARGO: remove candidates with entry_time > (test_start - embargo_days)
        # Autocorrelated state persists across the boundary for a few days.
        # ------------------------------------------------------------------
        embargo_mask: np.ndarray = entry_ms > embargo_ms

        # Remove if EITHER purge OR embargo condition fires (and was a train candidate)
        remove_mask: np.ndarray = train_candidate_mask & (purge_mask | embargo_mask)
        n_purged = int(remove_mask.sum())

        # Final train set: candidates minus purged/embargoed
        final_train_mask: np.ndarray = train_candidate_mask & ~remove_mask
        train_positions = np.where(final_train_mask)[0]

        # ------------------------------------------------------------------
        # Validity check: skip folds with empty train or test
        # ------------------------------------------------------------------
        if len(train_positions) == 0:
            logger.warning(
                "Fold %d: EMPTY train set (candidates=%d, purged=%d) — skipping",
                fold_idx, n_train_candidates, n_purged,
            )
            continue
        if len(test_positions) == 0:
            logger.warning(
                "Fold %d: EMPTY test set — skipping",
                fold_idx,
            )
            continue

        folds.append(PurgedFold(
            fold=fold_idx,
            train_idx=train_positions,
            test_idx=test_positions,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            n_purged=n_purged,
        ))
        logger.debug(
            "Fold %d: train=%d  test=%d  purged=%d  "
            "window [%s, %s) / [%s, %s)",
            fold_idx, len(train_positions), len(test_positions), n_purged,
            train_start.date(), train_end.date(),
            test_start.date(), test_end.date(),
        )

    logger.info("purged_walk_forward: %d valid folds produced", len(folds))
    return folds


# ---------------------------------------------------------------------------
# Diagnostics helper
# ---------------------------------------------------------------------------

def fold_summary(folds: list[PurgedFold]) -> str:
    """Return a human-readable per-fold summary: date windows, train/test sizes, n_purged."""
    if not folds:
        return "No folds to summarise."

    lines: list[str] = [
        f"Purged Walk-Forward Summary — {len(folds)} fold(s)",
        f"{'Fold':>4}  {'Train window':<30}  {'Test window':<24}  "
        f"{'Train':>6}  {'Test':>6}  {'Purged':>6}",
        f"{'----':>4}  {'-'*30}  {'-'*24}  {'------':>6}  {'------':>6}  {'------':>6}",
    ]
    for f in folds:
        train_w = f"{f.train_start.date()} → {f.train_end.date()}"
        test_w = f"{f.test_start.date()} → {f.test_end.date()}"
        lines.append(
            f"{f.fold:>4}  {train_w:<30}  {test_w:<24}  "
            f"{len(f.train_idx):>6}  {len(f.test_idx):>6}  {f.n_purged:>6}"
        )
    return "\n".join(lines)
