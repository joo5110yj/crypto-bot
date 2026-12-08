"""Unit tests for the walk-forward validation harness.

Tests cover:
  1. Fold generation: correct number of folds, correct date ranges
  2. No lookahead: train_end == test_start for every fold
  3. Train strictly before test (no overlap)
  4. Trade-attribution filter (only entry_time within test window is kept)
  5. Edge cases: data span too short for a full fold
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.walkforward import (
    FoldWindow,
    filter_trades_in_window,
    generate_folds,
)

# ---------------------------------------------------------------------------
# Helpers / stubs
# ---------------------------------------------------------------------------


def _ts(date_str: str) -> pd.Timestamp:
    return pd.Timestamp(date_str, tz="UTC")


class _FakeTrade:
    """Minimal Trade stub for filter tests — only needs entry_time (ms)."""
    def __init__(self, entry_time_ms: int):
        self.entry_time = entry_time_ms
        self.pnl = 0.0
        self.r_multiple = 0.0
        self.liquidated = False


def _ms(date_str: str) -> int:
    return int(_ts(date_str).value // 1_000_000)


# ---------------------------------------------------------------------------
# Test 1: correct number of folds (standard 6-month span)
# ---------------------------------------------------------------------------

def test_fold_count_standard():
    """6-month span with 3mo train / 1mo test / 1mo step → 3 folds."""
    data_start = _ts("2025-12-06")
    data_end = _ts("2026-06-06")
    folds = generate_folds(data_start, data_end, train_months=3, test_months=1, step_months=1)
    assert len(folds) == 3, f"Expected 3 folds, got {len(folds)}"


# ---------------------------------------------------------------------------
# Test 2: correct train/test date ranges for each fold
# ---------------------------------------------------------------------------

def test_fold_date_ranges():
    """Verify exact train_start, train_end, test_start, test_end for 3 folds."""
    data_start = _ts("2026-01-01")
    data_end = _ts("2026-07-01")
    folds = generate_folds(data_start, data_end, train_months=3, test_months=1, step_months=1)

    assert len(folds) == 3

    # Fold 1
    f1 = folds[0]
    assert f1.train_start == _ts("2026-01-01")
    assert f1.train_end == _ts("2026-04-01")
    assert f1.test_start == _ts("2026-04-01")
    assert f1.test_end == _ts("2026-05-01")

    # Fold 2
    f2 = folds[1]
    assert f2.train_start == _ts("2026-02-01")
    assert f2.train_end == _ts("2026-05-01")
    assert f2.test_start == _ts("2026-05-01")
    assert f2.test_end == _ts("2026-06-01")

    # Fold 3
    f3 = folds[2]
    assert f3.train_start == _ts("2026-03-01")
    assert f3.train_end == _ts("2026-06-01")
    assert f3.test_start == _ts("2026-06-01")
    assert f3.test_end == _ts("2026-07-01")


# ---------------------------------------------------------------------------
# Test 3: NO LOOKAHEAD — train_end == test_start for every fold
# ---------------------------------------------------------------------------

def test_no_lookahead():
    """train_end must exactly equal test_start (train strictly before test)."""
    data_start = _ts("2025-12-06")
    data_end = _ts("2026-06-06")
    folds = generate_folds(data_start, data_end, train_months=3, test_months=1, step_months=1)
    for fw in folds:
        assert fw.train_end == fw.test_start, (
            f"Fold {fw.fold}: train_end={fw.train_end} != test_start={fw.test_start}"
        )
        assert fw.train_end <= fw.test_start, (
            f"Fold {fw.fold}: train overlaps test!"
        )
        assert fw.test_start < fw.test_end, (
            f"Fold {fw.fold}: test window has zero/negative length"
        )


# ---------------------------------------------------------------------------
# Test 4: Trade attribution filter
# ---------------------------------------------------------------------------

def test_filter_trades_in_window_basic():
    """Only trades with entry_time within [test_start, test_end) are kept."""
    test_start = _ts("2026-03-06")
    test_end = _ts("2026-04-06")

    before = _FakeTrade(_ms("2026-03-05"))   # just before window — excluded
    at_start = _FakeTrade(_ms("2026-03-06")) # exactly at start — included
    inside = _FakeTrade(_ms("2026-03-20"))   # well inside — included
    at_end = _FakeTrade(_ms("2026-04-06"))   # exactly at test_end — excluded (exclusive)
    after = _FakeTrade(_ms("2026-04-07"))    # after window — excluded

    all_trades = [before, at_start, inside, at_end, after]
    result = filter_trades_in_window(all_trades, test_start, test_end)  # type: ignore[arg-type]

    assert len(result) == 2, f"Expected 2 trades, got {len(result)}: {[t.entry_time for t in result]}"
    assert at_start in result
    assert inside in result
    assert before not in result
    assert at_end not in result
    assert after not in result


def test_filter_trades_empty_list():
    """Filtering an empty list returns an empty list without error."""
    result = filter_trades_in_window([], _ts("2026-03-01"), _ts("2026-04-01"))  # type: ignore[arg-type]
    assert result == []


# ---------------------------------------------------------------------------
# Test 5: Data span too short for even one fold → empty folds list
# ---------------------------------------------------------------------------

def test_fold_count_too_short():
    """3.5-month span can't fit 3mo train + 1mo test → 0 folds."""
    data_start = _ts("2026-01-01")
    data_end = _ts("2026-04-15")   # only 3.5 months: not enough for fold
    folds = generate_folds(data_start, data_end, train_months=3, test_months=1, step_months=1)
    assert len(folds) == 0, f"Expected 0 folds for short span, got {len(folds)}"


# ---------------------------------------------------------------------------
# Test 6: fold index and sequential stepping
# ---------------------------------------------------------------------------

def test_fold_indices_and_stepping():
    """Each fold's train_start advances by step_months from the previous."""
    data_start = _ts("2026-01-01")
    data_end = _ts("2026-07-01")
    folds = generate_folds(data_start, data_end, train_months=3, test_months=1, step_months=1)
    for i in range(1, len(folds)):
        expected_advance = folds[i].train_start - folds[i - 1].train_start
        # Should be approximately 1 month (DateOffset months)
        assert expected_advance.days in range(28, 32), (
            f"Fold {i+1} train_start offset unexpected: {expected_advance.days} days"
        )
        assert folds[i].fold == i + 1, f"Fold index mismatch: {folds[i].fold}"
