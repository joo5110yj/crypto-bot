"""Rigorous tests for purged walk-forward cross-validation with embargo.

Every test works on synthetic data so there are no external dependencies.
The LEAKAGE TEST (test_no_leakage_purge_correctness) is the make-or-break
assertion: it verifies that NO training sample in ANY fold has a label_time
that falls inside or after that fold's test window.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml.purged_cv import PurgedFold, fold_summary, purged_walk_forward

# ---------------------------------------------------------------------------
# Synthetic data factory
# ---------------------------------------------------------------------------

def _make_events(
    start: str = "2021-01-01",
    n_days: int = 365 * 3,          # ~3 years
    events_per_day: int = 2,
    resolution_days_min: int = 1,
    resolution_days_max: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a synthetic events DataFrame.

    entry_time  : evenly spaced over [start, start + n_days) at events_per_day frequency
    label_time  : entry_time + Uniform(resolution_days_min, resolution_days_max) days
    All other required columns are filled with plausible constants/random values.
    """
    rng = np.random.default_rng(seed)
    base = pd.Timestamp(start, tz="UTC")
    # Generate one timestamp per event
    total_events = n_days * events_per_day
    offsets_ms = np.arange(total_events) * int(
        pd.Timedelta(days=n_days).total_seconds() * 1000 / total_events
    )
    entry_time_ms: np.ndarray = (
        int(base.value // 1_000_000) + offsets_ms
    ).astype(np.int64)

    # label_time = entry_time + random 1-10 days (in ms)
    resolution_ms = rng.integers(
        resolution_days_min * 86_400_000,
        resolution_days_max * 86_400_000,
        size=total_events,
    )
    label_time_ms: np.ndarray = (entry_time_ms + resolution_ms).astype(np.int64)

    return pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "entry_time": entry_time_ms,
            "entry_price": rng.uniform(20_000, 70_000, total_events),
            "stop_price": rng.uniform(19_000, 69_000, total_events),
            "direction": rng.choice(["long", "short"], total_events),
            "r_distance": rng.uniform(0.005, 0.02, total_events),
            "label": rng.integers(0, 2, total_events),
            "label_time": label_time_ms,
            "tier": rng.integers(1, 4, total_events),
        }
    )


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def events_3yr() -> pd.DataFrame:
    return _make_events()


@pytest.fixture(scope="module")
def folds_default(events_3yr: pd.DataFrame) -> list[PurgedFold]:
    """Default folds: 12mo train / 3mo test / 3mo step / 3d embargo."""
    return purged_walk_forward(
        events_3yr,
        train_months=12,
        test_months=3,
        step_months=3,
        embargo_days=3,
    )


# ---------------------------------------------------------------------------
# Test 1: correct number of folds
# ---------------------------------------------------------------------------

def test_approx_eight_folds(folds_default: list[PurgedFold]) -> None:
    """Expect ~8 folds on a 3-year span with 12/3/3 configuration."""
    # With 3yr data, 12mo train + 3mo test, stepping 3mo, we get 8 windows
    # before test_end would exceed data_end.
    assert 7 <= len(folds_default) <= 9, (
        f"Expected ~8 folds, got {len(folds_default)}"
    )


# ---------------------------------------------------------------------------
# Test 2: test windows are non-overlapping and advance by step_months
# ---------------------------------------------------------------------------

def test_test_windows_non_overlapping_and_advancing(folds_default: list[PurgedFold]) -> None:
    """Each fold's test_start must equal the previous fold's test_start + 3 months
    (approximately), and test windows must not overlap."""
    for i in range(1, len(folds_default)):
        prev = folds_default[i - 1]
        curr = folds_default[i]

        # Non-overlapping: current test_start >= previous test_end
        assert curr.test_start >= prev.test_end, (
            f"Fold {curr.fold}: test window overlaps with fold {prev.fold}: "
            f"{curr.test_start} < {prev.test_end}"
        )
        # Advancing by approximately 3 months (allow ±2 days for month-length variation)
        delta_days = (curr.test_start - prev.test_start).days
        assert 88 <= delta_days <= 95, (
            f"Folds {prev.fold}→{curr.fold}: test_start delta={delta_days} days, "
            "expected ~91 (3 months)"
        )


# ---------------------------------------------------------------------------
# Test 3: train_end == test_start for every fold
# ---------------------------------------------------------------------------

def test_train_end_equals_test_start(folds_default: list[PurgedFold]) -> None:
    """train_end must equal test_start (no gap, no overlap at the boundary)."""
    for fold in folds_default:
        assert fold.train_end == fold.test_start, (
            f"Fold {fold.fold}: train_end={fold.train_end} != test_start={fold.test_start}"
        )


# ---------------------------------------------------------------------------
# Test 4 (CRITICAL): NO leakage — purge correctness
# ---------------------------------------------------------------------------

def test_no_leakage_purge_correctness(
    events_3yr: pd.DataFrame, folds_default: list[PurgedFold]
) -> None:
    """THE make-or-break assertion.

    For EVERY fold and EVERY training sample in that fold, assert that
    label_time < test_start.  Any violation means the model is trained on
    a label whose resolution window reaches into the test period.
    """
    label_time_ms: np.ndarray = events_3yr["label_time"].to_numpy()

    for fold in folds_default:
        test_start_ms = int(fold.test_start.value // 1_000_000)
        train_label_times = label_time_ms[fold.train_idx]

        leaking = train_label_times[train_label_times >= test_start_ms]
        assert len(leaking) == 0, (
            f"LEAKAGE DETECTED in fold {fold.fold}: "
            f"{len(leaking)} training sample(s) have label_time >= test_start "
            f"({fold.test_start.date()}).  "
            f"Earliest leaking label_time: "
            f"{pd.Timestamp(int(leaking.min()), unit='ms', tz='UTC')}"
        )


# ---------------------------------------------------------------------------
# Test 5: Embargo correctness
# ---------------------------------------------------------------------------

def test_embargo_no_train_within_embargo_window(
    events_3yr: pd.DataFrame, folds_default: list[PurgedFold]
) -> None:
    """No training sample's entry_time should fall within embargo_days before test_start."""
    embargo_days = 3
    entry_time_ms: np.ndarray = events_3yr["entry_time"].to_numpy()

    for fold in folds_default:
        test_start_ms = int(fold.test_start.value // 1_000_000)
        embargo_boundary_ms = test_start_ms - embargo_days * 86_400_000  # days → ms

        train_entry_times = entry_time_ms[fold.train_idx]

        # No train sample should have entry_time > embargo_boundary
        in_embargo = train_entry_times[train_entry_times > embargo_boundary_ms]
        assert len(in_embargo) == 0, (
            f"EMBARGO VIOLATION in fold {fold.fold}: "
            f"{len(in_embargo)} training sample(s) have entry_time within "
            f"{embargo_days} days before test_start ({fold.test_start.date()}). "
            f"Latest violating entry_time: "
            f"{pd.Timestamp(int(in_embargo.max()), unit='ms', tz='UTC')}"
        )


# ---------------------------------------------------------------------------
# Test 6: train_idx and test_idx are disjoint
# ---------------------------------------------------------------------------

def test_train_test_idx_disjoint(folds_default: list[PurgedFold]) -> None:
    """Train and test index sets must not share any position."""
    for fold in folds_default:
        overlap = np.intersect1d(fold.train_idx, fold.test_idx)
        assert len(overlap) == 0, (
            f"Fold {fold.fold}: {len(overlap)} position(s) appear in both "
            "train_idx and test_idx"
        )


# ---------------------------------------------------------------------------
# Test 7: idx validity and test window membership
# ---------------------------------------------------------------------------

def test_idx_validity_and_test_window(
    events_3yr: pd.DataFrame, folds_default: list[PurgedFold]
) -> None:
    """All indices must be valid positions; test entries must be in [test_start, test_end)."""
    n = len(events_3yr)
    entry_time_ms: np.ndarray = events_3yr["entry_time"].to_numpy()

    for fold in folds_default:
        # Valid bounds
        assert fold.train_idx.min() >= 0 and fold.train_idx.max() < n, (
            f"Fold {fold.fold}: train_idx out of bounds [0, {n})"
        )
        assert fold.test_idx.min() >= 0 and fold.test_idx.max() < n, (
            f"Fold {fold.fold}: test_idx out of bounds [0, {n})"
        )

        # Test entries lie within [test_start, test_end)
        test_start_ms = int(fold.test_start.value // 1_000_000)
        test_end_ms = int(fold.test_end.value // 1_000_000)
        test_entry_times = entry_time_ms[fold.test_idx]

        assert (test_entry_times >= test_start_ms).all(), (
            f"Fold {fold.fold}: some test entries have entry_time < test_start"
        )
        assert (test_entry_times < test_end_ms).all(), (
            f"Fold {fold.fold}: some test entries have entry_time >= test_end"
        )


# ---------------------------------------------------------------------------
# Test 8: purge actually fires — construct a straddling case
# ---------------------------------------------------------------------------

def test_purge_actually_removes_straddling_samples() -> None:
    """Build events where some training samples have label_time past test_start,
    and verify those samples are removed (n_purged > 0 and they're absent from train_idx).
    """
    # Simple dataset: 3 years of events, 1 per day
    base_ms = int(pd.Timestamp("2021-01-01", tz="UTC").value // 1_000_000)
    n = 365 * 3
    entry_times = np.array([base_ms + i * 86_400_000 for i in range(n)], dtype=np.int64)

    # Default label_time = entry_time + 2 days (well within train window)
    label_times = entry_times + 2 * 86_400_000

    # Deliberately set the last 5 training-window samples to have very long
    # resolution that straddles the first test boundary.
    # First fold's test_start should be around 2022-01-01 (12mo from data_start).
    # Find indices with entry_time in Dec 2021 (last ~31 days before test_start).
    first_test_start_ms = int(
        pd.Timestamp("2022-01-01", tz="UTC").value // 1_000_000
    )
    straddling_idx = np.where(
        (entry_times >= first_test_start_ms - 10 * 86_400_000)
        & (entry_times < first_test_start_ms)
    )[0]
    # Make their labels resolve 20 days after entry — crossing into the test window
    label_times[straddling_idx] = entry_times[straddling_idx] + 20 * 86_400_000

    df = pd.DataFrame(
        {
            "symbol": "ETHUSDT",
            "entry_time": entry_times,
            "entry_price": 1000.0,
            "stop_price": 950.0,
            "direction": "long",
            "r_distance": 0.01,
            "label": np.random.default_rng(0).integers(0, 2, n),
            "label_time": label_times,
            "tier": 1,
        }
    )

    folds = purged_walk_forward(df, train_months=12, test_months=3,
                                step_months=3, embargo_days=3)
    assert len(folds) >= 1, "Expected at least 1 fold"

    fold1 = folds[0]
    assert fold1.n_purged > 0, (
        f"Expected n_purged > 0 for fold 1 (straddling samples should be purged), "
        f"got {fold1.n_purged}"
    )

    # The straddling indices must NOT appear in train_idx of fold1
    present = np.intersect1d(fold1.train_idx, straddling_idx)
    assert len(present) == 0, (
        f"Straddling indices {present} found in fold 1 train_idx — purge failed!"
    )

    # Double-check leakage: re-run the leakage invariant on this fold
    label_time_arr = df["label_time"].to_numpy()
    test_start_ms = int(fold1.test_start.value // 1_000_000)
    leaking = label_time_arr[fold1.train_idx]
    leaking = leaking[leaking >= test_start_ms]
    assert len(leaking) == 0, (
        f"LEAKAGE in straddling test: {len(leaking)} sample(s) have "
        "label_time >= test_start after purge"
    )


# ---------------------------------------------------------------------------
# Test 9: fold_summary produces a non-empty string
# ---------------------------------------------------------------------------

def test_fold_summary_output(folds_default: list[PurgedFold]) -> None:
    """fold_summary must return a non-empty string with per-fold rows."""
    summary = fold_summary(folds_default)
    assert isinstance(summary, str)
    assert len(summary) > 0
    # One header + divider + one row per fold (at minimum)
    lines = summary.splitlines()
    assert len(lines) >= len(folds_default) + 3  # title + header + divider + rows

    # Each fold row must contain the fold number
    for fold in folds_default:
        fold_present = any(str(fold.fold) in line for line in lines)
        assert fold_present, f"fold {fold.fold} not found in summary output"
