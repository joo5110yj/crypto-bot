"""Tests for src/ml/features.py.

Constructs small synthetic data/events and validates:
  (a) shape and column names
  (b) no NaN/inf in output
  (c) bounded/normalized feature values
  (d) no-lookahead: truncating bars after entry_time gives identical features
  (e) prune_features returns a valid subset of CANDIDATE_FEATURES
"""
from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd
import pytest

from src.ml.features import (
    CANDIDATE_FEATURES,
    build_feature_matrix,
    prune_features,
)

# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

_INTERVAL_MS = {"1h": 3_600_000, "4h": 14_400_000}
_KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]
_NUMERIC = ["open", "high", "low", "close", "volume",
            "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]


def _make_df(
    n: int = 300,
    tf: str = "1h",
    symbol: str = "BTCUSDT",
    trend: float = 0.001,
    vol: float = 0.008,
    seed: int = 42,
    end_ms: int | None = None,
) -> pd.DataFrame:
    """Generate synthetic OHLCV DataFrame with the documented columns."""
    step = _INTERVAL_MS[tf]
    if end_ms is None:
        # Use a fixed reference time so tests are deterministic
        end_ms = 1_700_000_000_000  # ~2023-11-14 UTC
    last_open = (end_ms // step) * step - step

    rng = random.Random(seed)
    base_price = 65000.0 if symbol == "BTCUSDT" else 3200.0

    rows = []
    open_time = last_open - step * (n - 1)
    price = base_price
    for _ in range(n):
        drift = trend * price
        shock = rng.gauss(0, vol) * price
        close = max(price + drift + shock, price * 0.5)
        high = max(price, close) * (1 + abs(rng.gauss(0, vol / 2)))
        low = min(price, close) * (1 - abs(rng.gauss(0, vol / 2)))
        volume = abs(rng.gauss(1000, 300))
        buy_ratio = rng.uniform(0.3, 0.7)
        taker_buy_base = volume * buy_ratio
        close_time = open_time + step - 1
        rows.append([
            open_time, price, high, low, close, volume,
            close_time, volume * close, int(abs(rng.gauss(500, 100))),
            taker_buy_base, taker_buy_base * close, "0",
        ])
        price = close
        open_time += step

    df = pd.DataFrame(rows, columns=_KLINE_COLS)
    for c in _NUMERIC:
        df[c] = pd.to_numeric(df[c])
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    return df


def _make_funding(
    n: int = 200,
    symbol: str = "BTCUSDT",
    seed: int = 7,
    end_ms: int | None = None,
) -> pd.DataFrame:
    """Synthetic funding rate history (every 8h)."""
    if end_ms is None:
        end_ms = 1_700_000_000_000
    rng = random.Random(seed)
    step_8h = 8 * 3_600_000
    rows = []
    t = end_ms - n * step_8h
    for _ in range(n):
        rows.append({"fundingTime": t, "fundingRate": rng.gauss(0.0001, 0.0002)})
        t += step_8h
    return pd.DataFrame(rows)


_END_MS = 1_700_000_000_000  # fixed reference
_DF_1H_BTC = _make_df(300, "1h", "BTCUSDT", end_ms=_END_MS)
_DF_4H_BTC = _make_df(300, "4h", "BTCUSDT", end_ms=_END_MS)
_DF_1H_ETH = _make_df(300, "1h", "ETHUSDT", end_ms=_END_MS)
_DF_4H_ETH = _make_df(300, "4h", "ETHUSDT", end_ms=_END_MS, seed=99)

_DATA = {
    "BTCUSDT": {"1h": _DF_1H_BTC, "4h": _DF_4H_BTC},
    "ETHUSDT": {"1h": _DF_1H_ETH, "4h": _DF_4H_ETH},
}

_FUNDING_BTC = _make_funding(200, "BTCUSDT", end_ms=_END_MS)
_FUNDING_ETH = _make_funding(200, "ETHUSDT", seed=11, end_ms=_END_MS)
_FUNDING = {"BTCUSDT": _FUNDING_BTC, "ETHUSDT": _FUNDING_ETH}


def _entry_time_ms() -> int:
    """Use the close_time of the ~250th bar (well past warmup)."""
    ct = _DF_1H_BTC["close_time"].iloc[249]
    return int(ct.value // 1_000_000)


def _make_events(n: int = 4, symbol: str = "BTCUSDT") -> pd.DataFrame:
    """Build a small events DataFrame using bars from the synthetic 1h data."""
    et = _entry_time_ms()
    step = _INTERVAL_MS["1h"]
    rows = []
    for i in range(n):
        t = et + i * step
        rows.append({
            "symbol": symbol,
            "entry_time": t,
            "entry_price": 65000.0 + i * 10,
            "stop_price": 64800.0,
            "direction": "LONG" if i % 2 == 0 else "SHORT",
            "r_distance": 200.0,
            "label": i % 2,
            "label_time": t + 4 * step,
            "tier": 1,
        })
    return pd.DataFrame(rows)


_EVENTS = _make_events(4, "BTCUSDT")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBuildFeatureMatrixShape:
    """(a) Output shape and column names match contract."""

    def test_row_count_matches_events(self):
        X = build_feature_matrix(_EVENTS, _DATA, _FUNDING, cfg={})
        assert len(X) == len(_EVENTS), f"Expected {len(_EVENTS)} rows, got {len(X)}"

    def test_columns_equal_candidate_features(self):
        X = build_feature_matrix(_EVENTS, _DATA, _FUNDING, cfg={})
        assert list(X.columns) == CANDIDATE_FEATURES, (
            f"Columns mismatch.\nExpected: {CANDIDATE_FEATURES}\nGot: {list(X.columns)}"
        )

    def test_index_matches_events(self):
        events = _EVENTS.reset_index(drop=False)  # keep original index
        X = build_feature_matrix(_EVENTS, _DATA, _FUNDING, cfg={})
        assert list(X.index) == list(_EVENTS.index)


class TestNoNanInf:
    """(b) No NaN or inf in output."""

    def test_no_nan(self):
        X = build_feature_matrix(_EVENTS, _DATA, _FUNDING, cfg={})
        nan_cols = X.columns[X.isna().any()].tolist()
        assert nan_cols == [], f"NaN in columns: {nan_cols}"

    def test_no_inf(self):
        X = build_feature_matrix(_EVENTS, _DATA, _FUNDING, cfg={})
        inf_mask = np.isinf(X.values)
        assert not inf_mask.any(), "Inf values found in feature matrix"

    def test_all_finite(self):
        X = build_feature_matrix(_EVENTS, _DATA, _FUNDING, cfg={})
        assert np.isfinite(X.values).all(), "Non-finite values found"


class TestFeatureBounds:
    """(c) Feature values are in expected normalized ranges."""

    @pytest.fixture(scope="class")
    def X(self):
        return build_feature_matrix(_EVENTS, _DATA, _FUNDING, cfg={})

    def test_body_ratio_bounded_0_1(self, X):
        for col in ["body_ratio_last", "body_ratio_mean3"]:
            vals = X[col]
            assert (vals >= 0.0).all() and (vals <= 1.0).all(), (
                f"{col} out of [0,1]: min={vals.min():.4f} max={vals.max():.4f}"
            )

    def test_adx_scaled_0_1(self, X):
        vals = X["adx_scaled"]
        assert (vals >= 0.0).all() and (vals <= 1.0).all(), (
            f"adx_scaled out of [0,1]: {vals.values}"
        )

    def test_taker_delta_bounded(self, X):
        for col in ["taker_delta_last", "taker_delta_cum5"]:
            vals = X[col]
            assert (vals >= -1.0).all() and (vals <= 1.0).all(), (
                f"{col} out of [-1,1]: min={vals.min():.4f} max={vals.max():.4f}"
            )

    def test_btc_ema_stack_dir_values(self, X):
        valid = {-1.0, 0.0, 1.0}
        for v in X["btc_ema_stack_dir"]:
            assert v in valid, f"btc_ema_stack_dir unexpected value: {v}"

    def test_btc_adx_scaled_0_1(self, X):
        vals = X["btc_adx_scaled"]
        assert (vals >= 0.0).all() and (vals <= 1.0).all()

    def test_temporal_sin_cos_bounded(self, X):
        for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
            vals = X[col]
            assert (vals >= -1.0).all() and (vals <= 1.0).all(), (
                f"{col} out of [-1,1]: min={vals.min():.4f} max={vals.max():.4f}"
            )

    def test_funding_rate_bounded(self, X):
        vals = X["funding_rate"]
        assert (vals >= -0.05).all() and (vals <= 0.05).all()


class TestNoLookahead:
    """(d) Features at entry_time are identical when future bars are removed."""

    def test_truncated_data_same_result(self):
        events1 = _make_events(1, "BTCUSDT")
        entry_ms = int(events1.iloc[0]["entry_time"])

        # Full data (includes bars after entry_ms)
        X_full = build_feature_matrix(events1, _DATA, _FUNDING, cfg={})

        # Truncate: keep only bars with close_time <= entry_ms
        def truncate_df(df: pd.DataFrame, t_ms: int) -> pd.DataFrame:
            ct = df["close_time"]
            if pd.api.types.is_datetime64_any_dtype(ct):
                ct_ms = ct.astype("int64") // 1_000_000
            else:
                ct_ms = ct.astype("int64")
            return df.loc[ct_ms <= t_ms].reset_index(drop=True)

        data_trunc = {
            sym: {
                tf: truncate_df(df, entry_ms)
                for tf, df in tfs.items()
            }
            for sym, tfs in _DATA.items()
        }
        X_trunc = build_feature_matrix(events1, data_trunc, _FUNDING, cfg={})

        pd.testing.assert_frame_equal(
            X_full.reset_index(drop=True),
            X_trunc.reset_index(drop=True),
            check_exact=False,
            rtol=1e-6,
        )

    def test_extra_future_bars_dont_change_features(self):
        """Add 20 extra bars AFTER entry_time and verify features unchanged."""
        events1 = _make_events(1, "BTCUSDT")
        entry_ms = int(events1.iloc[0]["entry_time"])
        X_orig = build_feature_matrix(events1, _DATA, _FUNDING, cfg={})

        # Create augmented data with extra rows well after entry_ms
        extra = _make_df(
            20, "1h", "BTCUSDT",
            end_ms=entry_ms + 25 * _INTERVAL_MS["1h"],
            seed=999,
        )
        df_1h_aug = pd.concat([_DF_1H_BTC, extra], ignore_index=True)
        data_aug = {
            "BTCUSDT": {"1h": df_1h_aug, "4h": _DF_4H_BTC},
            "ETHUSDT": {"1h": _DF_1H_ETH, "4h": _DF_4H_ETH},
        }
        X_aug = build_feature_matrix(events1, data_aug, _FUNDING, cfg={})

        pd.testing.assert_frame_equal(
            X_orig.reset_index(drop=True),
            X_aug.reset_index(drop=True),
            check_exact=False,
            rtol=1e-6,
        )


class TestPruneFeatures:
    """(e) prune_features returns top_k subset of CANDIDATE_FEATURES."""

    @pytest.fixture(scope="class")
    def train_data(self):
        events = _make_events(20, "BTCUSDT")
        # Extend events across more bars
        extra_events = _make_events(20, "ETHUSDT")
        all_events = pd.concat([events, extra_events], ignore_index=True)
        X = build_feature_matrix(all_events, _DATA, _FUNDING, cfg={})
        y = all_events["label"].values
        return X, y

    def test_returns_top_k_names(self, train_data):
        X, y = train_data
        top = prune_features(X, y, top_k=8)
        assert len(top) == 8, f"Expected 8 features, got {len(top)}"

    def test_result_is_subset_of_candidate_features(self, train_data):
        X, y = train_data
        top = prune_features(X, y, top_k=5)
        assert set(top).issubset(set(CANDIDATE_FEATURES)), (
            f"Returned names not in CANDIDATE_FEATURES: {set(top) - set(CANDIDATE_FEATURES)}"
        )

    def test_top_k_1_returns_single_feature(self, train_data):
        X, y = train_data
        top = prune_features(X, y, top_k=1)
        assert len(top) == 1
        assert top[0] in CANDIDATE_FEATURES

    def test_no_duplicates(self, train_data):
        X, y = train_data
        top = prune_features(X, y, top_k=8)
        assert len(top) == len(set(top)), "Duplicate feature names returned"

    def test_top_k_larger_than_features_capped(self, train_data):
        X, y = train_data
        top = prune_features(X, y, top_k=999)
        assert len(top) == len(CANDIDATE_FEATURES)


class TestEdgeCases:
    """Edge case: missing/sparse data fills with 0 and stays finite."""

    def test_missing_symbol_data_returns_zeros(self):
        events = pd.DataFrame([{
            "symbol": "UNKNOWNUSDT",
            "entry_time": _entry_time_ms(),
            "entry_price": 1.0,
            "stop_price": 0.9,
            "direction": "LONG",
            "r_distance": 0.1,
            "label": 0,
            "label_time": _entry_time_ms() + 1000,
            "tier": 1,
        }])
        X = build_feature_matrix(events, _DATA, _FUNDING, cfg={})
        assert np.isfinite(X.values).all()
        assert not X.isna().any().any()

    def test_multi_symbol_events(self):
        btc_events = _make_events(2, "BTCUSDT")
        eth_events = _make_events(2, "ETHUSDT")
        events = pd.concat([btc_events, eth_events], ignore_index=True)
        X = build_feature_matrix(events, _DATA, _FUNDING, cfg={})
        assert len(X) == 4
        assert np.isfinite(X.values).all()
