"""Tests for src/ml/ic_analysis.py — synthetic data with KNOWN answers.

Every test that touches IC correctness uses synthetic data where the
expected correlation direction and magnitude are known analytically.
This is the make-or-break battery for the go/no-go gate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.ic_analysis import (
    forward_return,
    gate_check,
    ic_by_symbol,
    ic_decay,
    ic_stability,
    pooled_ic,
    spearman_ic,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)


def _utc_index(n: int, freq: str = "4h", start: str = "2023-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq=freq, tz="UTC")


def _const_growth(n: int, pct: float = 0.01, start: float = 100.0) -> pd.Series:
    """Geometric series: price[t] = start * (1+pct)^t."""
    prices = start * (1 + pct) ** np.arange(n)
    return pd.Series(prices, index=_utc_index(n))


def _make_predictive_feature(close: pd.Series, horizon: int, noise: float = 0.05) -> pd.Series:
    """Feature = actual forward return + small Gaussian noise (signal is known)."""
    fwd = forward_return(close, horizon)
    noise_vec = RNG.normal(0, noise * fwd.std(), len(fwd))
    feat = fwd + noise_vec
    # No lookahead: feature at t uses only data up to t (the fwd series already
    # has NaN at tail — just use the feature as constructed; spearman_ic drops NaN)
    return feat


# ---------------------------------------------------------------------------
# 1. forward_return — correct shift, no off-by-one
# ---------------------------------------------------------------------------

class TestForwardReturn:
    def test_constant_growth_gives_constant_return(self):
        """Constant-growth series -> forward return is constant (equals pct)."""
        pct = 0.01
        close = _const_growth(50, pct=pct)
        fwd = forward_return(close, horizon_bars=1)
        non_nan = fwd.dropna()
        # All values should equal exactly pct (geometric series property)
        np.testing.assert_allclose(non_nan.values, pct, rtol=1e-10)

    def test_last_rows_are_nan(self):
        """Last horizon_bars rows must be NaN (no future close)."""
        close = _const_growth(40)
        for h in [1, 3, 5]:
            fwd = forward_return(close, h)
            assert fwd.iloc[-h:].isna().all(), f"h={h}: tail should be NaN"
            assert fwd.iloc[:-h].notna().all(), f"h={h}: non-tail should not be NaN"

    def test_specific_values(self):
        """Explicit arithmetic check: close=[100,110,121] h=1 -> [0.1, 0.1, NaN]."""
        idx = _utc_index(3)
        close = pd.Series([100.0, 110.0, 121.0], index=idx)
        fwd = forward_return(close, 1)
        np.testing.assert_allclose(fwd.iloc[0], 0.1, rtol=1e-10)
        np.testing.assert_allclose(fwd.iloc[1], 0.1, rtol=1e-10)
        assert np.isnan(fwd.iloc[2])

    def test_horizon_two_shift(self):
        """h=2: close=[100,110,121,133.1] -> fwd[0]=0.21, fwd[1]=0.21, NaN,NaN."""
        idx = _utc_index(4)
        close = pd.Series([100.0, 110.0, 121.0, 133.1], index=idx)
        fwd = forward_return(close, 2)
        # fwd[0] = 121/100 - 1 = 0.21
        np.testing.assert_allclose(fwd.iloc[0], 0.21, rtol=1e-9)
        assert fwd.iloc[-2:].isna().all()

    def test_invalid_horizon_raises(self):
        close = _const_growth(20)
        with pytest.raises(ValueError):
            forward_return(close, 0)


# ---------------------------------------------------------------------------
# 2. spearman_ic — known-signal recovery (make-or-break)
# ---------------------------------------------------------------------------

class TestSpearmanIC:
    """IC recovery on synthetic data with KNOWN correlation direction/magnitude."""

    def test_high_positive_ic_when_feature_is_noisy_future_return(self):
        """feature = future_return + tiny noise -> IC must be strongly positive (>0.5).

        This is the central correctness test: if we feed near-perfect information
        about the future, the IC must approach 1.  If this fails, the math is wrong.
        """
        close = _const_growth(300, pct=0.002)
        fwd = forward_return(close, 1)
        # Feature: actual future return + 5 % noise (nearly perfect predictor)
        noise = RNG.normal(0, 0.05 * fwd.dropna().std(), len(close))
        feature = fwd + noise  # contains NaN at last bar (same as fwd)
        ic = spearman_ic(feature, fwd)
        assert ic > 0.5, f"Expected IC > 0.5 for near-perfect predictor, got {ic:.4f}"

    def test_negative_ic_when_feature_is_negated_future_return(self):
        """feature = -(future_return) + small noise -> IC must be strongly negative (<-0.5)."""
        close = _const_growth(300, pct=0.002)
        fwd = forward_return(close, 1)
        noise = RNG.normal(0, 0.05 * fwd.dropna().std(), len(close))
        feature = -fwd + noise
        ic = spearman_ic(feature, fwd)
        assert ic < -0.5, f"Expected IC < -0.5 for negated predictor, got {ic:.4f}"

    def test_random_feature_has_near_zero_ic(self):
        """Pure random noise feature -> |IC| should be statistically small (<0.1)."""
        close = _const_growth(500, pct=0.001)
        fwd = forward_return(close, 1)
        feature = pd.Series(RNG.standard_normal(len(close)), index=close.index)
        ic = spearman_ic(feature, fwd)
        assert abs(ic) < 0.1, f"Random feature IC should be near zero, got {ic:.4f}"

    def test_returns_nan_for_insufficient_pairs(self):
        """Fewer than 30 aligned pairs -> np.nan."""
        idx = _utc_index(20)
        feat = pd.Series(RNG.standard_normal(20), index=idx)
        fwd = pd.Series(RNG.standard_normal(20), index=idx)
        assert np.isnan(spearman_ic(feat, fwd))

    def test_nan_propagation_does_not_crash(self):
        """Half NaN feature -> IC computed on non-NaN subset only."""
        close = _const_growth(200)
        fwd = forward_return(close, 1)
        feature = _make_predictive_feature(close, 1, noise=0.02)
        feature.iloc[:50] = np.nan  # remove first 50 values
        ic = spearman_ic(feature, fwd)
        assert not np.isnan(ic), "Should still compute IC on valid subset"


# ---------------------------------------------------------------------------
# 3. pooled_ic vs ic_by_symbol consistency
# ---------------------------------------------------------------------------

class TestPooledVsSymbol:
    def test_pooled_and_per_symbol_agree_on_direction(self):
        """Both symbols have the same strong positive relationship.

        pooled IC should be positive, consistent with per-symbol ICs.
        """
        symbols = ["BTCUSDT", "ETHUSDT"]
        feature_by_sym: dict[str, pd.Series] = {}
        close_by_sym: dict[str, pd.Series] = {}
        for sym in symbols:
            close = _const_growth(200, pct=0.002)
            feature_by_sym[sym] = _make_predictive_feature(close, 1, noise=0.03)
            close_by_sym[sym] = close

        by_sym = ic_by_symbol(feature_by_sym, close_by_sym, 1)
        pool = pooled_ic(feature_by_sym, close_by_sym, 1)

        for sym, ic in by_sym.items():
            assert ic > 0.3, f"{sym} per-symbol IC={ic:.3f} too low"
        assert pool > 0.3, f"pooled IC={pool:.3f} too low"
        # All three should agree in direction
        assert np.sign(pool) == np.sign(by_sym["BTCUSDT"]) == np.sign(by_sym["ETHUSDT"])

    def test_missing_symbol_in_close_returns_nan(self):
        """ic_by_symbol returns nan (not crash) for a symbol absent from close_by_sym."""
        close = _const_growth(100)
        feat = _make_predictive_feature(close, 1)
        result = ic_by_symbol({"X": feat}, {}, 1)  # no close provided
        assert np.isnan(result["X"])


# ---------------------------------------------------------------------------
# 4. ic_decay — signal decays at longer horizons
# ---------------------------------------------------------------------------

class TestICDecay:
    def test_ic_decays_with_horizon(self):
        """Feature perfectly predicts h=1 but NOT h=6 (different future bar).

        We use the actual h=1 forward return as the feature (with small noise).
        At h=1 the IC should be high; at h=6 the IC should be low because the
        feature is informative about 1-bar-ahead, not 6-bars-ahead.
        """
        close = _const_growth(500, pct=0.003)
        # Feature constructed from h=1 returns only
        feature = _make_predictive_feature(close, 1, noise=0.05)
        feature_by_sym = {"A": feature}
        close_by_sym = {"A": close}

        decay = ic_decay(feature_by_sym, close_by_sym, horizons=[1, 6])
        ic_h1 = decay[1]
        ic_h6 = decay[6]

        assert ic_h1 > 0.4, f"IC at h=1 should be high, got {ic_h1:.4f}"
        assert abs(ic_h6) < abs(ic_h1), (
            f"IC should decay: |ic_h6|={abs(ic_h6):.4f} should be < |ic_h1|={abs(ic_h1):.4f}"
        )

    def test_ic_decay_returns_dict_keyed_by_horizon(self):
        close = _const_growth(100)
        f = pd.Series(RNG.standard_normal(100), index=close.index)
        result = ic_decay({"A": f}, {"A": close}, [1, 2, 3])
        assert set(result.keys()) == {1, 2, 3}


# ---------------------------------------------------------------------------
# 5. ic_stability — per-fold IC is meaningful
# ---------------------------------------------------------------------------

class TestICStability:
    def _make_folds(self, start: str, n_folds: int, months: int = 3) -> list[tuple]:
        folds = []
        base = pd.Timestamp(start, tz="UTC")
        for i in range(n_folds):
            s = base + pd.DateOffset(months=i * months)
            e = s + pd.DateOffset(months=months)
            folds.append((s, e))
        return folds

    def test_returns_one_ic_per_fold(self):
        close = _const_growth(400, pct=0.001)
        feat = _make_predictive_feature(close, 1)
        folds = self._make_folds("2023-01-01", n_folds=3)
        result = ic_stability({"A": feat}, {"A": close}, 1, folds)
        assert len(result) == 3

    def test_predictive_fold_shows_high_ic(self):
        """A feature predictive in only one fold shows high |IC| in that fold."""
        # 400-bar series split into two halves
        n = 400
        close = _const_growth(n, pct=0.002)
        fwd = forward_return(close, 1)

        # Feature: predictive in first half, random in second half
        feature_vals = np.empty(n)
        feature_vals[:200] = fwd.values[:200] + RNG.normal(0, 0.01 * fwd.dropna().std(), 200)
        feature_vals[200:] = RNG.standard_normal(200)
        feat = pd.Series(feature_vals, index=close.index)

        mid = close.index[200]
        end = close.index[-1] + pd.Timedelta(hours=4)
        folds = [(close.index[0], mid), (mid, end)]

        result = ic_stability({"A": feat}, {"A": close}, 1, folds)
        ic_fold1, ic_fold2 = result[0], result[1]

        assert ic_fold1 > 0.4, f"Fold 1 (predictive) IC={ic_fold1:.4f} should be > 0.4"
        assert abs(ic_fold2) < abs(ic_fold1), (
            f"Fold 2 (random) |IC|={abs(ic_fold2):.4f} should be < fold 1 |IC|={abs(ic_fold1):.4f}"
        )


# ---------------------------------------------------------------------------
# 6. gate_check — go/no-go logic
# ---------------------------------------------------------------------------

class TestGateCheck:
    def test_strong_stable_feature_passes(self):
        """High pooled IC + consistent fold ICs -> PASS."""
        per_fold = [0.12, 0.10, 0.09, 0.11]
        result = gate_check(per_fold, pooled=0.11)
        assert result["passes"] is True
        assert "PASS" in result["reason"]

    def test_sign_flipper_fails_despite_high_pooled(self):
        """|pooled| > 0.03 but fold ICs flip sign -> FAIL (sign_consistency < 0.60)."""
        # 4 folds: 1 agrees with pooled sign (+), 3 disagree -> consistency = 0.25
        per_fold = [0.10, -0.08, -0.07, -0.09]
        result = gate_check(per_fold, pooled=0.10)
        assert result["passes"] is False
        assert result["sign_consistency"] < 0.60
        assert "sign_consistency" in result["reason"]

    def test_weak_feature_fails(self):
        """|pooled| below threshold -> FAIL."""
        per_fold = [0.02, 0.015, 0.018, 0.02]
        result = gate_check(per_fold, pooled=0.02)
        assert result["passes"] is False
        assert "|pooled|" in result["reason"]

    def test_nan_pooled_fails_gracefully(self):
        result = gate_check([0.1, 0.1], pooled=np.nan)
        assert result["passes"] is False
        assert np.isnan(result["pooled_ic"])

    def test_all_nan_folds_fails_gracefully(self):
        result = gate_check([np.nan, np.nan], pooled=0.10)
        assert result["passes"] is False

    def test_sign_consistency_exact_60pct_passes(self):
        """Exactly 60 % same-sign folds satisfies the >= 0.60 condition."""
        # 5 folds: 3 positive, 2 negative with pooled positive
        per_fold = [0.05, 0.06, 0.07, -0.04, -0.05]
        result = gate_check(per_fold, pooled=0.05)
        # sign_consistency = 3/5 = 0.60 -> should pass if other conditions met
        assert result["sign_consistency"] == pytest.approx(0.60)
        # pooled=0.05>0.03 and median|fold|=0.05>0.03 -> should pass
        assert result["passes"] is True

    def test_result_keys_present(self):
        r = gate_check([0.05], pooled=0.05)
        assert {"passes", "pooled_ic", "median_abs_fold_ic", "sign_consistency", "reason"} == set(r.keys())
