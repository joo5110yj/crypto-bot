"""Entry classifier — XGBoost gate that scores trend-signal entries.

A SECOND gate on the existing pipeline: the 4h trend strategy decides direction
and stop; this model outputs a calibrated P(win) for each candidate entry, and
the bot takes the trade only if P(win) >= threshold. Config-gated, default OFF.

Small-data discipline (spec §3): shallow trees, few estimators, strong
regularisation, scale_pos_weight for imbalance (NOT resampling — that leaks in
time series). Probabilities are calibrated (Platt/sigmoid) so the threshold gate
is meaningful; calibration quality is judged on the PURGED test set (Brier).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from src.utils.logger import get_logger

log = get_logger("ml_classifier")

# Conservative defaults for ~hundreds of samples / 8 features.
DEFAULT_PARAMS = dict(
    max_depth=3,
    n_estimators=150,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    reg_alpha=0.0,
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=2,
)


class EntryClassifier:
    def __init__(self, params: dict | None = None, calibrate: bool = True,
                 random_state: int = 42):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.calibrate = calibrate
        self.random_state = random_state
        self.model = None
        self._importance_model = None
        self._const_proba: float | None = None
        self.feature_names: list[str] = []

    def _make_base(self, scale_pos_weight: float) -> XGBClassifier:
        return XGBClassifier(scale_pos_weight=scale_pos_weight,
                             random_state=self.random_state, **self.params)

    def fit(self, X: pd.DataFrame, y) -> "EntryClassifier":
        y = np.asarray(y).astype(int)
        self.feature_names = list(X.columns)
        pos = int((y == 1).sum())
        neg = int((y == 0).sum())
        spw = (neg / pos) if pos > 0 else 1.0

        # Degenerate fold (single class): XGBoost can't train — predict the constant base rate.
        if pos == 0 or neg == 0:
            log.warning("Single-class train set (pos=%d neg=%d) — constant predictor", pos, neg)
            self._const_proba = float(pos > 0)
            self.model = None
            self._importance_model = None
            return self
        self._const_proba = None

        # Separate uncalibrated model purely for feature importances.
        self._importance_model = self._make_base(spw).fit(X, y)

        min_class = min(pos, neg)
        if self.calibrate and min_class >= 2:
            cv = int(min(3, min_class))
            base = self._make_base(spw)
            self.model = CalibratedClassifierCV(base, method="sigmoid", cv=cv).fit(X, y)
        else:
            if self.calibrate:
                log.warning("Too few samples in a class (min=%d) — skipping calibration", min_class)
            self.model = self._importance_model
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(win) for each row."""
        if getattr(self, "_const_proba", None) is not None:
            return np.full(len(X), self._const_proba, dtype=float)
        proba = self.model.predict_proba(X[self.feature_names])
        # column for class 1
        classes = getattr(self.model, "classes_", np.array([0, 1]))
        idx = int(np.where(classes == 1)[0][0]) if 1 in classes else 1
        return proba[:, idx]

    def feature_importances(self) -> dict[str, float]:
        if self._importance_model is None:
            return {}
        imp = self._importance_model.feature_importances_
        return dict(zip(self.feature_names, [float(v) for v in imp]))
