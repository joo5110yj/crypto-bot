"""Smoke tests for the EntryClassifier wrapper."""
import numpy as np
import pandas as pd

from src.ml.classifier import EntryClassifier


def _xy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "c": rng.normal(size=n)})
    # weak signal so both classes are present
    y = ((X["a"] + rng.normal(scale=2, size=n)) > 0).astype(int).to_numpy()
    return X, y


def test_fit_predict_proba_shape_and_range():
    X, y = _xy()
    clf = EntryClassifier().fit(X, y)
    p = clf.predict_proba(X)
    assert p.shape == (len(X),)
    assert ((p >= 0) & (p <= 1)).all()


def test_feature_importances_keys():
    X, y = _xy()
    clf = EntryClassifier().fit(X, y)
    imp = clf.feature_importances()
    assert set(imp) == {"a", "b", "c"}
    assert all(v >= 0 for v in imp.values())


def test_handles_single_class_without_calibration():
    X, _ = _xy()
    y = np.ones(len(X), dtype=int)   # degenerate: one class
    clf = EntryClassifier().fit(X, y)  # must not raise
    p = clf.predict_proba(X)
    assert p.shape == (len(X),)


def test_predicts_with_subset_columns():
    X, y = _xy()
    clf = EntryClassifier().fit(X[["a", "b"]], y)
    p = clf.predict_proba(X)   # extra column 'c' present but model uses a,b
    assert p.shape == (len(X),)
