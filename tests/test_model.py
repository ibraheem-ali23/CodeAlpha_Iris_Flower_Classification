"""Unit tests for src/model.py"""

from __future__ import annotations

import pytest

from src.feature_engineering import build_features
from src.model import tune_model
from src.preprocessing import load_and_clean


@pytest.fixture(scope="module")
def split():
    df = load_and_clean()
    split, _encoder = build_features(df)
    return split


def test_tune_single_model_returns_fitted_estimator(split) -> None:
    result = tune_model("LogisticRegression", split.X_train, split.y_train)
    assert result.name == "LogisticRegression"
    assert 0.0 <= result.cv_accuracy <= 1.0
    # A fitted estimator should be able to predict without raising.
    preds = result.best_estimator.predict(split.X_test)
    assert len(preds) == len(split.y_test)


def test_tune_decision_tree(split) -> None:
    result = tune_model("DecisionTreeClassifier", split.X_train, split.y_train)
    assert result.cv_accuracy > 0.8  # Iris is an easy dataset; sanity floor.
