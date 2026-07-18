"""Unit tests for src/feature_engineering.py"""

from __future__ import annotations

import pandas as pd
import pytest

from src.feature_engineering import build_features, encode_target, engineer_features
from src.preprocessing import load_and_clean


@pytest.fixture(scope="module")
def clean_df() -> pd.DataFrame:
    return load_and_clean()


def test_engineer_features_adds_columns(clean_df: pd.DataFrame) -> None:
    engineered = engineer_features(clean_df)
    for col in (
        "sepal_area",
        "petal_area",
        "petal_to_sepal_length_ratio",
        "petal_to_sepal_width_ratio",
    ):
        assert col in engineered.columns


def test_engineer_features_values_are_positive(clean_df: pd.DataFrame) -> None:
    engineered = engineer_features(clean_df)
    assert (engineered["sepal_area"] > 0).all()
    assert (engineered["petal_area"] > 0).all()


def test_encode_target_produces_integers(clean_df: pd.DataFrame) -> None:
    encoded, encoder = encode_target(clean_df)
    assert encoded["species_encoded"].dtype.kind in "iu"
    assert set(encoded["species_encoded"].unique()) == {0, 1, 2}
    assert list(encoder.classes_) == sorted(encoder.classes_)


def test_build_features_split_shapes(clean_df: pd.DataFrame) -> None:
    split, _encoder = build_features(clean_df)
    assert split.X_train.shape[0] == len(split.y_train)
    assert split.X_test.shape[0] == len(split.y_test)
    assert split.X_train.shape[1] == split.X_test.shape[1] == len(split.feature_names)
    # Roughly an 80/20 split.
    total = split.X_train.shape[0] + split.X_test.shape[0]
    assert abs(split.X_test.shape[0] / total - 0.2) < 0.05
