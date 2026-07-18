"""Unit tests for src/preprocessing.py"""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing import clean_data, detect_outliers_iqr, load_raw_data


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return load_raw_data()


def test_load_raw_data_shape(raw_df: pd.DataFrame) -> None:
    assert not raw_df.empty
    assert {"sepal_length", "sepal_width", "petal_length", "petal_width", "species"}.issubset(
        raw_df.columns
    )


def test_load_raw_data_has_three_species(raw_df: pd.DataFrame) -> None:
    assert set(raw_df["species"].unique()) == {"setosa", "versicolor", "virginica"}


def test_clean_data_removes_duplicates(raw_df: pd.DataFrame) -> None:
    dup_df = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)
    cleaned = clean_data(dup_df)
    assert cleaned.duplicated().sum() == 0


def test_clean_data_no_missing_values(raw_df: pd.DataFrame) -> None:
    cleaned = clean_data(raw_df)
    feature_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    assert cleaned[feature_cols].isna().sum().sum() == 0


def test_detect_outliers_iqr_returns_boolean_frame(raw_df: pd.DataFrame) -> None:
    flags = detect_outliers_iqr(raw_df, ["sepal_length", "sepal_width"])
    assert flags.shape == (len(raw_df), 2)
    assert flags.dtypes.apply(lambda d: d == bool).all()
