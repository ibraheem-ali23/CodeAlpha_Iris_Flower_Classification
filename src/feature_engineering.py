"""
feature_engineering.py
=======================
Feature engineering, label encoding, feature scaling and the train/test
split used before model training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import config
from src.utils import get_logger, save_object

logger = get_logger(__name__)


@dataclass
class SplitData:
    """Container for a train/test split, kept together to avoid mismatched
    arrays being passed around separately."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a small set of derived, biologically meaningful features.

    Ratios between petal/sepal dimensions and total area proxies are known
    to sharpen the separation between Iris species beyond the four raw
    measurements alone.

    Args:
        df: Cleaned DataFrame with the four base measurement columns.

    Returns:
        DataFrame with additional engineered columns appended.
    """
    df = df.copy()
    df["sepal_area"] = df["sepal_length"] * df["sepal_width"]
    df["petal_area"] = df["petal_length"] * df["petal_width"]
    df["petal_to_sepal_length_ratio"] = df["petal_length"] / df["sepal_length"]
    df["petal_to_sepal_width_ratio"] = df["petal_width"] / df["sepal_width"]
    logger.info(
        "Engineered 4 new features: sepal_area, petal_area, "
        "petal_to_sepal_length_ratio, petal_to_sepal_width_ratio."
    )
    return df


def encode_target(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """Label-encode the ``species`` target column.

    Args:
        df: DataFrame containing the ``species`` column.

    Returns:
        Tuple of (DataFrame with an added ``species_encoded`` column,
        the fitted LabelEncoder for later inverse-transformation).
    """
    encoder = LabelEncoder()
    df = df.copy()
    df["species_encoded"] = encoder.fit_transform(df[config.TARGET_COLUMN])
    save_object(encoder, config.LABEL_ENCODER_PATH)
    logger.info(
        "Encoded target classes %s -> %s",
        list(encoder.classes_),
        list(range(len(encoder.classes_))),
    )
    return df, encoder


def split_and_scale(df: pd.DataFrame) -> SplitData:
    """Split into train/test sets and scale numeric features.

    The scaler is fit on the training split only (to avoid data leakage)
    and then applied to both splits, and persisted to disk for reuse at
    inference time.

    Args:
        df: DataFrame with engineered features and an encoded target.

    Returns:
        A :class:`SplitData` instance with scaled train/test arrays.
    """
    feature_cols = [c for c in df.columns if c not in (config.TARGET_COLUMN, "species_encoded")]

    X = df[feature_cols].values
    y = df["species_encoded"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    save_object(scaler, config.SCALER_PATH)

    logger.info(
        "Split data into %d train / %d test rows across %d features.",
        len(X_train_scaled),
        len(X_test_scaled),
        len(feature_cols),
    )

    return SplitData(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_cols,
    )


def build_features(df: pd.DataFrame) -> tuple[SplitData, LabelEncoder]:
    """End-to-end feature pipeline: engineer -> encode -> split -> scale."""
    engineered = engineer_features(df)
    encoded, encoder = encode_target(engineered)
    split = split_and_scale(encoded)
    return split, encoder
