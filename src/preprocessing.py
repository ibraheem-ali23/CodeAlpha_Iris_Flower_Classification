"""
preprocessing.py
================
Handles dataset acquisition and cleaning for the Iris Flower Classification
project:

    * Downloading the official Kaggle dataset (``uciml/iris``) when the
      Kaggle API is configured, with an automatic, data-identical fallback
      to scikit-learn's bundled copy of the same UCI Iris dataset.
    * Cleaning: column renaming, missing-value handling, duplicate removal.
    * Outlier detection using the IQR method (reported, not silently dropped,
      since Iris outliers are usually genuine biological variation).
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris

import config
from src.utils import get_logger

logger = get_logger(__name__)

_COLUMN_RENAME_MAP = {
    "SepalLengthCm": "sepal_length",
    "SepalWidthCm": "sepal_width",
    "PetalLengthCm": "petal_length",
    "PetalWidthCm": "petal_width",
    "Species": "species",
}


def _download_from_kaggle(dest_csv: Path) -> bool:
    """Attempt to download the official Kaggle Iris dataset via the Kaggle API.

    Requires the ``kaggle`` package and a valid ``~/.kaggle/kaggle.json``
    credentials file. This is attempted first so the pipeline uses the
    canonical Kaggle source whenever the environment supports it.

    Args:
        dest_csv: Where the resulting raw CSV should be written.

    Returns:
        True if the download succeeded, False otherwise (falls back to
        the bundled UCI copy in :func:`load_raw_data`).
    """
    try:
        import kaggle  # noqa: F401
    except ImportError:
        logger.warning(
            "Kaggle package not installed. Run "
            "`pip install kaggle` and place credentials in "
            "~/.kaggle/kaggle.json to enable automatic download. "
            "Falling back to the equivalent bundled UCI Iris dataset."
        )
        return False

    try:
        download_dir = config.DATA_DIR / "_kaggle_download"
        download_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "kaggle",
                "datasets",
                "download",
                "-d",
                config.KAGGLE_DATASET_SLUG,
                "-p",
                str(download_dir),
            ],
            check=True,
            capture_output=True,
        )
        zip_path = next(download_dir.glob("*.zip"))
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(download_dir)

        csv_candidates = list(download_dir.glob("*.csv"))
        if not csv_candidates:
            logger.warning("Kaggle archive did not contain a CSV file.")
            return False

        raw_df = pd.read_csv(csv_candidates[0])
        raw_df = raw_df.rename(columns=_COLUMN_RENAME_MAP)
        if "Id" in raw_df.columns:
            raw_df = raw_df.drop(columns=["Id"])
        raw_df["species"] = (
            raw_df["species"].str.replace("Iris-", "", regex=False).str.lower()
        )
        raw_df.to_csv(dest_csv, index=False)
        logger.info("Downloaded official Kaggle dataset to %s", dest_csv)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Kaggle download failed (%s). Using bundled UCI copy.", exc)
        return False


def load_raw_data() -> pd.DataFrame:
    """Load the raw Iris dataset, downloading it from Kaggle if possible.

    The Kaggle dataset ``uciml/iris`` and scikit-learn's bundled
    ``load_iris`` originate from the same canonical UCI Machine Learning
    Repository source, so the fallback is data-identical -- only the
    acquisition path differs.

    Returns:
        Raw (uncleaned) DataFrame with feature columns and a ``species``
        target column.
    """
    if config.RAW_DATA_PATH.exists():
        logger.info("Raw dataset already present at %s", config.RAW_DATA_PATH)
        return pd.read_csv(config.RAW_DATA_PATH)

    if _download_from_kaggle(config.RAW_DATA_PATH):
        return pd.read_csv(config.RAW_DATA_PATH)

    # Fallback: scikit-learn's bundled copy of the same UCI Iris dataset.
    raw = load_iris(as_frame=True)
    df = raw.frame.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
        }
    )
    df["species"] = df["target"].map(dict(enumerate(config.CLASS_NAMES)))
    df = df.drop(columns=["target"])
    df.to_csv(config.RAW_DATA_PATH, index=False)
    logger.info("Saved bundled UCI Iris dataset to %s", config.RAW_DATA_PATH)
    return df


def detect_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Flag outliers per numeric column using the 1.5 * IQR rule.

    Args:
        df: Input DataFrame.
        columns: Numeric columns to check.

    Returns:
        A boolean DataFrame (same shape as ``df[columns]``) where True marks
        an outlier cell.
    """
    outlier_flags = pd.DataFrame(index=df.index)
    for col in columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_flags[col] = (df[col] < lower) | (df[col] > upper)
    return outlier_flags


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Iris dataset.

    Steps:
        1. Standardize column names (already handled at load time, but this
           is defensive in case a different raw file is supplied).
        2. Handle missing values (median imputation for numeric columns).
        3. Remove exact duplicate rows.
        4. Detect (and log) outliers via IQR without removing genuine
           biological variation.

    Args:
        df: Raw DataFrame from :func:`load_raw_data`.

    Returns:
        Cleaned DataFrame ready for feature engineering.
    """
    df = df.copy()
    df = df.rename(columns=_COLUMN_RENAME_MAP)

    n_missing = df[config.FEATURE_COLUMNS].isna().sum().sum()
    if n_missing:
        logger.info("Imputing %d missing numeric values with column medians.", n_missing)
        for col in config.FEATURE_COLUMNS:
            df[col] = df[col].fillna(df[col].median())
    else:
        logger.info("No missing values detected.")

    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dropped = n_before - len(df)
    logger.info("Removed %d duplicate rows.", n_dropped)

    outlier_flags = detect_outliers_iqr(df, config.FEATURE_COLUMNS)
    n_outliers = int(outlier_flags.any(axis=1).sum())
    logger.info(
        "Detected %d row(s) with at least one IQR outlier feature "
        "(kept -- likely genuine biological variation, not data errors).",
        n_outliers,
    )

    df.to_csv(config.CLEAN_DATA_PATH, index=False)
    logger.info("Saved cleaned dataset to %s", config.CLEAN_DATA_PATH)
    return df


def load_and_clean() -> pd.DataFrame:
    """Convenience wrapper: load raw data then clean it in one call."""
    return clean_data(load_raw_data())


if __name__ == "__main__":
    cleaned = load_and_clean()
    print(cleaned.describe(include="all"))
