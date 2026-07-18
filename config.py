"""
config.py
=========
Central configuration for the CodeAlpha Iris Flower Classification project.

All paths, constants, and reusable settings live here so that every other
module (train.py, predict.py, src/*.py, app/streamlit_app.py) imports from
a single source of truth instead of hard-coding values.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Project root & directories
# --------------------------------------------------------------------------- #
ROOT_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_PATH: Path = DATA_DIR / "iris_raw.csv"
CLEAN_DATA_PATH: Path = DATA_DIR / "iris_clean.csv"

MODELS_DIR: Path = ROOT_DIR / "models"
MODEL_PATH: Path = MODELS_DIR / "trained_model.pkl"
LABEL_ENCODER_PATH: Path = MODELS_DIR / "label_encoder.pkl"
SCALER_PATH: Path = MODELS_DIR / "scaler.pkl"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"

OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"

# --------------------------------------------------------------------------- #
# Dataset metadata
# --------------------------------------------------------------------------- #
KAGGLE_DATASET_SLUG: str = "uciml/iris"
KAGGLE_DATASET_URL: str = "https://www.kaggle.com/datasets/uciml/iris"

FEATURE_COLUMNS: list[str] = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]
TARGET_COLUMN: str = "species"
CLASS_NAMES: list[str] = ["setosa", "versicolor", "virginica"]

# --------------------------------------------------------------------------- #
# Reproducibility & modeling
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5

# Candidate models and their hyperparameter search grids for tuning.
MODEL_GRID: dict = {
    "LogisticRegression": {
        "C": [0.1, 1, 10, 100],
        "solver": ["lbfgs"],
        "max_iter": [1000],
    },
    "KNeighborsClassifier": {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
    },
    "SVC": {
        "C": [0.1, 1, 10, 100],
        "kernel": ["linear", "rbf"],
        "gamma": ["scale", "auto"],
    },
    "DecisionTreeClassifier": {
        "max_depth": [2, 3, 4, 5, None],
        "criterion": ["gini", "entropy"],
    },
    "RandomForestClassifier": {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, None],
        "criterion": ["gini", "entropy"],
    },
}

for _dir in (DATA_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
