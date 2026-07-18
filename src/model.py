"""
model.py
========
Defines candidate classification models, runs hyperparameter tuning with
grid search + cross-validation for each, and selects the best-performing
model on held-out validation accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from src.utils import get_logger, timer

logger = get_logger(__name__)

_MODEL_REGISTRY = {
    "LogisticRegression": LogisticRegression,
    "KNeighborsClassifier": KNeighborsClassifier,
    "SVC": SVC,
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "RandomForestClassifier": RandomForestClassifier,
}


@dataclass
class TuningResult:
    """Result of tuning a single candidate model."""

    name: str
    best_estimator: object
    best_params: dict
    cv_accuracy: float


@dataclass
class ModelSelectionResult:
    """Result of comparing all candidate models."""

    best_model_name: str
    best_model: object
    all_results: list[TuningResult] = field(default_factory=list)


def tune_model(name: str, X_train: np.ndarray, y_train: np.ndarray) -> TuningResult:
    """Run grid search cross-validation for a single candidate model.

    Args:
        name: Key into ``config.MODEL_GRID`` / the internal model registry.
        X_train: Scaled training features.
        y_train: Encoded training labels.

    Returns:
        A :class:`TuningResult` with the best estimator found for this model
        family, its best hyperparameters, and mean CV accuracy.
    """
    model_cls = _MODEL_REGISTRY[name]
    param_grid = config.MODEL_GRID[name]

    init_kwargs = {"random_state": config.RANDOM_STATE} if name != "KNeighborsClassifier" else {}
    base_model = model_cls(**init_kwargs)

    search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=config.CV_FOLDS,
        scoring="accuracy",
        n_jobs=-1,
    )
    with timer(f"GridSearchCV for {name}", logger):
        search.fit(X_train, y_train)

    logger.info(
        "%s -> best CV accuracy=%.4f, params=%s",
        name,
        search.best_score_,
        search.best_params_,
    )
    return TuningResult(
        name=name,
        best_estimator=search.best_estimator_,
        best_params=search.best_params_,
        cv_accuracy=float(search.best_score_),
    )


def compare_models(X_train: np.ndarray, y_train: np.ndarray) -> ModelSelectionResult:
    """Tune every candidate model and select the one with the highest
    cross-validated accuracy.

    Args:
        X_train: Scaled training features.
        y_train: Encoded training labels.

    Returns:
        A :class:`ModelSelectionResult` describing the winning model and
        the full comparison table.
    """
    results = [tune_model(name, X_train, y_train) for name in config.MODEL_GRID]
    best = max(results, key=lambda r: r.cv_accuracy)
    logger.info(
        "Selected best model: %s (CV accuracy=%.4f)", best.name, best.cv_accuracy
    )
    return ModelSelectionResult(
        best_model_name=best.name, best_model=best.best_estimator, all_results=results
    )
