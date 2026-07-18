"""
evaluation.py
=============
Computes classification evaluation metrics (accuracy, precision, recall,
F1, confusion matrix, full classification report) for a trained model on
the held-out test set.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils import get_logger

logger = get_logger(__name__)


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, class_names: list[str]) -> dict:
    """Evaluate a fitted classifier on the test set.

    Args:
        model: A fitted scikit-learn compatible classifier.
        X_test: Scaled test features.
        y_test: Encoded true test labels.
        class_names: Human-readable class names in label-encoded order.

    Returns:
        Dictionary of metrics: accuracy, macro precision/recall/F1,
        the confusion matrix (as a nested list), and the full text
        classification report.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=class_names
        ),
    }

    logger.info(
        "Test set -> accuracy=%.4f, precision(macro)=%.4f, recall(macro)=%.4f, f1(macro)=%.4f",
        metrics["accuracy"],
        metrics["precision_macro"],
        metrics["recall_macro"],
        metrics["f1_macro"],
    )
    logger.info("\n%s", metrics["classification_report"])
    return metrics
