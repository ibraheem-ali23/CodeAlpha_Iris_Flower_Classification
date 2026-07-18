"""
visualization.py
=================
Generates and saves every visualization required for the Iris Flower
Classification project: EDA plots (histograms, boxplots, correlation
heatmap, pairplot) and model diagnostic plots (feature importance,
learning curve, confusion matrix, ROC curves, precision-recall curves).

All figures are written as PNG files into ``outputs/figures/``.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import learning_curve
from sklearn.preprocessing import label_binarize

import config
from src.utils import get_logger

matplotlib.use("Agg")  # headless backend, safe for scripts/CI
import matplotlib.pyplot as plt  # noqa: E402

logger = get_logger(__name__)

sns.set_theme(style="whitegrid")


def _savefig(fig: plt.Figure, filename: str) -> None:
    path = config.FIGURES_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)


def plot_histograms(df: pd.DataFrame) -> None:
    """Histogram of each numeric feature, split by species."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.flat, config.FEATURE_COLUMNS):
        sns.histplot(data=df, x=col, hue=config.TARGET_COLUMN, kde=True, ax=ax, palette="viridis")
        ax.set_title(f"Distribution of {col}")
    fig.suptitle("Feature Histograms by Species", fontsize=14)
    fig.tight_layout()
    _savefig(fig, "01_histograms.png")


def plot_boxplots(df: pd.DataFrame) -> None:
    """Boxplot of each numeric feature, split by species."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.flat, config.FEATURE_COLUMNS):
        sns.boxplot(
            data=df, x=config.TARGET_COLUMN, y=col, ax=ax,
            palette="viridis", hue=config.TARGET_COLUMN, legend=False,
        )
        ax.set_title(f"Boxplot of {col} by species")
    fig.suptitle("Feature Boxplots by Species", fontsize=14)
    fig.tight_layout()
    _savefig(fig, "02_boxplots.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Correlation heatmap across numeric features."""
    fig, ax = plt.subplots(figsize=(7, 6))
    corr = df[config.FEATURE_COLUMNS].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    _savefig(fig, "03_correlation_heatmap.png")


def plot_pairplot(df: pd.DataFrame) -> None:
    """Pairwise scatter plots colored by species."""
    grid = sns.pairplot(
        df[config.FEATURE_COLUMNS + [config.TARGET_COLUMN]],
        hue=config.TARGET_COLUMN,
        palette="viridis",
        diag_kind="kde",
    )
    grid.figure.suptitle("Pairplot of Iris Features", y=1.02, fontsize=14)
    path = config.FIGURES_DIR / "04_pairplot.png"
    grid.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(grid.figure)
    logger.info("Saved figure: %s", path)


def plot_feature_importance(model, feature_names: list[str]) -> None:
    """Bar chart of feature importance (tree-based models) or absolute
    coefficient magnitude (linear models). Skips gracefully otherwise."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_).mean(axis=0)
    else:
        logger.warning(
            "Model %s exposes neither feature_importances_ nor coef_; "
            "skipping feature importance plot.",
            type(model).__name__,
        )
        return

    order = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(
        x=importances[order],
        y=np.array(feature_names)[order],
        ax=ax,
        palette="viridis",
        hue=np.array(feature_names)[order],
        legend=False,
    )
    ax.set_title(f"Feature Importance ({type(model).__name__})")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    _savefig(fig, "05_feature_importance.png")


def plot_learning_curve(model, X: np.ndarray, y: np.ndarray) -> None:
    """Training vs. cross-validation accuracy as a function of sample size."""
    train_sizes, train_scores, val_scores = learning_curve(
        model,
        X,
        y,
        cv=config.CV_FOLDS,
        scoring="accuracy",
        train_sizes=np.linspace(0.1, 1.0, 8),
        random_state=config.RANDOM_STATE,
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Training accuracy")
    ax.plot(train_sizes, val_scores.mean(axis=1), "o-", label="Cross-validation accuracy")
    ax.fill_between(
        train_sizes,
        train_scores.mean(axis=1) - train_scores.std(axis=1),
        train_scores.mean(axis=1) + train_scores.std(axis=1),
        alpha=0.15,
    )
    ax.fill_between(
        train_sizes,
        val_scores.mean(axis=1) - val_scores.std(axis=1),
        val_scores.mean(axis=1) + val_scores.std(axis=1),
        alpha=0.15,
    )
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Learning Curve ({type(model).__name__})")
    ax.legend(loc="best")
    fig.tight_layout()
    _savefig(fig, "06_learning_curve.png")


def plot_confusion_matrix(
    model, X_test: np.ndarray, y_test: np.ndarray, class_names: list[str]
) -> None:
    """Confusion matrix heatmap on the test set."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=class_names, cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title("Confusion Matrix (Test Set)")
    fig.tight_layout()
    _savefig(fig, "07_confusion_matrix.png")


def plot_roc_curves(model, X_test: np.ndarray, y_test: np.ndarray, class_names: list[str]) -> None:
    """One-vs-rest ROC curve per class."""
    y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(7, 6))

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        logger.warning(
            "Model has no predict_proba/decision_function; skipping ROC curves."
        )
        return

    for i, class_name in enumerate(class_names):
        RocCurveDisplay.from_predictions(y_bin[:, i], y_score[:, i], name=class_name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_title("ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    _savefig(fig, "08_roc_curves.png")


def plot_precision_recall_curves(
    model, X_test: np.ndarray, y_test: np.ndarray, class_names: list[str]
) -> None:
    """One-vs-rest precision-recall curve per class."""
    y_bin = label_binarize(y_test, classes=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(7, 6))

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        logger.warning(
            "Model has no predict_proba/decision_function; skipping PR curves."
        )
        return

    for i, class_name in enumerate(class_names):
        PrecisionRecallDisplay.from_predictions(y_bin[:, i], y_score[:, i], name=class_name, ax=ax)
    ax.set_title("Precision-Recall Curves (One-vs-Rest)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    _savefig(fig, "09_precision_recall_curves.png")


def generate_eda_visualizations(df: pd.DataFrame) -> None:
    """Generate all dataset-level EDA plots."""
    plot_histograms(df)
    plot_boxplots(df)
    plot_correlation_heatmap(df)
    plot_pairplot(df)


def generate_model_visualizations(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    class_names: list[str],
) -> None:
    """Generate all model diagnostic plots."""
    plot_feature_importance(model, feature_names)
    plot_learning_curve(model, X_train, y_train)
    plot_confusion_matrix(model, X_test, y_test, class_names)
    plot_roc_curves(model, X_test, y_test, class_names)
    plot_precision_recall_curves(model, X_test, y_test, class_names)
