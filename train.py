"""
train.py
========
End-to-end training entry point for the CodeAlpha Iris Flower
Classification project.

Run with:
    python train.py

Pipeline stages:
    1. Load raw data (Kaggle if available, else the equivalent bundled UCI copy).
    2. Clean data (missing values, duplicates, outlier detection).
    3. Feature engineering, target encoding, train/test split, scaling.
    4. Compare candidate models with hyperparameter tuning (GridSearchCV).
    5. Select and refit the best model.
    6. Evaluate on the held-out test set.
    7. Generate and save all visualizations.
    8. Persist the trained model, scaler, label encoder, and metrics.
"""

from __future__ import annotations

import config
from src.evaluation import evaluate_model
from src.feature_engineering import build_features
from src.model import compare_models
from src.preprocessing import load_and_clean
from src.utils import get_logger, save_json, save_object, timer
from src.visualization import generate_eda_visualizations, generate_model_visualizations

logger = get_logger(__name__)


def main() -> None:
    logger.info("=== STAGE 1/6: Loading & cleaning data ===")
    df = load_and_clean()

    logger.info("=== STAGE 2/6: EDA visualizations ===")
    generate_eda_visualizations(df)

    logger.info("=== STAGE 3/6: Feature engineering ===")
    split, _encoder = build_features(df)

    logger.info("=== STAGE 4/6: Model comparison & hyperparameter tuning ===")
    with timer("Full model comparison", logger):
        selection = compare_models(split.X_train, split.y_train)

    comparison_table = {
        r.name: {"cv_accuracy": r.cv_accuracy, "best_params": r.best_params}
        for r in selection.all_results
    }
    logger.info("Model comparison results: %s", comparison_table)

    logger.info("=== STAGE 5/6: Evaluating best model (%s) ===", selection.best_model_name)
    metrics = evaluate_model(selection.best_model, split.X_test, split.y_test, config.CLASS_NAMES)
    metrics["best_model_name"] = selection.best_model_name
    metrics["model_comparison"] = comparison_table

    logger.info("=== STAGE 6/6: Saving model, metrics & diagnostic plots ===")
    save_object(selection.best_model, config.MODEL_PATH)
    save_json(metrics, config.METRICS_PATH)
    generate_model_visualizations(
        selection.best_model,
        split.X_train,
        split.y_train,
        split.X_test,
        split.y_test,
        split.feature_names,
        config.CLASS_NAMES,
    )

    logger.info(
        "Training complete. Best model: %s | Test accuracy: %.4f | Saved to %s",
        selection.best_model_name,
        metrics["accuracy"],
        config.MODEL_PATH,
    )


if __name__ == "__main__":
    main()
