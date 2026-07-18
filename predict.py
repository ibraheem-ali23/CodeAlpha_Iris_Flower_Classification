"""
predict.py
==========
Load the trained model, scaler, and label encoder to predict the Iris
species for one or more flower measurements.

CLI usage:
    python predict.py --sepal_length 5.1 --sepal_width 3.5 \
                       --petal_length 1.4 --petal_width 0.2

Can also be imported and used programmatically via :func:`predict_species`.
"""

from __future__ import annotations

import argparse
from typing import TypedDict

import numpy as np
import pandas as pd

import config
from src.feature_engineering import engineer_features
from src.utils import get_logger, load_object

logger = get_logger(__name__)


class PredictionResult(TypedDict):
    species: str
    confidence: float | None
    class_probabilities: dict[str, float] | None


def _load_artifacts():
    """Load the trained model, scaler, and label encoder from disk.

    Raises:
        FileNotFoundError: If ``train.py`` has not been run yet.
    """
    missing = [
        p
        for p in (config.MODEL_PATH, config.SCALER_PATH, config.LABEL_ENCODER_PATH)
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing trained artifacts: "
            f"{[str(p) for p in missing]}. Run `python train.py` first."
        )
    model = load_object(config.MODEL_PATH)
    scaler = load_object(config.SCALER_PATH)
    encoder = load_object(config.LABEL_ENCODER_PATH)
    return model, scaler, encoder


def _validate_measurements(
    sepal_length: float, sepal_width: float, petal_length: float, petal_width: float
) -> None:
    """Basic sanity checks so obviously invalid input fails clearly and
    early rather than silently producing a meaningless prediction."""
    values = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }
    for name, value in values.items():
        if value is None or (isinstance(value, float) and np.isnan(value)):
            raise ValueError(f"{name} must be a number, got {value!r}.")
        if value <= 0:
            raise ValueError(f"{name} must be a positive number (measured in cm), got {value}.")
        if value > 30:
            raise ValueError(f"{name}={value} cm is outside a plausible Iris measurement range.")


def predict_species(
    sepal_length: float, sepal_width: float, petal_length: float, petal_width: float
) -> PredictionResult:
    """Predict the Iris species from four flower measurements.

    Args:
        sepal_length: Sepal length in centimeters.
        sepal_width: Sepal width in centimeters.
        petal_length: Petal length in centimeters.
        petal_width: Petal width in centimeters.

    Returns:
        A :class:`PredictionResult` with the predicted species name, the
        model's confidence in that prediction (if available), and the
        full per-class probability breakdown (if available).

    Raises:
        FileNotFoundError: If the model has not been trained yet.
        ValueError: If the input measurements are invalid.
    """
    _validate_measurements(sepal_length, sepal_width, petal_length, petal_width)
    model, scaler, encoder = _load_artifacts()

    raw = pd.DataFrame(
        [
            {
                "sepal_length": sepal_length,
                "sepal_width": sepal_width,
                "petal_length": petal_length,
                "petal_width": petal_width,
            }
        ]
    )
    engineered = engineer_features(raw)
    X = scaler.transform(engineered.values)

    pred_encoded = model.predict(X)[0]
    species = encoder.inverse_transform([pred_encoded])[0]

    confidence = None
    class_probabilities = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        class_probabilities = {
            cls: float(p) for cls, p in zip(encoder.classes_, proba)
        }
        confidence = float(proba[pred_encoded])

    return PredictionResult(
        species=str(species),
        confidence=confidence,
        class_probabilities=class_probabilities,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict Iris species from measurements (cm).")
    parser.add_argument("--sepal_length", type=float, required=True)
    parser.add_argument("--sepal_width", type=float, required=True)
    parser.add_argument("--petal_length", type=float, required=True)
    parser.add_argument("--petal_width", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = predict_species(
        args.sepal_length, args.sepal_width, args.petal_length, args.petal_width
    )
    logger.info("Predicted species: %s", result["species"])
    if result["confidence"] is not None:
        logger.info("Confidence: %.2f%%", result["confidence"] * 100)
    if result["class_probabilities"]:
        for cls, prob in result["class_probabilities"].items():
            logger.info("  %s: %.2f%%", cls, prob * 100)


if __name__ == "__main__":
    main()
