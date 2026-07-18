"""Unit tests for predict.py

These tests require a trained model to already exist (run `python train.py`
first, or rely on the GitHub Actions workflow which trains before testing).
"""

from __future__ import annotations

import pytest

import config
from predict import predict_species

pytestmark = pytest.mark.skipif(
    not config.MODEL_PATH.exists(),
    reason="Trained model not found -- run `python train.py` first.",
)


def test_predict_species_setosa_like_sample() -> None:
    result = predict_species(5.1, 3.5, 1.4, 0.2)
    assert result["species"] == "setosa"
    assert result["confidence"] is None or 0.0 <= result["confidence"] <= 1.0


def test_predict_species_virginica_like_sample() -> None:
    result = predict_species(6.7, 3.0, 5.8, 2.2)
    assert result["species"] == "virginica"


@pytest.mark.parametrize(
    "measurements",
    [
        (-1.0, 3.5, 1.4, 0.2),
        (5.1, 0.0, 1.4, 0.2),
        (5.1, 3.5, 100.0, 0.2),
    ],
)
def test_predict_species_rejects_invalid_input(measurements) -> None:
    with pytest.raises(ValueError):
        predict_species(*measurements)
