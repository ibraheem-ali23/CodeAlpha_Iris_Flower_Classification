"""
streamlit_app.py
=================
Professional Streamlit web application for the CodeAlpha Iris Flower
Classification project.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow running via `streamlit run app/streamlit_app.py` from any directory.
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config  # noqa: E402
from predict import predict_species  # noqa: E402

st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="centered",
)

st.title("🌸 Iris Flower Classification")
st.caption(
    "CodeAlpha Data Science Internship — Task 1. "
    "Predicts the Iris species from four flower measurements using a "
    "trained scikit-learn model."
)

if not config.MODEL_PATH.exists():
    st.error(
        "No trained model found. Please run `python train.py` from the "
        "project root before launching this app."
    )
    st.stop()

with st.sidebar:
    st.header("About")
    st.write(
        "This app loads a model trained on the classic Iris dataset "
        "(4 measurements -> 3 species: *setosa*, *versicolor*, *virginica*)."
    )
    st.write(f"Kaggle dataset: [{config.KAGGLE_DATASET_SLUG}]({config.KAGGLE_DATASET_URL})")

st.subheader("Enter flower measurements (cm)")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input(
        "Sepal length", min_value=0.1, max_value=15.0, value=5.1, step=0.1
    )
    petal_length = st.number_input(
        "Petal length", min_value=0.1, max_value=15.0, value=1.4, step=0.1
    )
with col2:
    sepal_width = st.number_input(
        "Sepal width", min_value=0.1, max_value=15.0, value=3.5, step=0.1
    )
    petal_width = st.number_input(
        "Petal width", min_value=0.1, max_value=15.0, value=0.2, step=0.1
    )

if st.button("Predict species", type="primary"):
    try:
        result = predict_species(sepal_length, sepal_width, petal_length, petal_width)
    except (ValueError, FileNotFoundError) as exc:
        st.error(f"Could not make a prediction: {exc}")
    else:
        st.success(f"Predicted species: **{result['species'].capitalize()}**")

        if result["confidence"] is not None:
            st.metric("Model confidence", f"{result['confidence'] * 100:.2f}%")

        if result["class_probabilities"]:
            st.subheader("Class probabilities")
            proba_df = pd.DataFrame(
                {
                    "species": list(result["class_probabilities"].keys()),
                    "probability": list(result["class_probabilities"].values()),
                }
            ).sort_values("probability", ascending=False)
            st.bar_chart(proba_df.set_index("species"))

st.divider()
st.caption(
    "Tip: setosa is easiest to separate (small petals); versicolor and "
    "virginica overlap slightly on petal measurements."
)
