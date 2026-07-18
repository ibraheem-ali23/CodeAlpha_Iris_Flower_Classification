# 🌸 CodeAlpha_IrisFlowerClassification

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![Streamlit](https://img.shields.io/badge/streamlit-app-red)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF)
![License](https://img.shields.io/badge/license-MIT-green)

**CodeAlpha Data Science Internship — Task 1**

A complete, production-quality machine learning pipeline that classifies
Iris flowers into *setosa*, *versicolor*, or *virginica* from four
measurements, complete with EDA, model comparison, hyperparameter tuning,
a full evaluation/visualization suite, a Streamlit web app, unit tests,
and CI.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Folder Structure](#folder-structure)
- [Installation](#installation)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
  - [Training](#training)
  - [Prediction](#prediction)
  - [Streamlit App](#streamlit-app)
- [Results & Model Performance](#results--model-performance)
- [Visualizations](#visualizations)
- [Testing & CI](#testing--ci)
- [Future Improvements](#future-improvements)
- [Author](#author)
- [License](#license)

---

## Project Overview

This project implements an end-to-end supervised classification pipeline
for the classic Iris flower dataset. It goes beyond a minimal script: the
codebase is modular (`src/`), fully type-hinted, documented, unit-tested,
and packaged with a Streamlit UI and a CI workflow — the same structure
used for real production ML projects.

## Problem Statement

Given four physical measurements of an Iris flower — sepal length, sepal
width, petal length, and petal width (all in cm) — predict which of the
three species (*setosa*, *versicolor*, *virginica*) the flower belongs
to. This is a classic multi-class classification problem used to teach
core ML concepts: data cleaning, feature engineering, model selection,
hyperparameter tuning, and evaluation.

## Dataset

- **Kaggle dataset:** [uciml/iris](https://www.kaggle.com/datasets/uciml/iris)
- **Download command** (requires the `kaggle` CLI and a configured
  `~/.kaggle/kaggle.json` API token):
  ```bash
  kaggle datasets download -d uciml/iris -p data/
  ```
- **150 samples**, 3 balanced classes (50 each), 4 numeric features.
- **Acquisition behavior:** `src/preprocessing.py` tries the Kaggle API
  first. If the Kaggle package/credentials aren't available in the
  current environment (e.g. this sandboxed build environment, which has
  no network access to kaggle.com), it automatically falls back to
  scikit-learn's bundled `load_iris()` dataset. Both sources originate
  from the **same canonical UCI Machine Learning Repository data** — the
  fallback only changes *how* the data is fetched, not its content — so
  results are reproducible either way. The raw data is cached at
  `data/iris_raw.csv` and the cleaned version at `data/iris_clean.csv`.

## Folder Structure

```
CodeAlpha_IrisFlowerClassification/
│
├── data/                     # Raw & cleaned datasets (generated on first run)
├── notebooks/
│   └── eda_and_modeling.ipynb
├── src/
│   ├── preprocessing.py      # Load, clean, dedupe, outlier detection
│   ├── feature_engineering.py# Feature creation, encoding, scaling, split
│   ├── model.py              # Model registry, GridSearchCV tuning, selection
│   ├── evaluation.py         # Accuracy, precision/recall/F1, confusion matrix
│   ├── visualization.py      # All 9 required plots
│   └── utils.py              # Logging, serialization, timing helpers
├── app/
│   └── streamlit_app.py      # Interactive prediction web app
├── models/
│   ├── trained_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   └── metrics.json
├── outputs/
│   ├── figures/               # 9 saved PNG visualizations
│   └── reports/
├── tests/                     # pytest unit tests (16 tests)
├── .github/workflows/python.yml  # CI: lint, train, test on every push
├── main.py                    # Unified CLI (train | predict)
├── train.py                   # Full training pipeline
├── predict.py                 # Prediction + input validation
├── config.py                  # Central paths, constants, hyperparameters
├── requirements.txt
├── README.md
├── LICENSE
├── CONTRIBUTING.md
└── CHANGELOG.md
```

## Installation

```bash
git clone https://github.com/<your-username>/CodeAlpha_IrisFlowerClassification.git
cd CodeAlpha_IrisFlowerClassification

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Requirements

- Python 3.10+
- pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, streamlit,
  kaggle, pytest (see `requirements.txt` for pinned minimum versions)

## How to Run

### Training

```bash
python train.py
# or
python main.py train
```
This runs the full pipeline: load/clean data → EDA plots → feature
engineering → compare 5 models with `GridSearchCV` → select the best →
evaluate on the test set → save the model, scaler, encoder, metrics, and
diagnostic plots.

### Prediction

```bash
python predict.py --sepal_length 5.1 --sepal_width 3.5 \
                   --petal_length 1.4 --petal_width 0.2
# or
python main.py predict --sepal_length 5.1 --sepal_width 3.5 \
                        --petal_length 1.4 --petal_width 0.2
```
Invalid input (negative values, zero, or biologically implausible
measurements) is rejected with a clear error message rather than
producing a meaningless prediction.

### Streamlit App

```bash
streamlit run app/streamlit_app.py
```
Enter measurements in the sidebar/form, click **Predict species**, and
see the predicted class, confidence score, and full per-class
probability breakdown as a bar chart.

## Results & Model Performance

Five model families were compared with 5-fold cross-validated
`GridSearchCV` over the search grids defined in `config.MODEL_GRID`:

| Model                  | CV Accuracy | Best Hyperparameters |
|-------------------------|:-----------:|-----------------------|
| Decision Tree ⭐ (best) | 0.983       | `criterion=gini, max_depth=2` |
| SVC                     | 0.975       | `C=0.1, kernel=linear` |
| K-Nearest Neighbors     | 0.967       | `n_neighbors=3, weights=uniform` |
| Logistic Regression     | 0.958       | `C=1, solver=lbfgs` |
| Random Forest           | 0.958       | `criterion=gini, max_depth=3, n_estimators=50` |

**Selected model:** Decision Tree Classifier

**Held-out test set performance** (30 samples, stratified 80/20 split):

| Metric              | Score  |
|---------------------|:------:|
| Accuracy             | 0.933  |
| Precision (macro)    | 0.944  |
| Recall (macro)       | 0.933  |
| F1-score (macro)     | 0.933  |

```
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        10
  versicolor       1.00      0.80      0.89        10
   virginica       0.83      1.00      0.91        10

    accuracy                           0.93        30
   macro avg       0.94      0.93      0.93        30
weighted avg       0.94      0.93      0.93        30
```

*Setosa is perfectly separable from the other two species; the small
remaining confusion is between versicolor and virginica, which is the
well-known overlap in this dataset (they share more similar petal
dimensions than setosa does with either).* Full numeric results are
saved to `models/metrics.json` after each training run — re-running
`train.py` may produce marginally different numbers depending on the
`GridSearchCV` tie-breaking and the exact acquisition path.

## Visualizations

All figures are generated automatically by `train.py` and saved to
`outputs/figures/`:

1. `01_histograms.png` — feature distributions by species
2. `02_boxplots.png` — feature spread/outliers by species
3. `03_correlation_heatmap.png` — feature correlation matrix
4. `04_pairplot.png` — pairwise feature scatter plots
5. `05_feature_importance.png` — importance/coefficients of the best model
6. `06_learning_curve.png` — training vs. cross-validation accuracy
7. `07_confusion_matrix.png` — test-set confusion matrix
8. `08_roc_curves.png` — one-vs-rest ROC curves
9. `09_precision_recall_curves.png` — one-vs-rest precision-recall curves

## Testing & CI

```bash
pytest tests/ -v
```
16 unit tests cover preprocessing, feature engineering, model tuning, and
prediction/input-validation. `.github/workflows/python.yml` runs linting
(`flake8`), the full training pipeline, and the test suite on every push
and pull request across Python 3.10–3.12, and uploads the trained model
and figures as build artifacts.

## Future Improvements

- Add SHAP-based explainability for individual predictions.
- Package the trained model behind a lightweight REST API (FastAPI) in
  addition to the Streamlit app.
- Add a model registry / versioning step (e.g. MLflow) if this pipeline
  pattern is reused for a less trivial, evolving dataset.
- Extend the Streamlit app with batch CSV upload for multiple
  predictions at once.

## Author

**Ibraheem Ali Mohamed**
Built as part of the CodeAlpha Data Science Internship (Task 1).

## License

Released under the [MIT License](LICENSE).
