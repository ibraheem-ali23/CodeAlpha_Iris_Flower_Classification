# Changelog

All notable changes to this project are documented in this file.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

## [1.0.0] - 2026-07-19

### Added
- Initial repository structure (`src/`, `app/`, `tests/`, `models/`, `outputs/`).
- Data acquisition pipeline with Kaggle API support and an automatic,
  data-identical fallback to scikit-learn's bundled UCI Iris dataset.
- Data cleaning: missing-value imputation, duplicate removal, IQR-based
  outlier detection and reporting.
- Feature engineering: sepal/petal area and length/width ratio features.
- Label encoding, feature scaling, stratified train/test split.
- Model comparison across Logistic Regression, KNN, SVC, Decision Tree,
  and Random Forest with `GridSearchCV` hyperparameter tuning.
- Automatic best-model selection based on cross-validated accuracy.
- Full evaluation suite: accuracy, macro precision/recall/F1, confusion
  matrix, classification report.
- Nine saved visualizations: histograms, boxplots, correlation heatmap,
  pairplot, feature importance, learning curve, confusion matrix, ROC
  curves, precision-recall curves.
- `train.py`, `predict.py`, and unified `main.py` CLI entry points.
- Streamlit web app (`app/streamlit_app.py`) with graceful invalid-input
  handling and per-class probability display.
- Unit test suite (`tests/`) covering preprocessing, feature engineering,
  model tuning, and prediction/validation.
- GitHub Actions CI workflow to train and test on every push.
- Project scaffolding: `requirements.txt`, `LICENSE` (MIT),
  `CONTRIBUTING.md`, `.gitignore`, professional `README.md`.

### Notes
- The Kaggle dataset (`uciml/iris`) and scikit-learn's bundled `load_iris`
  originate from the same canonical UCI Machine Learning Repository
  source; the fallback path only changes *how* the data is acquired, not
  its content.
