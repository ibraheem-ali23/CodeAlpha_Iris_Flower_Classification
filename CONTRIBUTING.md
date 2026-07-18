# Contributing to CodeAlpha_IrisFlowerClassification

Thanks for your interest in improving this project! This started as a
CodeAlpha Data Science internship task, but contributions are welcome.

## Getting started

1. Fork the repository and clone your fork.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Development workflow

- Run the full pipeline with `python train.py` before opening a PR to make
  sure your change doesn't break training.
- Run the test suite with `pytest tests/ -v`.
- Keep code PEP8-compliant and type-hinted (see existing modules in `src/`
  for the expected style).
- Add or update unit tests in `tests/` for any behavioral change.
- Update `README.md` and `CHANGELOG.md` if your change affects usage or
  results.

## Commit messages

Use short, imperative-mood commit messages, e.g. `Add outlier visualization`,
`Fix scaler leakage in train/test split`.

## Pull requests

- Describe what changed and why.
- Link any related issue.
- Make sure the GitHub Actions workflow (`.github/workflows/python.yml`)
  passes before requesting review.

## Code of conduct

Be respectful and constructive. This is a learning-oriented project and
beginner questions are welcome.
