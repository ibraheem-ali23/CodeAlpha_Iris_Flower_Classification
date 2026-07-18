"""
main.py
=======
Single CLI entry point for the CodeAlpha Iris Flower Classification project.

Usage:
    python main.py train
    python main.py predict --sepal_length 5.1 --sepal_width 3.5 \
                            --petal_length 1.4 --petal_width 0.2
"""

from __future__ import annotations

import argparse
import sys


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="CodeAlpha Iris Flower Classification - train or predict.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train", help="Run the full training pipeline.")

    predict_parser = subparsers.add_parser("predict", help="Predict a single sample.")
    predict_parser.add_argument("--sepal_length", type=float, required=True)
    predict_parser.add_argument("--sepal_width", type=float, required=True)
    predict_parser.add_argument("--petal_length", type=float, required=True)
    predict_parser.add_argument("--petal_width", type=float, required=True)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        import train

        train.main()
    elif args.command == "predict":
        from predict import predict_species

        result = predict_species(
            args.sepal_length, args.sepal_width, args.petal_length, args.petal_width
        )
        print(f"Predicted species: {result['species']}")
        if result["confidence"] is not None:
            print(f"Confidence: {result['confidence'] * 100:.2f}%")
        if result["class_probabilities"]:
            for cls, prob in result["class_probabilities"].items():
                print(f"  {cls}: {prob * 100:.2f}%")


if __name__ == "__main__":
    main(sys.argv[1:])
