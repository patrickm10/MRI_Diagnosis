#!/usr/bin/env python3
"""CLI entry point for MRI diagnosis training and evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mri_diagnosis.config import Config
from mri_diagnosis.train import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the MRI diagnosis model.")
    parser.add_argument(
        "--db-dir",
        default=Config().db_dir,
        help="Path to extracted Image_DB/Image_DB directory.",
    )
    parser.add_argument(
        "--work-dir",
        default=Config().work_dir,
        help="Directory for generated train/valid/test splits.",
    )
    parser.add_argument("--epochs", type=int, default=Config().epochs)
    parser.add_argument("--batch-size", type=int, default=Config().batch_size)
    parser.add_argument("--seed", type=int, default=Config().random_seed)
    parser.add_argument("--no-samples", action="store_true", help="Skip sample batch plot.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config(
        db_dir=args.db_dir,
        work_dir=args.work_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        random_seed=args.seed,
    )
    run_training(config=config, show_samples=not args.no_samples)


if __name__ == "__main__":
    main()
