from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LANDMARKS_DIR, RAW_DATASET_DIR
from src.preprocessing_pipeline import process_dataset


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Extract MediaPipe hand landmarks from the raw LeapGestRecog dataset")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATASET_DIR, help="Path to the LeapGestRecog dataset root")
    parser.add_argument("--output-dir", type=Path, default=LANDMARKS_DIR, help="Directory where landmark CSVs will be written")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-detection-confidence", type=float, default=0.3)
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for processing the first N images")
    args = parser.parse_args()

    artifacts = process_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        min_detection_confidence=args.min_detection_confidence,
        limit=args.limit,
    )

    print("\nPreprocessing complete")
    print(f"  clean_landmarks.csv: {artifacts.clean_count} rows")
    print(f"  failed_images.csv: {artifacts.failed_count} rows")
    print(f"  train: {artifacts.train_csv}")
    print(f"  val:   {artifacts.val_csv}")
    print(f"  test:  {artifacts.test_csv}")
    print(f"  split summary: {artifacts.split_summary_csv}")


if __name__ == "__main__":
    main()
