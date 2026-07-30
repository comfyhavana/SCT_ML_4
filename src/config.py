from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset"
RAW_DATASET_DIR = DATA_DIR / "leapGestRecog"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
EVAL_DIR = OUTPUT_DIR / "eval"
LANDMARKS_DIR = OUTPUT_DIR / "landmarks"

EXPECTED_GESTURE_LABELS = (
    "01_palm",
    "02_l",
    "03_fist",
    "04_fist_moved",
    "05_thumb",
    "06_index",
    "07_ok",
    "08_palm_moved",
    "09_c",
    "10_down",
)

LANDMARKS_TRAIN_CSV = LANDMARKS_DIR / "landmarks_train.csv"
LANDMARKS_VAL_CSV = LANDMARKS_DIR / "landmarks_val.csv"
LANDMARKS_TEST_CSV = LANDMARKS_DIR / "landmarks_test.csv"
CLEAN_LANDMARKS_CSV = LANDMARKS_DIR / "clean_landmarks.csv"
FAILED_DETECTIONS_CSV = LANDMARKS_DIR / "failed_images.csv"
SPLIT_SUMMARY_CSV = LANDMARKS_DIR / "split_summary.csv"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
HIDDEN_SIZES = (128, 64, 32)
DROPOUT = 0.3
INPUT_DIM = 63
LANDMARK_FEATURE_COLUMNS = tuple(f"lm_{index}" for index in range(INPUT_DIM))
METADATA_COLUMNS = ("subject_id", "label", "filename")


def get_num_classes(csv_path: Path | None = None) -> int:
    if csv_path is None:
        return len(EXPECTED_GESTURE_LABELS)

    path = csv_path
    if not path.exists():
        raise FileNotFoundError(f"Landmark CSV not found: {path}")

    df = pd.read_csv(path)
    return int(df["label"].astype(str).nunique())


NUM_CLASSES = len(EXPECTED_GESTURE_LABELS)
