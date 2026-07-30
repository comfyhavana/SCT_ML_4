from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - optional dependency fallback

    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        return iterable

try:
    from mediapipe.python.solutions import hands as mp_hands
except ImportError as exc:  # pragma: no cover - runtime guard
    raise SystemExit("MediaPipe Hands is not available. Install it with `pip install mediapipe`.") from exc

from src.config import (
    CLEAN_LANDMARKS_CSV,
    EXPECTED_GESTURE_LABELS,
    FAILED_DETECTIONS_CSV,
    LANDMARKS_TEST_CSV,
    LANDMARKS_TRAIN_CSV,
    LANDMARKS_VAL_CSV,
    LANDMARK_FEATURE_COLUMNS,
    RAW_DATASET_DIR,
    SPLIT_SUMMARY_CSV,
)
from src.landmark_utils import extract_normalized_landmarks


LOGGER = logging.getLogger(__name__)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class RawSample:
    subject_id: str
    label: str
    filename: str
    image_path: Path


@dataclass(frozen=True)
class SplitSummary:
    label: str
    row_count: int
    class_counts: dict[str, int]
    class_percentages: dict[str, float]
    missing_classes: list[str]


@dataclass(frozen=True)
class PreprocessingArtifacts:
    clean_csv: Path
    failed_csv: Path
    train_csv: Path
    val_csv: Path
    test_csv: Path
    clean_count: int
    failed_count: int
    split_summary_csv: Path


def resolve_raw_dataset_root(data_dir: Path | None = None) -> Path:
    """Resolve the original LeapGestRecog root regardless of how the dataset folder is nested."""

    if data_dir is None:
        data_dir = RAW_DATASET_DIR

    data_dir = data_dir.resolve()
    nested_root = data_dir / "leapGestRecog"
    if nested_root.exists():
        return nested_root

    return data_dir


def iter_raw_samples(raw_root: Path) -> Iterator[RawSample]:
    for subject_dir in sorted(raw_root.iterdir()):
        if not subject_dir.is_dir():
            continue

        subject_id = subject_dir.name
        for class_dir in sorted(subject_dir.iterdir()):
            if not class_dir.is_dir():
                continue

            label = class_dir.name
            if label not in EXPECTED_GESTURE_LABELS:
                LOGGER.warning("Skipping unexpected label directory: %s", class_dir)
                continue
            for image_path in sorted(class_dir.iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                    yield RawSample(
                        subject_id=subject_id,
                        label=label,
                        filename=image_path.name,
                        image_path=image_path,
                    )


def load_bgr_image(image_path: Path) -> cv2.Mat:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("unable_to_read_image")
    return image


def extract_sample(sample: RawSample, hands_model) -> tuple[dict[str, str | float] | None, dict[str, str] | None]:
    try:
        bgr_image = load_bgr_image(sample.image_path)
    except ValueError as exc:
        return None, {
            "subject_id": sample.subject_id,
            "label": sample.label,
            "filename": sample.filename,
            "reason": str(exc),
        }

    try:
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        results = hands_model.process(rgb_image)
    except Exception as exc:  # MediaPipe failures should not abort a long batch.
        LOGGER.warning("MediaPipe failed for %s: %s", sample.image_path, exc)
        return None, {
            "subject_id": sample.subject_id,
            "label": sample.label,
            "filename": sample.filename,
            "reason": f"mediapipe_error:{type(exc).__name__}",
        }
    landmarks = extract_normalized_landmarks(results)

    if landmarks is None:
        reason = "no_hand_detected"
        if results.multi_hand_landmarks:
            reason = "degenerate_detection"
        return None, {
            "subject_id": sample.subject_id,
            "label": sample.label,
            "filename": sample.filename,
            "reason": reason,
        }

    feature_row: dict[str, str | float] = {
        "subject_id": sample.subject_id,
        "label": sample.label,
        "filename": sample.filename,
    }
    feature_row.update({column: float(value) for column, value in zip(LANDMARK_FEATURE_COLUMNS, landmarks, strict=True)})
    return feature_row, None


def write_csv(path: Path, rows: Sequence[dict[str, str | float]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def class_distribution(df: pd.DataFrame, labels: Sequence[str]) -> tuple[dict[str, int], dict[str, float], list[str]]:
    counts = df["label"].astype(str).value_counts().reindex(labels, fill_value=0)
    total = int(len(df))
    percentages = {label: round((count / total) * 100.0, 2) if total else 0.0 for label, count in counts.items()}
    missing = [label for label, count in counts.items() if int(count) == 0]
    return counts.astype(int).to_dict(), percentages, missing


def validate_label_coverage(df: pd.DataFrame, labels: Sequence[str], context: str) -> None:
    missing = [label for label in labels if label not in set(df["label"].astype(str))]
    if missing:
        raise ValueError(f"{context} is missing labels: {', '.join(missing)}")


def validate_split_feasibility(df: pd.DataFrame, labels: Sequence[str], holdout_ratio: float) -> None:
    """Fail early when validation and test cannot both receive each class."""
    counts = df["label"].astype(str).value_counts()
    # The first split must put at least two examples of every class in the
    # combined validation/test holdout so its second stratified split can give
    # one to each final split.
    minimum_per_class = max(3, math.ceil(2 / holdout_ratio))
    insufficient = {
        label: int(counts.get(label, 0))
        for label in labels
        if counts.get(label, 0) < minimum_per_class
    }
    if insufficient:
        raise ValueError(
            f"Each class needs at least {minimum_per_class} successful detections for train/val/test; "
            f"insufficient classes: {insufficient}"
        )


def print_distribution(summary: SplitSummary) -> None:
    print(f"\n{summary.label.upper()}")
    print(f"Samples: {summary.row_count}")
    print("Class counts:")
    for label, count in summary.class_counts.items():
        print(f"  {label}: {count}")
    print("Class percentages:")
    for label, percentage in summary.class_percentages.items():
        print(f"  {label}: {percentage:.2f}%")
    print(f"Missing classes: {summary.missing_classes or 'none'}")


def summarize_split(label: str, df: pd.DataFrame, labels: Sequence[str]) -> SplitSummary:
    counts, percentages, missing = class_distribution(df, labels)
    return SplitSummary(
        label=label,
        row_count=int(len(df)),
        class_counts=counts,
        class_percentages=percentages,
        missing_classes=missing,
    )


def validate_split_coverage(split_frames: dict[str, pd.DataFrame], labels: Sequence[str]) -> None:
    missing_by_split: dict[str, list[str]] = {}
    for split_name, frame in split_frames.items():
        missing = [label for label in labels if label not in set(frame["label"].astype(str))]
        missing_by_split[split_name] = missing

    print("\nSplit validation")
    for split_name, missing in missing_by_split.items():
        print(f"  {split_name}: {missing or 'all classes present'}")

    offenders = {split: missing for split, missing in missing_by_split.items() if missing}
    if offenders:
        raise ValueError(f"Invalid stratified split. Missing classes detected: {offenders}")


def write_split_summary(split_frames: dict[str, pd.DataFrame], labels: Sequence[str], path: Path) -> None:
    """Persist the printed split validation in a compact, auditable CSV."""
    rows: list[dict[str, str | int | float | bool]] = []
    for split_name, frame in split_frames.items():
        counts, percentages, missing = class_distribution(frame, labels)
        for label in labels:
            rows.append({
                "split": split_name,
                "label": label,
                "sample_count": counts[label],
                "percentage": percentages[label],
                "is_missing": label in missing,
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def stratified_split(clean_df: pd.DataFrame, train_ratio: float, val_ratio: float, test_ratio: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not clean_df.shape[0]:
        raise ValueError("Cannot split an empty clean landmark dataset")

    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    temp_ratio = val_ratio + test_ratio
    try:
        train_df, temp_df = train_test_split(
            clean_df,
            test_size=temp_ratio,
            stratify=clean_df["label"],
            random_state=seed,
        )
        val_df, test_df = train_test_split(
            temp_df,
            test_size=test_ratio / temp_ratio,
            stratify=temp_df["label"],
            random_state=seed,
        )
    except ValueError as exc:
        raise ValueError(f"Unable to create a stratified split: {exc}") from exc

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def process_dataset(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    min_detection_confidence: float = 0.3,
    limit: int | None = None,
) -> PreprocessingArtifacts:
    if min(train_ratio, val_ratio, test_ratio) <= 0 or abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio, val_ratio, and test_ratio must be positive and sum to 1.0")

    raw_root = resolve_raw_dataset_root(data_dir)
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw LeapGestRecog dataset not found: {raw_root}")

    if output_dir is None:
        output_dir = LANDMARKS_TRAIN_CSV.parent
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = list(iter_raw_samples(raw_root))
    if limit is not None:
        samples = samples[:limit]

    if not samples:
        raise ValueError(f"No image files found under {raw_root}")

    LOGGER.info("Processing %s images from %s", len(samples), raw_root)

    clean_rows: list[dict[str, str | float]] = []
    failed_rows: list[dict[str, str]] = []

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=min_detection_confidence,
    ) as hands_model:
        for sample in tqdm(samples, desc="Extracting landmarks", unit="image"):
            clean_row, failed_row = extract_sample(sample, hands_model)
            if clean_row is not None:
                clean_rows.append(clean_row)
            elif failed_row is not None:
                failed_rows.append(failed_row)

    clean_df = pd.DataFrame(clean_rows, columns=["subject_id", "label", "filename", *LANDMARK_FEATURE_COLUMNS])
    failed_df = pd.DataFrame(failed_rows, columns=["subject_id", "label", "filename", "reason"])

    if clean_df.empty:
        raise ValueError("MediaPipe produced no successful landmark detections")

    validate_label_coverage(clean_df, EXPECTED_GESTURE_LABELS, "clean_landmarks.csv")
    validate_split_feasibility(clean_df, EXPECTED_GESTURE_LABELS, val_ratio + test_ratio)

    clean_path = output_dir / CLEAN_LANDMARKS_CSV.name
    failed_path = output_dir / FAILED_DETECTIONS_CSV.name
    clean_df.to_csv(clean_path, index=False)
    failed_df.to_csv(failed_path, index=False)

    train_df, val_df, test_df = stratified_split(clean_df, train_ratio, val_ratio, test_ratio, seed)
    split_frames = {"train": train_df, "val": val_df, "test": test_df}
    validate_split_coverage(split_frames, EXPECTED_GESTURE_LABELS)

    train_path = output_dir / LANDMARKS_TRAIN_CSV.name
    val_path = output_dir / LANDMARKS_VAL_CSV.name
    test_path = output_dir / LANDMARKS_TEST_CSV.name

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    summary_path = output_dir / SPLIT_SUMMARY_CSV.name
    write_split_summary(split_frames, EXPECTED_GESTURE_LABELS, summary_path)

    print(f"\nClean landmark dataset: {len(clean_df)} rows -> {clean_path}")
    print(f"Failed detections: {len(failed_df)} rows -> {failed_path}")

    for split_name, frame in split_frames.items():
        summary = summarize_split(split_name, frame, EXPECTED_GESTURE_LABELS)
        print_distribution(summary)

    return PreprocessingArtifacts(
        clean_csv=clean_path,
        failed_csv=failed_path,
        train_csv=train_path,
        val_csv=val_path,
        test_csv=test_path,
        clean_count=int(len(clean_df)),
        failed_count=int(len(failed_df)),
        split_summary_csv=summary_path,
    )
