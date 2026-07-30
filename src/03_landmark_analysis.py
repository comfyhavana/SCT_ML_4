from __future__ import annotations

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def detect_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [col for col in df.columns if col.startswith("lm_")]
    zero_vector_mask = (df[feature_cols].apply(lambda row: np.allclose(np.array(row, dtype=float), 0.0), axis=1))
    nan_mask = df[feature_cols].isna().any(axis=1)
    invalid_mask = zero_vector_mask | nan_mask
    return df.loc[invalid_mask].copy()


def analyze_landmarks(csv_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    feature_cols = [col for col in df.columns if col.startswith("lm_")]
    class_counts = df["label"].value_counts(dropna=False)
    class_percentages = (class_counts / len(df) * 100).round(2)

    failed_detection_count = int((df[feature_cols].isna().any(axis=1) | (df[feature_cols].apply(lambda row: np.allclose(np.array(row, dtype=float), 0.0), axis=1))).sum())
    failed_detection_pct = round((failed_detection_count / len(df) * 100) if len(df) else 0.0, 2)

    invalid_df = detect_invalid_rows(df)

    mean_by_dim = df[feature_cols].mean(axis=0)
    std_by_dim = df[feature_cols].std(axis=0, ddof=0)

    print("Failed hand detections:")
    print(f"  count: {failed_detection_count}")
    print(f"  percentage: {failed_detection_pct}%")

    print("\nClass distribution:")
    print(class_counts)
    print(class_percentages)

    print("\nNaN/zero-vector rows:")
    print(invalid_df[["label", "subject_id"] + feature_cols[:5]].head().to_string(index=False))
    print(f"  total invalid rows: {len(invalid_df)}")

    print("\nMean/std per landmark dimension:")
    print(pd.DataFrame({"mean": mean_by_dim, "std": std_by_dim}).head(10).to_string())

    class_counts.plot(kind="bar", figsize=(10, 5), color="steelblue")
    plt.title("Gesture class distribution")
    plt.xlabel("Gesture label")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close()

    invalid_df.to_csv(output_dir / "invalid_landmark_rows.csv", index=False)

    summary = pd.DataFrame({
        "count": class_counts,
        "percentage": class_percentages,
    })
    summary.to_csv(output_dir / "class_distribution_summary.csv")

    stats = pd.DataFrame({"mean": mean_by_dim, "std": std_by_dim})
    stats.to_csv(output_dir / "landmark_stats.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze landmark CSV and save summaries")
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "landmarks" / "landmarks_train.csv")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "analysis")
    args = parser.parse_args()

    analyze_landmarks(args.csv, args.output_dir)
