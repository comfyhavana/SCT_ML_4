from __future__ import annotations

import pickle
from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

try:
    from src.config import (
        BATCH_SIZE,
        LANDMARKS_TEST_CSV,
        LANDMARKS_TRAIN_CSV,
        LANDMARKS_VAL_CSV,
        LANDMARK_FEATURE_COLUMNS,
        MODELS_DIR,
        LABEL_ENCODER_PATH,
        SCALER_PATH,
    )
except ImportError:  # pragma: no cover - fallback for direct execution
    from config import (  # type: ignore
        BATCH_SIZE,
        LANDMARKS_TEST_CSV,
        LANDMARKS_TRAIN_CSV,
        LANDMARKS_VAL_CSV,
        LANDMARK_FEATURE_COLUMNS,
        MODELS_DIR,
        LABEL_ENCODER_PATH,
        SCALER_PATH,
    )


class LandmarkDataset(Dataset):
    def __init__(self, csv_path: Path, label_encoder: LabelEncoder | None = None, scaler: StandardScaler | None = None):
        self.df = pd.read_csv(csv_path)
        self.feature_cols = list(LANDMARK_FEATURE_COLUMNS)
        self.label_col = "label"
        self.scaler = scaler

        missing_columns = set(self.feature_cols + [self.label_col]) - set(self.df.columns)
        if missing_columns:
            raise ValueError(f"{csv_path} is missing required columns: {sorted(missing_columns)}")

        self.features = self.df[self.feature_cols].astype(float).to_numpy(dtype=float)
        if self.scaler is not None:
            self.features = self.scaler.transform(self.features)

        if label_encoder is None:
            raise ValueError("label_encoder must be provided")
        self.label_encoder = label_encoder
        self.labels = self.label_encoder.transform(self.df[self.label_col].astype(str))

        self.features = torch.tensor(self.features, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def save_label_encoder(label_encoder: LabelEncoder, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(label_encoder, handle)


def save_scaler(scaler: StandardScaler, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(scaler, handle)


def load_label_encoder(path: Path) -> LabelEncoder:
    with path.open("rb") as handle:
        return pickle.load(handle)

def load_scaler(path: Path) -> StandardScaler:
    with path.open("rb") as handle:
        return pickle.load(handle)


def build_datasets() -> tuple[LandmarkDataset, LandmarkDataset, LandmarkDataset]:
    train_df = pd.read_csv(LANDMARKS_TRAIN_CSV)
    if train_df.empty:
        raise ValueError(f"Training CSV is empty: {LANDMARKS_TRAIN_CSV}")

    feature_cols = list(LANDMARK_FEATURE_COLUMNS)
    missing_columns = set(feature_cols + ["label"]) - set(train_df.columns)
    if missing_columns:
        raise ValueError(f"Training CSV is missing required columns: {sorted(missing_columns)}")
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols].to_numpy(dtype=float))

    encoder = LabelEncoder()
    encoder.fit(train_df["label"].astype(str))
    save_label_encoder(encoder, LABEL_ENCODER_PATH)
    save_scaler(scaler, SCALER_PATH)

    train_dataset = LandmarkDataset(LANDMARKS_TRAIN_CSV, label_encoder=encoder, scaler=scaler)
    val_dataset = LandmarkDataset(LANDMARKS_VAL_CSV, label_encoder=encoder, scaler=scaler)
    test_dataset = LandmarkDataset(LANDMARKS_TEST_CSV, label_encoder=encoder, scaler=scaler)
    return train_dataset, val_dataset, test_dataset


def get_dataloaders(batch_size: int = BATCH_SIZE) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_dataset, val_dataset, test_dataset = build_datasets()

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
