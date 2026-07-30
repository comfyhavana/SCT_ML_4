from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn


class GestureMLP(nn.Module):
    def __init__(self, input_dim: int = 63, hidden_dims: tuple[int, int, int] = (128, 64, 32), num_classes: int = 10, dropout: float = 0.3):
        super().__init__()

        self.features = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.BatchNorm1d(hidden_dims[2]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(hidden_dims[2], num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def infer_num_classes(csv_path: Path) -> int:
    df = pd.read_csv(csv_path)
    labels = df["label"].astype(str).unique()
    return len(labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Define a PyTorch MLP for gesture classification")
    parser.add_argument("--train-csv", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "landmarks" / "landmarks_train.csv")
    args = parser.parse_args()

    num_classes = infer_num_classes(args.train_csv)
    model = GestureMLP(input_dim=63, num_classes=num_classes)
    print(f"Inferred num_classes: {num_classes}")
    print(model)
