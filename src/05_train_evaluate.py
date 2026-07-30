from __future__ import annotations

import argparse
import importlib.util
import pickle
import random
import sys
from pathlib import Path
import json
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BATCH_SIZE,
    EVAL_DIR,
    HIDDEN_SIZES,
    INPUT_DIM,
    LEARNING_RATE,
    MODELS_DIR,
    OUTPUT_DIR,
)
from src.model_mlp import GestureMLP

spec = importlib.util.spec_from_file_location("dataset_module", Path(__file__).resolve().parent / "04_dataset.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
get_dataloaders = module.get_dataloaders
load_label_encoder = module.load_label_encoder


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    weights = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    return torch.tensor(weights, dtype=torch.float32)


def train(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: torch.device, num_epochs: int, lr: float) -> Tuple[Dict[str, List[float]], Dict[str, List[float]], Dict[str, List[float]], nn.Module]:
    criterion = nn.CrossEntropyLoss(weight=compute_class_weights(train_loader.dataset.labels.numpy()).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_f1": []
    }  
    best_state = None
    best_val_f1 = -1.0
    best_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    train_correct = 0

    for epoch in range(num_epochs):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )
            optimizer.step()
            train_loss_total += loss.item() * features.size(0)
            preds = outputs.argmax(dim=1)

            train_correct += (preds==labels).sum().item()

        train_loss = train_loss_total / len(train_loader.dataset)
        train_accuracy = train_correct / len(train_loader.dataset)

        model.eval()
        val_loss_total = 0.0
        all_preds = []
        all_true = []
        val_correct = 0
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                val_loss_total += loss.item() * features.size(0)
                preds = outputs.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_true.extend(labels.cpu().numpy())
                val_correct += (preds==labels.cpu().numpy()).sum().item()


        val_loss = val_loss_total / len(val_loader.dataset)
        val_accuracy = val_correct / len(val_loader.dataset)
        val_f1 = f1_score(all_true, all_preds, average="macro")
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)


        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            patience_counter += 1
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                MODELS_DIR/"best_loss_model.pth"
            )
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")
        if patience_counter >= 10:
            break

    if best_state is not None:
        torch.save(best_state, MODELS_DIR / "best_mlp.pth")

    return history, {"best_val_f1": best_val_f1, "best_epoch": best_epoch}, {"best_state": best_state}, model


def save_training_log(history: Dict[str, List[float]], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    df.to_csv(log_path, index=False)


def plot_curves(history: Dict[str, List[float]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4))
    plt.plot(history["train_loss"], label="train loss")
    plt.plot(history["val_loss"], label="val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(history["val_f1"], label="val macro F1")
    plt.xlabel("Epoch")
    plt.ylabel("Macro F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "f1_curve.png")
    plt.close()


def evaluate(model_path: Path, device: torch.device, test_loader: DataLoader, label_encoder, class_names: List[str]) -> None:
    model = GestureMLP(input_dim=INPUT_DIM, hidden_dims=HIDDEN_SIZES, num_classes=len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    all_true = []
    all_pred = []
    all_conf = []
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            labels = labels.to(device)
            outputs = model(features)
            probs = torch.softmax(outputs, dim=1)

            preds = probs.argmax(dim=1).cpu().numpy()
            conf = probs.max(dim=1).values.cpu().numpy()
            all_true.extend(labels.cpu().numpy())
            all_pred.extend(preds)
            all_conf.extend(conf)

    true_labels = label_encoder.inverse_transform(all_true)
    pred_labels = label_encoder.inverse_transform(all_pred)

    accuracy = accuracy_score(true_labels, pred_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(true_labels, pred_labels, average="macro", zero_division=0)
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(true_labels, pred_labels, average="weighted", zero_division=0)

    per_class_f1 = f1_score(true_labels, pred_labels, average=None, labels=class_names, zero_division=0)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with (EVAL_DIR / "classification_report.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"Accuracy: {accuracy:.4f}\n")
        handle.write(f"Macro Precision: {precision:.4f}\n")
        handle.write(f"Macro Recall: {recall:.4f}\n")
        handle.write(f"Macro F1: {f1:.4f}\n")
        handle.write(f"Weighted Precision: {weighted_precision:.4f}\n")
        handle.write(f"Weighted Recall: {weighted_recall:.4f}\n")
        handle.write(f"Weighted F1: {weighted_f1:.4f}\n")
        handle.write("\nPer-class F1:\n")
        for name, score in zip(class_names, per_class_f1):
            handle.write(f"{name}: {score:.4f}\n")

    report = classification_report(
        true_labels,
        pred_labels,
        labels=class_names,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report["summary"] = {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
    }
    with (EVAL_DIR / "classification_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    cm = confusion_matrix(true_labels, pred_labels, labels=class_names)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xticks(ticks=np.arange(len(class_names)), labels=class_names, rotation=45, ha="right")
    plt.yticks(ticks=np.arange(len(class_names)), labels=class_names)
    plt.colorbar()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "confusion_matrix.png")
    plt.close()

    misclassified_rows = []
    for idx, (true_label, pred_label, confidence) in enumerate(zip(true_labels, pred_labels, all_conf)):
        if true_label != pred_label:
            misclassified_rows.append({
                "subject_id": test_loader.dataset.df.iloc[idx]["subject_id"],
                "true_label": true_label,
                "predicted_label": pred_label,
                "confidence": float(confidence),
            })

    pd.DataFrame(misclassified_rows).to_csv(EVAL_DIR / "misclassified.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a gesture classification MLP")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
    label_encoder = load_label_encoder(MODELS_DIR / "label_encoder.pkl")
    class_names = list(label_encoder.classes_)

    if not args.evaluate_only:
        model = GestureMLP(input_dim=INPUT_DIM, hidden_dims=HIDDEN_SIZES, num_classes=len(class_names))
        model.to(device)
        history, metrics, _, _ = train(model, train_loader, val_loader, device, num_epochs=args.epochs, lr=LEARNING_RATE)
        save_training_log(history, MODELS_DIR / "training_log.csv")
        plot_curves(history, OUTPUT_DIR / "training_curves")
        print(f"Best validation macro F1: {metrics['best_val_f1']:.4f} at epoch {metrics['best_epoch']}")

    evaluate(MODELS_DIR / "best_mlp.pth", device, test_loader, label_encoder, class_names)


if __name__ == "__main__":
    main()

