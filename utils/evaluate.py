"""
Evaluation & visualisation utilities.

* Full classification report (precision / recall / F1)
* Confusion matrix heatmap
* Per-class accuracy bar chart
* Training history curves
"""

import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm


# collect predictions 

@torch.no_grad()
def get_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on a DataLoader and return ground-truth labels,
    predicted labels, and softmax probabilities.
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in tqdm(loader, desc="  Inference", leave=False):
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, preds = probs.max(1)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


# classification report 

def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> str:
    """Print and return a sklearn classification report."""
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )
    print("\n" + "=" * 60)
    print("  Classification Report")
    print("=" * 60)
    print(report)
    return report


# confusion matrix 

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str,
    title: str = "Confusion Matrix",
    normalize: bool = True,
) -> None:
    """Save a confusion-matrix heatmap to ``save_path``."""
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2%"
        title += " (Normalized)"
    else:
        fmt = "d"

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved → {save_path}")


# per-class accuracy 

def plot_per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str,
) -> None:
    """Bar chart of per-class accuracy."""
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(class_names, per_class_acc, color=sns.color_palette("Set2", len(class_names)))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Per-Class Accuracy", fontsize=14, fontweight="bold")
    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{acc:.1%}", ha="center", va="bottom", fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Per-class accuracy saved → {save_path}")


# training curves

def plot_training_history(
    history: Dict[str, List[float]],
    save_path: str,
) -> None:
    """
    Plot loss and accuracy curves.

    Parameters
    ----------
    history : dict
        Must contain keys: ``train_loss``, ``val_loss``,
        ``train_acc``, ``val_acc``.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    ax1.plot(epochs, history["train_loss"], "o-", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"],   "s-", label="Val Loss",   linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss", fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], "o-", label="Train Acc", linewidth=2)
    ax2.plot(epochs, history["val_acc"],   "s-", label="Val Acc",   linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Training & Validation Accuracy", fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Training curves saved → {save_path}")


# full evaluation pipeline

def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    output_dir: str,
    split_name: str = "test",
) -> Dict[str, float]:
    """
    End-to-end evaluation: classification report + confusion matrix +
    per-class accuracy chart.

    Returns a dict of summary metrics.
    """
    y_true, y_pred, y_probs = get_predictions(model, loader, device)

    report = print_classification_report(y_true, y_pred, class_names)

    # Save text report
    report_path = os.path.join(output_dir, f"{split_name}_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    # Plots
    plot_confusion_matrix(
        y_true, y_pred, class_names,
        os.path.join(output_dir, f"{split_name}_confusion_matrix.png"),
    )
    plot_confusion_matrix(
        y_true, y_pred, class_names,
        os.path.join(output_dir, f"{split_name}_confusion_matrix_counts.png"),
        normalize=False,
    )
    plot_per_class_accuracy(
        y_true, y_pred, class_names,
        os.path.join(output_dir, f"{split_name}_per_class_accuracy.png"),
    )

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
    }

    print(f"\n  Summary ({split_name}):")
    for k, v in metrics.items():
        print(f"    {k:>20s}: {v:.4f}")

    return metrics

