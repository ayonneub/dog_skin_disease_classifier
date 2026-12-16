"""
Ensemble of CNNs for dog skin disease classification.

Steps
-----
1. Pool the train and valid images and split them into K folds with
   StratifiedGroupKFold. All augmented copies of one original photo are kept
   in the same fold, so no photo is in both the training and holdout part.
2. For every backbone and every fold, train in two phases
   (classifier head only, then the full network) and save:
     - out-of-fold (OOF) probabilities for the holdout images
     - probabilities for the test images
3. Combine the six models with
     - soft voting  (average of the probabilities)
     - stacking     (logistic regression trained on the OOF probabilities)
4. Write metrics, classification reports and plots to <out_dir>/evaluation/.

A fold that already has its .npy files is skipped, so a stopped run can be
restarted with the same command.

Usage
-----
    python ensemble.py --gpu 0 --drop-test-overlap      # full run
    python ensemble.py --gpu 0 --smoke-test             # quick check
    python ensemble.py --eval-only                      # only redo evaluation
"""

import argparse
import json
import os
import random
import re
import sys
import time

# Hide tqdm progress bars so log files stay readable
os.environ.setdefault("TQDM_DISABLE", "1")

import matplotlib
matplotlib.use("Agg")  # save plots to file, no screen needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_val_score
from sklearn.preprocessing import label_binarize
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, transforms

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from configs.config import DATASET_ROOT
from utils.engine import EarlyStopping, train_one_epoch, validate
from utils.model import build_model, freeze_backbone, unfreeze_all


ALL_MODELS = [
    "convnext_tiny",
    "efficientnet_b0",
    "efficientnet_b2",
    "mobilenet_v3",
    "resnet34",
    "resnet50",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =============================================================================
# Settings
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="K-fold CNN ensemble (soft voting + stacking)")

    # Paths
    parser.add_argument("--data-dir", default=DATASET_ROOT,
                        help="folder with train/, valid/ and test/ sub-folders")
    parser.add_argument("--out-dir", default="outputs_kfold_grouped",
                        help="folder for checkpoints, predictions and plots")

    # Models and hardware
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index to use")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)

    # Cross-validation
    parser.add_argument("--n-splits", type=int, default=10, help="number of folds")
    parser.add_argument("--seed", type=int, default=42)

    # Training
    parser.add_argument("--phase1-epochs", type=int, default=10)
    parser.add_argument("--phase1-lr", type=float, default=1e-3)
    parser.add_argument("--phase2-epochs", type=int, default=30)
    parser.add_argument("--phase2-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)

    # Stacking
    parser.add_argument("--meta-C", type=float, default=1.0,
                        help="regularisation strength of the logistic regression")

    # Run modes
    parser.add_argument("--eval-only", action="store_true",
                        help="skip training and only rebuild the ensemble and plots")
    parser.add_argument("--drop-test-overlap", action="store_true",
                        help="remove test images whose original photo is also in train/valid")
    parser.add_argument("--smoke-test", action="store_true",
                        help="quick check: 1 epoch per phase, 2 folds, mobilenet_v3 only")

    args = parser.parse_args()

    if args.smoke_test:
        args.phase1_epochs = 1
        args.phase2_epochs = 1
        args.n_splits = 2
        args.models = ["mobilenet_v3"]
        args.out_dir = "outputs_kfold_grouped_test"

    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log(message=""):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


# =============================================================================
# Data
# =============================================================================

def get_photo_id(image_path):
    """
    Return the id of the original photo an image was made from.

    Roboflow saves augmented copies as "<photo>_jpg.rf.<hash>.jpg", so
    ".../fungal infection/fungal_14_jpg.rf.512fa8.jpg" -> "fungal infection/fungal_14".
    """
    class_name = os.path.basename(os.path.dirname(image_path))
    file_name = os.path.basename(image_path)
    photo_name = re.split(r"_(?:jpg|jpeg|png)\.rf\.", file_name, flags=re.IGNORECASE)[0]
    return f"{class_name}/{photo_name}"


def get_transforms():
    eval_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, eval_transform


def load_data(args):
    train_transform, eval_transform = get_transforms()

    train_dir = os.path.join(args.data_dir, "train")
    valid_dir = os.path.join(args.data_dir, "valid")
    test_dir = os.path.join(args.data_dir, "test")

    train_set = datasets.ImageFolder(train_dir, transform=eval_transform)
    valid_set = datasets.ImageFolder(valid_dir, transform=eval_transform)
    test_set = datasets.ImageFolder(test_dir, transform=eval_transform)

    if not (train_set.classes == valid_set.classes == test_set.classes):
        raise ValueError("train, valid and test have different class folders")

    # Train + valid are pooled for cross-validation.
    # The same images are loaded twice: with augmentation for training,
    # and without augmentation for predicting the holdout fold.
    pool_train = ConcatDataset([
        datasets.ImageFolder(train_dir, transform=train_transform),
        datasets.ImageFolder(valid_dir, transform=train_transform),
    ])
    pool_eval = ConcatDataset([train_set, valid_set])

    pool_samples = train_set.samples + valid_set.samples
    labels = np.array(train_set.targets + valid_set.targets)
    groups = np.array([get_photo_id(path) for path, _ in pool_samples])

    log(f"Classes: {train_set.classes}")
    log(f"Train: {len(train_set)}, Valid: {len(valid_set)}, "
        f"Pool: {len(labels)} images from {len(set(groups))} original photos, "
        f"Test: {len(test_set)}")

    # Find test images whose original photo is also in train/valid
    pool_photos = set(groups)
    overlap = []
    for index, (path, _) in enumerate(test_set.samples):
        if get_photo_id(path) in pool_photos:
            overlap.append(index)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "test_overlap.txt"), "w") as f:
        for index in overlap:
            f.write(test_set.samples[index][0] + "\n")

    log(f"Test images whose original photo is also in train/valid: {len(overlap)}")
    for index in overlap:
        log(f"    overlap: {test_set.samples[index][0]}")

    test_indices = list(range(len(test_set)))
    if args.drop_test_overlap and overlap:
        test_indices = [i for i in test_indices if i not in overlap]
        log(f"--drop-test-overlap: evaluating on {len(test_indices)} test images")

    test_labels = np.array(test_set.targets)[test_indices]
    test_loader = DataLoader(
        Subset(test_set, test_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    return {
        "classes": train_set.classes,
        "pool_train": pool_train,
        "pool_eval": pool_eval,
        "labels": labels,
        "groups": groups,
        "test_labels": test_labels,
        "test_loader": test_loader,
    }


def make_folds(args, data):
    """Split the pool into folds; all copies of a photo stay in one fold."""
    labels = data["labels"]
    groups = data["groups"]

    splitter = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    folds = list(splitter.split(np.zeros(len(labels)), labels, groups))

    for k, (train_idx, holdout_idx) in enumerate(folds):
        shared_photos = set(groups[train_idx]) & set(groups[holdout_idx])
        if shared_photos:
            raise RuntimeError(f"Fold {k}: {len(shared_photos)} photos are in both train and holdout")

        class_counts = np.bincount(labels[holdout_idx], minlength=len(data["classes"]))
        n_photos = len(set(groups[holdout_idx]))
        log(f"Fold {k}: train={len(train_idx)} holdout={len(holdout_idx)} ({n_photos} photos) "
            f"holdout class counts={class_counts.tolist()}  leak-check OK")

    return folds


def make_fold_loaders(args, data, train_idx, holdout_idx):
    train_loader = DataLoader(
        Subset(data["pool_train"], train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    holdout_loader = DataLoader(
        Subset(data["pool_eval"], holdout_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return train_loader, holdout_loader


# =============================================================================
# Training
# =============================================================================

def train_one_fold(args, model_name, train_labels, num_classes,
                   train_loader, holdout_loader, checkpoint_path, device):
    """Two-phase training on one fold. Returns the best model and the epoch history."""

    # Class weights from this fold's training labels (rarer class -> bigger weight)
    counts = np.bincount(train_labels, minlength=num_classes)
    class_weights = counts.sum() / (num_classes * counts)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=True, dropout=0.3)
    model = model.to(device)

    best_loss = float("inf")
    history = []

    def run_epoch(epoch, phase, optimizer):
        nonlocal best_loss

        train_result = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, log_interval=20)
        holdout_result = validate(model, holdout_loader, criterion, device, epoch)
        lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "phase": phase,
            "lr": lr,
            "train_loss": train_result["loss"],
            "train_acc": train_result["accuracy"],
            "holdout_loss": holdout_result["loss"],
            "holdout_acc": holdout_result["accuracy"],
        })

        improved = holdout_result["loss"] < best_loss
        if improved:
            best_loss = holdout_result["loss"]
            torch.save(model.state_dict(), checkpoint_path)

        mark = "  *" if improved else ""
        log(f"    ep {epoch:3d} [P{phase}] lr {lr:.2e} | "
            f"train loss {train_result['loss']:.4f} acc {train_result['accuracy']:.4f} | "
            f"holdout loss {holdout_result['loss']:.4f} acc {holdout_result['accuracy']:.4f}{mark}")

        return holdout_result["loss"]

    # Phase 1: train only the classifier head
    freeze_backbone(model, model_name)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.phase1_lr)

    for epoch in range(1, args.phase1_epochs + 1):
        run_epoch(epoch, 1, optimizer)

    # Phase 2: fine-tune the whole network
    unfreeze_all(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.phase2_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.phase2_epochs, eta_min=1e-6)
    early_stopping = EarlyStopping(patience=args.patience, min_delta=1e-4)

    first_epoch = args.phase1_epochs + 1
    last_epoch = args.phase1_epochs + args.phase2_epochs
    for epoch in range(first_epoch, last_epoch + 1):
        holdout_loss = run_epoch(epoch, 2, optimizer)
        scheduler.step()
        if early_stopping(holdout_loss):
            log(f"    early stopping at epoch {epoch}")
            break

    # Return the weights with the lowest holdout loss
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return model, history


@torch.no_grad()
def predict_probabilities(model, loader, device):
    model.eval()
    all_probs = []
    for images, _ in loader:
        outputs = model(images.to(device, non_blocking=True))
        all_probs.append(torch.softmax(outputs, dim=1).cpu())
    return torch.cat(all_probs).numpy()


def run_kfold_for_model(args, data, folds, model_name, device):
    labels = data["labels"]
    test_labels = data["test_labels"]
    num_classes = len(data["classes"])

    model_dir = os.path.join(args.out_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)

    for k, (train_idx, holdout_idx) in enumerate(folds):
        oof_path = os.path.join(model_dir, f"fold{k}_oof.npy")
        test_path = os.path.join(model_dir, f"fold{k}_test.npy")

        if os.path.exists(oof_path) and os.path.exists(test_path):
            log(f"{model_name}: fold {k + 1}/{args.n_splits} already done, skipping")
            continue

        log(f"{model_name}: fold {k + 1}/{args.n_splits}")
        start = time.time()
        set_seed(args.seed + k)

        train_loader, holdout_loader = make_fold_loaders(args, data, train_idx, holdout_idx)
        checkpoint_path = os.path.join(model_dir, f"fold{k}_best.pth")

        model, history = train_one_fold(
            args, model_name, labels[train_idx], num_classes,
            train_loader, holdout_loader, checkpoint_path, device,
        )

        fold_oof = predict_probabilities(model, holdout_loader, device)
        fold_test = predict_probabilities(model, data["test_loader"], device)

        holdout_acc = (fold_oof.argmax(1) == labels[holdout_idx]).mean()
        test_acc = (fold_test.argmax(1) == test_labels).mean()
        minutes = (time.time() - start) / 60
        log(f"{model_name}: fold {k} holdout acc {holdout_acc:.4f} | test acc {test_acc:.4f} | {minutes:.1f} min")

        pd.DataFrame(history).to_csv(os.path.join(model_dir, f"fold{k}_history.csv"), index=False)
        np.save(oof_path, fold_oof)  # saved last: marks the fold as finished
        np.save(test_path, fold_test)

        del model
        torch.cuda.empty_cache()

    # Combine the folds: one OOF prediction per image, and the average test prediction
    oof = np.zeros((len(labels), num_classes))
    test_probs = []
    for k, (_, holdout_idx) in enumerate(folds):
        oof[holdout_idx] = np.load(os.path.join(model_dir, f"fold{k}_oof.npy"))
        test_probs.append(np.load(os.path.join(model_dir, f"fold{k}_test.npy")))
    test_probs = np.mean(test_probs, axis=0)

    if (oof.sum(axis=1) == 0).any():
        raise RuntimeError(f"{model_name}: some OOF rows were not filled")

    np.save(os.path.join(model_dir, "oof_probs.npy"), oof)
    np.save(os.path.join(model_dir, "test_probs.npy"), test_probs)

    oof_acc = (oof.argmax(1) == labels).mean()
    test_acc = (test_probs.argmax(1) == test_labels).mean()
    log(f"{model_name}: OOF acc {oof_acc:.4f} | test (fold-avg) acc {test_acc:.4f}")


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(y_true, probs, num_classes):
    y_pred = probs.argmax(1)
    probs_normalised = probs / probs.sum(axis=1, keepdims=True)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "log_loss": log_loss(y_true, probs_normalised, labels=list(range(num_classes))),
    }

    try:
        metrics["roc_auc_ovr_macro"] = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    except ValueError:
        metrics["roc_auc_ovr_macro"] = float("nan")

    return metrics


# =============================================================================
# Plots
# =============================================================================

def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(y_true, probs, classes, title, path):
    cm = confusion_matrix(y_true, probs.argmax(1), labels=range(len(classes)))
    row_totals = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_normalised = cm / row_totals

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    panels = [
        (axes[0], cm, "d", "Counts"),
        (axes[1], cm_normalised, ".2f", "Row-normalised (recall)"),
    ]
    for ax, matrix, fmt, subtitle in panels:
        sns.heatmap(matrix, annot=True, fmt=fmt, cmap="Blues", cbar=False, square=True,
                    xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(subtitle)
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle(title)
    save_figure(fig, path)


def plot_roc_curves(y_true, probs, classes, title, path):
    y_onehot = label_binarize(y_true, classes=range(len(classes)))

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, class_name in enumerate(classes):
        if y_onehot[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_onehot[:, i], probs[:, i])
        ax.plot(fpr, tpr, lw=2, label=f"{class_name} (AUC={auc(fpr, tpr):.3f})")

    fpr, tpr, _ = roc_curve(y_onehot.ravel(), probs.ravel())
    ax.plot(fpr, tpr, "k--", lw=1.5, label=f"micro-avg (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":")

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    save_figure(fig, path)


def plot_roc_all_models(y_true, probs_by_model, num_classes, path):
    y_onehot = label_binarize(y_true, classes=range(num_classes))

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, probs in probs_by_model.items():
        fpr, tpr, _ = roc_curve(y_onehot.ravel(), probs.ravel())
        line_width = 2.5 if name in ("soft_voting", "stacking") else 1.2
        ax.plot(fpr, tpr, lw=line_width, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":")

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Test ROC (micro-average): all models")
    ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, path)


def plot_model_comparison(metrics_table, path):
    metric_names = ["accuracy", "f1_macro", "balanced_acc", "roc_auc_ovr_macro"]
    long_table = metrics_table.reset_index().melt(
        id_vars=["model", "split"], value_vars=metric_names, var_name="metric",
    )

    grid = sns.catplot(data=long_table, x="model", y="value", hue="split", col="metric",
                       kind="bar", col_wrap=2, height=4, aspect=1.6, sharey=False)

    for ax in grid.axes.flat:
        ax.tick_params(axis="x", rotation=35)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=1)
        heights = [bar.get_height() for bar in ax.patches if bar.get_height() > 0]
        lowest = min(heights) if heights else 0
        ax.set_ylim(max(0, lowest - 0.05), 1.0)

    grid.figure.suptitle("Model comparison (OOF vs test)", y=1.02)
    grid.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(grid.figure)


def plot_fold_accuracy(args, folds, labels, test_labels, models, path):
    rows = []
    for model_name in models:
        for k, (_, holdout_idx) in enumerate(folds):
            fold_oof = np.load(os.path.join(args.out_dir, model_name, f"fold{k}_oof.npy"))
            fold_test = np.load(os.path.join(args.out_dir, model_name, f"fold{k}_test.npy"))
            holdout_acc = (fold_oof.argmax(1) == labels[holdout_idx]).mean()
            test_acc = (fold_test.argmax(1) == test_labels).mean()
            rows.append({"model": model_name, "fold": k, "split": "holdout", "acc": holdout_acc})
            rows.append({"model": model_name, "fold": k, "split": "test", "acc": test_acc})

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(os.path.dirname(path), "per_fold_accuracy.csv"), index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=table, x="model", y="acc", hue="split", ax=ax)
    sns.stripplot(data=table, x="model", y="acc", hue="split", dodge=True,
                  palette="dark:k", size=3, legend=False, ax=ax)
    ax.set_title(f"Per-fold accuracy across {args.n_splits} folds")
    ax.set_ylabel("accuracy")
    ax.tick_params(axis="x", rotation=30)
    save_figure(fig, path)


def plot_training_curves(args, model_name, path):
    histories = []
    for k in range(args.n_splits):
        history_file = os.path.join(args.out_dir, model_name, f"fold{k}_history.csv")
        if os.path.exists(history_file):
            history = pd.read_csv(history_file)
            history["fold"] = k
            histories.append(history)
    if not histories:
        return
    history = pd.concat(histories)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in zip(axes, ["loss", "acc"]):
        # thin lines: one per fold
        for _, fold_history in history.groupby("fold"):
            ax.plot(fold_history["epoch"], fold_history[f"train_{metric}"], color="tab:blue", alpha=0.35, lw=1)
            ax.plot(fold_history["epoch"], fold_history[f"holdout_{metric}"], color="tab:orange", alpha=0.35, lw=1)

        # thick lines: mean over folds
        mean = history.groupby("epoch")[[f"train_{metric}", f"holdout_{metric}"]].mean()
        ax.plot(mean.index, mean[f"train_{metric}"], color="tab:blue", lw=2.5, label="train (mean)")
        ax.plot(mean.index, mean[f"holdout_{metric}"], color="tab:orange", lw=2.5, label="holdout (mean)")
        ax.axvline(args.phase1_epochs + 0.5, color="grey", ls="--", lw=1, label="unfreeze backbone")

        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.set_title(f"{model_name}: {metric} (thin = folds)")
        ax.legend()

    save_figure(fig, path)


def plot_correctness_correlation(oof_by_model, labels, path):
    """Low correlation between models = more diverse errors = more gain from the ensemble."""
    correct = {}
    for name, probs in oof_by_model.items():
        correct[name] = (probs.argmax(1) == labels).astype(float)
    correlation = pd.DataFrame(correct).corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="viridis", square=True, ax=ax)
    ax.set_title("OOF correctness correlation between models")
    save_figure(fig, path)


def plot_stacking_coefficients(meta_model, models, classes, path):
    n_classes = len(classes)
    n_models = len(models)

    # coef_ has shape (n_classes, n_models * n_classes)
    coef = meta_model.coef_.reshape(n_classes, n_models, n_classes)
    importance = np.abs(coef).sum(axis=(0, 2))
    importance = importance / importance.sum()

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 2.2]})

    axes[0].barh(models, importance, color="tab:green")
    axes[0].set_title("Stacker: relative |coef| per base model")
    axes[0].invert_yaxis()

    column_names = [f"{m}:{c[:10]}" for m in models for c in classes]
    sns.heatmap(meta_model.coef_, cmap="RdBu_r", center=0, ax=axes[1],
                yticklabels=classes, xticklabels=column_names, cbar_kws={"label": "coef"})
    axes[1].tick_params(axis="x", rotation=90, labelsize=6)
    axes[1].set_title("Stacker coefficients (rows = predicted class)")

    save_figure(fig, path)


# =============================================================================
# Ensemble and evaluation
# =============================================================================

def evaluate_and_ensemble(args, data, folds, models):
    labels = data["labels"]
    groups = data["groups"]
    test_labels = data["test_labels"]
    classes = data["classes"]
    num_classes = len(classes)

    eval_dir = os.path.join(args.out_dir, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    # Load each model's combined predictions
    oof_probs = {}
    test_probs = {}
    for model_name in models:
        oof_probs[model_name] = np.load(os.path.join(args.out_dir, model_name, "oof_probs.npy"))
        test_probs[model_name] = np.load(os.path.join(args.out_dir, model_name, "test_probs.npy"))

    # Base models plus the two ensembles
    all_oof = dict(oof_probs)
    all_test = dict(test_probs)

    # 1) Soft voting: average the probabilities of all models
    all_oof["soft_voting"] = np.mean([oof_probs[m] for m in models], axis=0)
    all_test["soft_voting"] = np.mean([test_probs[m] for m in models], axis=0)

    # 2) Stacking: logistic regression on the concatenated probabilities
    X_oof = np.hstack([oof_probs[m] for m in models])
    X_test = np.hstack([test_probs[m] for m in models])
    meta_model = LogisticRegression(C=args.meta_C, max_iter=2000)

    # The meta-model's own CV is grouped by photo as well
    meta_cv = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    cv_f1 = cross_val_score(meta_model, X_oof, labels, groups=groups, cv=meta_cv, scoring="f1_macro")
    log(f"Stacking CV macro-F1 on OOF: {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")

    all_oof["stacking"] = cross_val_predict(meta_model, X_oof, labels, groups=groups,
                                            cv=meta_cv, method="predict_proba")
    meta_model.fit(X_oof, labels)
    all_test["stacking"] = meta_model.predict_proba(X_test)

    # Metrics table
    rows = []
    for name in all_oof:
        rows.append({"model": name, "split": "oof", **compute_metrics(labels, all_oof[name], num_classes)})
        rows.append({"model": name, "split": "test", **compute_metrics(test_labels, all_test[name], num_classes)})
    metrics_table = pd.DataFrame(rows).set_index(["model", "split"])
    metrics_table.to_csv(os.path.join(eval_dir, "metrics_summary.csv"), float_format="%.4f")

    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.4f}".format):
        log("Metrics summary\n" + str(metrics_table))

    # Classification reports, confusion matrices and ROC curves
    report_dicts = {}
    with open(os.path.join(eval_dir, "classification_reports.txt"), "w") as f:
        for name, probs in all_test.items():
            y_pred = probs.argmax(1)
            report = classification_report(test_labels, y_pred, labels=range(num_classes),
                                           target_names=classes, digits=4)
            f.write(f"===== {name} (test) =====\n{report}\n")
            report_dicts[name] = classification_report(test_labels, y_pred, labels=range(num_classes),
                                                       target_names=classes, output_dict=True, zero_division=0)

            plot_confusion_matrix(test_labels, probs, classes, f"{name}: test confusion matrix",
                                  os.path.join(eval_dir, f"cm_test_{name}.png"))
            plot_roc_curves(test_labels, probs, classes, f"{name}: test ROC",
                            os.path.join(eval_dir, f"roc_test_{name}.png"))

        for name in ["soft_voting", "stacking"]:
            report = classification_report(labels, all_oof[name].argmax(1), labels=range(num_classes),
                                           target_names=classes, digits=4)
            f.write(f"===== {name} (OOF) =====\n{report}\n")
            plot_confusion_matrix(labels, all_oof[name], classes, f"{name}: OOF confusion matrix",
                                  os.path.join(eval_dir, f"cm_oof_{name}.png"))

    stacking_report = classification_report(test_labels, all_test["stacking"].argmax(1),
                                            labels=range(num_classes), target_names=classes, digits=4)
    log("Stacking test classification report\n" + stacking_report)

    # Summary plots
    plot_model_comparison(metrics_table, os.path.join(eval_dir, "model_comparison.png"))
    plot_roc_all_models(test_labels, all_test, num_classes, os.path.join(eval_dir, "roc_test_all_models.png"))
    plot_fold_accuracy(args, folds, labels, test_labels, models, os.path.join(eval_dir, "per_fold_accuracy.png"))
    plot_correctness_correlation(oof_probs, labels, os.path.join(eval_dir, "oof_correctness_correlation.png"))
    plot_stacking_coefficients(meta_model, models, classes, os.path.join(eval_dir, "stacking_coefficients.png"))
    for model_name in models:
        plot_training_curves(args, model_name, os.path.join(eval_dir, f"training_curves_{model_name}.png"))

    # Save ensemble predictions and all metrics
    np.save(os.path.join(eval_dir, "stacking_test_probs.npy"), all_test["stacking"])
    np.save(os.path.join(eval_dir, "soft_voting_test_probs.npy"), all_test["soft_voting"])

    metrics_by_key = {}
    for (model_name, split), values in metrics_table.to_dict("index").items():
        metrics_by_key[f"{model_name}/{split}"] = values

    summary = {
        "stacking_cv_f1_mean": cv_f1.mean(),
        "stacking_cv_f1_std": cv_f1.std(),
        "metrics": metrics_by_key,
        "test_classification_reports": report_dicts,
        "config": vars(args),
    }
    with open(os.path.join(eval_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    log(f"Evaluation outputs written to {eval_dir}/")


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    os.chdir(PROJECT_ROOT)  # relative output paths are inside the project folder
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        log(f"Device: {device} ({torch.cuda.get_device_name(device)})")
    else:
        device = torch.device("cpu")
        log("Device: cpu")

    log(f"Config: {json.dumps(vars(args))}")
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    data = load_data(args)
    folds = make_folds(args, data)

    start = time.time()
    if not args.eval_only:
        for model_name in args.models:
            run_kfold_for_model(args, data, folds, model_name, device)

    evaluate_and_ensemble(args, data, folds, args.models)

    hours = (time.time() - start) / 3600
    log(f"Done in {hours:.2f} h")


if __name__ == "__main__":
    main()
