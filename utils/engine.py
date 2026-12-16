"""
Training & validation engine.

Provides ``train_one_epoch``, ``validate``, and ``EarlyStopping``.
"""

import time
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: Optional[float] = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class AverageMeter:
    """Tracks running mean of a value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self):
        return self.sum / self.count if self.count > 0 else 0.0


# ─────────────────────── train one epoch ────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int = 20,
) -> Dict[str, float]:
    """
    Run one training epoch.

    Returns
    -------
    dict
        ``{"loss": …, "accuracy": …, "time": …}``
    """
    model.train()
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    start = time.time()

    pbar = tqdm(loader, desc=f"  Train Epoch {epoch}", leave=False,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        bs = labels.size(0)
        loss_meter.update(loss.item(), bs)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += bs

        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}",
                         acc=f"{100.0 * correct / total:.1f}%")

    elapsed = time.time() - start
    return {
        "loss": loss_meter.avg,
        "accuracy": correct / total,
        "time": elapsed,
    }


# ─────────────────────── validation ─────────────────────────────

@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
) -> Dict[str, float]:
    """
    Evaluate on the validation (or test) set.

    Returns
    -------
    dict
        ``{"loss": …, "accuracy": …, "time": …}``
    """
    model.eval()
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    start = time.time()

    pbar = tqdm(loader, desc=f"  Valid Epoch {epoch}", leave=False,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for images, labels in pbar:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, labels)

        bs = labels.size(0)
        loss_meter.update(loss.item(), bs)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += bs

        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}",
                         acc=f"{100.0 * correct / total:.1f}%")

    elapsed = time.time() - start
    return {
        "loss": loss_meter.avg,
        "accuracy": correct / total,
        "time": elapsed,
    }

