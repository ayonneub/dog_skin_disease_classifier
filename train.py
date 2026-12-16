
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import TrainConfig, OUTPUT_DIR
from utils.dataset import create_dataloaders
from utils.model import (
    build_model,
    count_parameters,
    freeze_backbone,
    unfreeze_all,
)
from utils.engine import EarlyStopping, train_one_epoch, validate
from utils.evaluate import evaluate_model, plot_training_history

# Helpers

def set_seed(seed):
    """Make training reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
def save_checkpoint(model, optimizer, epoch, val_loss, path):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss": val_loss,
    }, path)

def parse_args():
    """Parse CLI flags and merge them into a TrainConfig."""
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Train Dog Skin Disease Classifier")

    parser.add_argument("--data_dir",       type=str,   default=cfg.data_dir)
    parser.add_argument("--output_dir",     type=str,   default=None)
    parser.add_argument("--model",          type=str,   default=cfg.model_name,
                        dest="model_name")
    parser.add_argument("--batch_size",     type=int,   default=cfg.batch_size)
    parser.add_argument("--image_size",     type=int,   default=cfg.image_size)
    parser.add_argument("--phase1_epochs",  type=int,   default=cfg.phase1_epochs)
    parser.add_argument("--phase2_epochs",  type=int,   default=cfg.phase2_epochs)
    parser.add_argument("--phase1_lr",      type=float, default=cfg.phase1_lr)
    parser.add_argument("--phase2_lr",      type=float, default=cfg.phase2_lr)
    parser.add_argument("--patience",       type=int,   default=cfg.patience)
    parser.add_argument("--dropout",        type=float, default=cfg.dropout)
    parser.add_argument("--weight_decay",   type=float, default=cfg.weight_decay)
    parser.add_argument("--num_workers",    type=int,   default=cfg.num_workers)
    parser.add_argument("--seed",           type=int,   default=cfg.seed)
    parser.add_argument("--device",         type=str,   default=cfg.device)
    parser.add_argument("--class_weight_strategy", type=str,
                        default=cfg.class_weight_strategy,
                        choices=["balanced", "none"])

    args = parser.parse_args()
    # Overwrite config fields from CLI
    for k, v in vars(args).items():
        if hasattr(cfg, k)and v is not None:
            setattr(cfg, k, v)
    if args.output_dir is None:
        cfg.output_dir= os.path.join(OUTPUT_DIR, cfg.model_name)
    return cfg


# Main

def main():
    cfg = parse_args()
    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print("\n Dog Skin Disease Classifier")
    print("   Device : %s" % str(device))
    if device.type == "cuda":
        print("   GPU    : %s" % torch.cuda.get_device_name(0))
    print("   Model  : %s" % cfg.model_name)

    # Data
    dataloaders_res = create_dataloaders(
        data_dir=cfg.data_dir,
        image_size=cfg.image_size,
        resize_size=cfg.resize_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        class_weight_strategy=cfg.class_weight_strategy,
    )
    train_loader, val_loader, test_loader, train_ds, class_weights = dataloaders_res

    class_names = train_ds.classes  # from ImageFolder

    # Model
    model = build_model(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        pretrained=cfg.pretrained,
        dropout=cfg.dropout,
    ).to(device)

    # Loss (with class weights)
    if cfg.class_weight_strategy == "balanced":
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    # Training history
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_model_path = os.path.join(cfg.output_dir, "best_model.pth")
    total_start = time.time()

    # PHASE 1 — Feature Extraction (frozen backbone)
    print("\n" + "=" * 60)
    print("  PHASE 1: Feature Extraction (backbone frozen)")
    print("=" * 60)

    freeze_backbone(model, cfg.model_name)
    params = count_parameters(model)
    print("  Parameters -> total: {0:,}  trainable: {1:,}  frozen: {2:,}".format(
        params['total'], params['trainable'], params['frozen']
    ))

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.phase1_lr,
    )

    for epoch in range(1, cfg.phase1_epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            cfg.log_interval,
        )
        val_metrics = validate(model, val_loader, criterion, device, epoch)

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_acc"].append(val_metrics["accuracy"])

        print("  Epoch {0:>2}/{1}  |  Train Loss: {2:.4f}  Acc: {3:.4f}  |  Val Loss: {4:.4f}  Acc: {5:.4f}  |  Time: {6:.1f}s".format(
            epoch, cfg.phase1_epochs,
            train_metrics["loss"], train_metrics["accuracy"],
            val_metrics["loss"], val_metrics["accuracy"],
            train_metrics["time"]
        ))

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(model, optimizer, epoch, best_val_loss,
                            best_model_path)
            print("  * Best model saved (val_loss={0:.4f})".format(best_val_loss))

    # PHASE 2 — Full Fine-Tuning
    print("\n" + "=" * 60)
    print("  PHASE 2: Full Fine-Tuning (all layers unfrozen)")
    print("=" * 60)

    unfreeze_all(model)
    params = count_parameters(model)
    print("  Parameters -> total: {0:,}  trainable: {1:,}  frozen: {2:,}".format(
        params['total'], params['trainable'], params['frozen']
    ))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.phase2_lr,
        weight_decay=cfg.weight_decay,
    )

    if cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.phase2_epochs, eta_min=1e-6
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )

    early_stopping = EarlyStopping(patience=cfg.patience, min_delta=cfg.min_delta)

    for epoch in range(1, cfg.phase2_epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch + cfg.phase1_epochs, cfg.log_interval,
        )
        val_metrics = validate(
            model, val_loader, criterion, device, epoch + cfg.phase1_epochs
        )

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_acc"].append(val_metrics["accuracy"])

        print("  Epoch {0:>2}/{1}  |  Train Loss: {2:.4f}  Acc: {3:.4f}  |  Val Loss: {4:.4f}  Acc: {5:.4f}  |  LR: {6:.2e}  |  Time: {7:.1f}s".format(
            epoch, cfg.phase2_epochs,
            train_metrics["loss"], train_metrics["accuracy"],
            val_metrics["loss"], val_metrics["accuracy"],
            current_lr,
            train_metrics["time"]
        ))

        # Scheduler step
        if cfg.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_metrics["loss"])

        # Save best
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(model, optimizer, epoch + cfg.phase1_epochs,
                            best_val_loss, best_model_path)
            print("  * Best model saved (val_loss={0:.4f})".format(best_val_loss))

        # Early stopping check
        if early_stopping(val_metrics["loss"]):
            print("\n  ! Early stopping triggered after epoch {0}  (no improvement for {1} epochs)".format(
                epoch + cfg.phase1_epochs, cfg.patience
            ))
            break

    total_time = time.time() - total_start
    print("\n  Total training time: {0:.1f} minutes".format(total_time / 60.0))

    # Save training history
    plot_training_history(
        history,
        os.path.join(cfg.output_dir, "training_curves.png"),
    )
    with open(os.path.join(cfg.output_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # VALIDATION — final evaluation on validation set
    print("\n" + "=" * 60)
    print("  VALIDATION SET — Final Evaluation")
    print("=" * 60)

    # Reload best checkpoint (compatible across PyTorch versions)
    try:
        ckpt = torch.load(best_model_path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(best_model_path, map_location=device)

    model.load_state_dict(ckpt["model_state_dict"])
    print("  Loaded best checkpoint from epoch {0} (val_loss={1:.4f})".format(
        ckpt["epoch"], ckpt["val_loss"]
    ))

    evaluate_model(model, val_loader, device, class_names,
                   cfg.output_dir, split_name="validation")

    # TEST — evaluation on held-out test set
    print("\n" + "=" * 60)
    print("  TEST SET — Final Evaluation")
    print("=" * 60)

    test_metrics = evaluate_model(
        model, test_loader, device, class_names,
        cfg.output_dir, split_name="test",
    )

    # Save final summary
    summary = {
        "model": cfg.model_name,
        "best_val_loss": best_val_loss,
        "test_metrics": test_metrics,
        "total_training_time_min": total_time / 60.0,
        "config": dict([(k, str(v)) for k, v in vars(cfg).items()]),
    }
    summary_path = os.path.join(cfg.output_dir, "experiment_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("     Training complete!")
    print("     Best model    -> %s" % best_model_path)
    print("     Outputs       -> %s/" % cfg.output_dir)
    print("     Test Accuracy -> {0:.4f}".format(test_metrics["accuracy"]))
    print("     Test F1       -> {0:.4f}".format(test_metrics["f1_macro"]))
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
