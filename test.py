#!/usr/bin/env python3
"""
test.py — Standalone test-set evaluation.

Loads a saved checkpoint and runs a full evaluation (classification
report, confusion matrix, per-class accuracy) on the test split.

Usage
-----
    python test.py                                           # defaults
    python test.py --checkpoint outputs/best_model.pth       # explicit path
    python test.py --model resnet50 --checkpoint outputs/best_model.pth
"""

import argparse
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import TrainConfig
from utils.dataset import create_dataloaders
from utils.model import build_model
from utils.evaluate import evaluate_model


def main() -> None:
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Test Dog Skin Disease Classifier")
    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join(cfg.output_dir, "best_model.pth"),
                        help="Path to model checkpoint (.pth)")
    parser.add_argument("--data_dir",   type=str, default=cfg.data_dir)
    parser.add_argument("--output_dir", type=str, default=cfg.output_dir)
    parser.add_argument("--model",      type=str, default=cfg.model_name,
                        dest="model_name")
    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--image_size", type=int, default=cfg.image_size)
    parser.add_argument("--num_workers", type=int, default=cfg.num_workers)
    parser.add_argument("--device",     type=str, default=cfg.device)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"\n🐕 Dog Skin Disease Classifier — Test Evaluation")
    print(f"   Device     : {device}")
    print(f"   Model      : {args.model_name}")
    print(f"   Checkpoint : {args.checkpoint}")

    # ── load data ──
    _, _, test_loader, train_ds, _ = create_dataloaders(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        class_weight_strategy="none",
    )
    class_names = train_ds.classes

    # ── load model ──
    model = build_model(
        model_name=args.model_name,
        num_classes=cfg.num_classes,
        pretrained=False,
        dropout=cfg.dropout,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"   Loaded checkpoint from epoch {ckpt['epoch']} "
          f"(val_loss={ckpt['val_loss']:.4f})\n")

    # ── evaluate ──
    os.makedirs(args.output_dir, exist_ok=True)
    metrics = evaluate_model(
        model, test_loader, device, class_names,
        args.output_dir, split_name="test",
    )

    print(f"\n{'='*60}")
    print(f"  ✅ Test evaluation complete!")
    print(f"     Test Accuracy : {metrics['accuracy']:.4f}")
    print(f"     Test F1 Macro : {metrics['f1_macro']:.4f}")
    print(f"     Outputs       : {args.output_dir}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

