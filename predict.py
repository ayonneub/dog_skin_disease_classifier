#!/usr/bin/env python3
"""
predict.py — Run inference on one or more images.

Usage
-----
    python predict.py --image /path/to/dog_photo.jpg
    python predict.py --image_dir /path/to/folder/
    python predict.py --image photo.jpg --model resnet50 --checkpoint outputs/best_model.pth
"""

import argparse
import os
import sys
from typing import List

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import TrainConfig
from utils.dataset import get_eval_transforms
from utils.model import build_model


def predict_single(
    model: torch.nn.Module,
    image_path: str,
    transform,
    device: torch.device,
    class_names: List[str],
) -> dict:
    """Run prediction on a single image and return results."""
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze()

    pred_idx = probs.argmax().item()
    return {
        "file": os.path.basename(image_path),
        "prediction": class_names[pred_idx],
        "confidence": probs[pred_idx].item(),
        "probabilities": {
            name: round(probs[i].item(), 4) for i, name in enumerate(class_names)
        },
    }


def main() -> None:
    cfg = TrainConfig()
    parser = argparse.ArgumentParser(description="Predict dog skin condition")
    parser.add_argument("--image",      type=str, default=None,
                        help="Path to a single image")
    parser.add_argument("--image_dir",  type=str, default=None,
                        help="Path to a directory of images")
    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join(cfg.output_dir, "best_model.pth"))
    parser.add_argument("--model",      type=str, default=cfg.model_name,
                        dest="model_name")
    parser.add_argument("--device",     type=str, default=cfg.device)
    args = parser.parse_args()

    if not args.image and not args.image_dir:
        parser.error("Provide --image or --image_dir")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load model
    model = build_model(
        model_name=args.model_name,
        num_classes=cfg.num_classes,
        pretrained=False,
        dropout=cfg.dropout,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    transform = get_eval_transforms(cfg.image_size, cfg.resize_size)
    class_names = cfg.class_names

    # Collect image paths
    image_paths = []
    if args.image:
        image_paths.append(args.image)
    if args.image_dir:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
        for fname in sorted(os.listdir(args.image_dir)):
            if os.path.splitext(fname)[1].lower() in exts:
                image_paths.append(os.path.join(args.image_dir, fname))

    print(f"\n🐕 Dog Skin Disease — Prediction ({len(image_paths)} images)")
    print(f"   Model: {args.model_name}  |  Device: {device}\n")

    for path in image_paths:
        result = predict_single(model, path, transform, device, class_names)
        print(f"  📷 {result['file']}")
        print(f"     → {result['prediction']}  "
              f"(confidence: {result['confidence']:.1%})")
        for name, prob in result["probabilities"].items():
            bar = "█" * int(prob * 30)
            print(f"       {name:>30s}: {prob:.4f} {bar}")
        print()


if __name__ == "__main__":
    main()

