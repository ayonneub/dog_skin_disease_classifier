"""
Data-loading utilities.

Uses ``torchvision.datasets.ImageFolder`` which expects the directory
layout that the Roboflow export already provides::

    dog_skin_disease/
    ├── train/
    │   ├── bacterial dermatosis/
    │   ├── fungal infection/
    │   ├── healthy/
    │   └── hypersensitivity dermatitis/
    ├── valid/
    └── test/
"""

import os
from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms


# transforms

def get_train_transforms(image_size: int = 224, resize_size: int = 256):
    """Augmentations applied at training time."""
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(
            brightness=0.25, contrast=0.25, saturation=0.2, hue=0.1
        ),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
    ])


def get_eval_transforms(image_size: int = 224, resize_size: int = 256):
    """Deterministic transforms for validation / test."""
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# datasets

def load_dataset(data_dir: str, split: str, image_size: int = 224,
                 resize_size: int = 256) -> datasets.ImageFolder:
    """
    Load one split (train / valid / test) as an ``ImageFolder``.

    Parameters
    ----------
    data_dir : str
        Root of the dog_skin_disease folder.
    split : str
        One of ``"train"``, ``"valid"``, ``"test"``.
    image_size : int
        Crop size fed to the model.
    resize_size : int
        Intermediate resize before cropping.
    """
    split_dir = os.path.join(data_dir, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    tfm = (get_train_transforms(image_size, resize_size) if split == "train"
           else get_eval_transforms(image_size, resize_size))

    dataset = datasets.ImageFolder(root=split_dir, transform=tfm)
    return dataset


#class weights

def compute_class_weights(dataset: datasets.ImageFolder) -> torch.Tensor:
    """
    Compute inverse-frequency weights so that minority classes receive
    a proportionally larger loss contribution.

    Returns a 1-D float tensor of length ``num_classes``.
    """
    targets = torch.tensor(dataset.targets, dtype=torch.long)
    class_counts = torch.bincount(targets).float()
    total = class_counts.sum()
    num_classes = len(class_counts)
    weights = total / (num_classes * class_counts)
    return weights


def compute_sample_weights(dataset: datasets.ImageFolder) -> torch.Tensor:
    """Per-sample weights for ``WeightedRandomSampler``."""
    class_weights = compute_class_weights(dataset)
    sample_weights = torch.tensor(
        [class_weights[t].item() for t in dataset.targets], dtype=torch.float32
    )
    return sample_weights


# data-loaders

def create_dataloaders(
    data_dir: str,
    image_size: int = 224,
    resize_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    class_weight_strategy: str = "balanced",
) -> Tuple[DataLoader, DataLoader, DataLoader, datasets.ImageFolder, torch.Tensor]:
    """
    Build DataLoaders for train, valid and test splits.

    Returns
    -------
    train_loader, val_loader, test_loader, train_dataset, class_weights
    """
    train_ds = load_dataset(data_dir, "train", image_size, resize_size)
    val_ds   = load_dataset(data_dir, "valid", image_size, resize_size)
    test_ds  = load_dataset(data_dir, "test",  image_size, resize_size)

    # Class weights (for the loss function)
    class_weights = compute_class_weights(train_ds)

    # Sampler (for oversampling the minority class during training)
    sampler = None
    shuffle = True
    if class_weight_strategy == "balanced":
        sample_weights = compute_sample_weights(train_ds)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False  # mutually exclusive with sampler

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # ── summary ──
    print(f"\n{'='*55}")
    print(f"  Dataset Summary")
    print(f"{'='*55}")
    print(f"  Classes ({len(train_ds.classes)}): {train_ds.classes}")
    print(f"  Train : {len(train_ds):>5}  |  Valid: {len(val_ds):>4}  |  Test: {len(test_ds):>4}")
    print(f"  Class weights: {class_weights.tolist()}")
    print(f"  Sampler: {'WeightedRandomSampler' if sampler else 'shuffle'}")
    print(f"{'='*55}\n")

    return train_loader, val_loader, test_loader, train_ds, class_weights

