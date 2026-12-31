import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import ConcatDataset
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def get_transforms(size=224):
    resize = round(size * 256 / 224)
    train = transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test = transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, test


def load_data(data_dir, size=224):
    train_transform, eval_transform = get_transforms(size)
    train_dir = os.path.join(data_dir, "train")
    valid_dir = os.path.join(data_dir, "valid")

    # train and valid are pooled for cross-validation
    pool_train = ConcatDataset([datasets.ImageFolder(train_dir, train_transform),
                                datasets.ImageFolder(valid_dir, train_transform)])
    train_set = datasets.ImageFolder(train_dir, eval_transform)
    valid_set = datasets.ImageFolder(valid_dir, eval_transform)
    pool_eval = ConcatDataset([train_set, valid_set])
    samples = train_set.samples + valid_set.samples
    labels = np.array([label for _, label in samples])

    # photos of the same dog (or copies of one photo) share a group and stay in one fold
    groups = None
    group_file = os.path.join(data_dir, "groups.csv")
    if os.path.exists(group_file):
        g = pd.read_csv(group_file).set_index("file")["group"]
        groups = np.array([g[os.path.relpath(path, data_dir)] for path, _ in samples])

    test_set = datasets.ImageFolder(os.path.join(data_dir, "test"), eval_transform)
    print(f"pool: {len(labels)} images, test: {len(test_set)} images")

    return {
        "classes": train_set.classes,
        "pool_train": pool_train,
        "pool_eval": pool_eval,
        "labels": labels,
        "groups": groups,
        "test": test_set,
        "test_labels": np.array(test_set.targets),
    }


def get_folds(labels, groups=None, n_folds=10, seed=42):
    if groups is None:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    else:
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(labels)), labels, groups))
