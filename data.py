import os
import re

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import ConcatDataset, Subset
from torchvision import datasets, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def photo_id(path):
    # augmented copies are saved as <photo>_jpg.rf.<hash>.jpg
    name = re.split(r"_(?:jpg|jpeg|png)\.rf\.", os.path.basename(path), flags=re.I)[0]
    return os.path.basename(os.path.dirname(path)) + "/" + name


def load_data(data_dir):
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
    groups = np.array([photo_id(path) for path, _ in samples])

    # leave out test images whose original photo is already in train/valid
    test_set = datasets.ImageFolder(os.path.join(data_dir, "test"), eval_transform)
    seen = set(groups)
    keep = [i for i, (path, _) in enumerate(test_set.samples) if photo_id(path) not in seen]
    test_labels = np.array([test_set.targets[i] for i in keep])

    print(f"pool: {len(labels)} images from {len(seen)} photos, "
          f"test: {len(keep)} images ({len(test_set) - len(keep)} removed)")

    return {
        "classes": train_set.classes,
        "pool_train": pool_train,
        "pool_eval": pool_eval,
        "labels": labels,
        "groups": groups,
        "test": Subset(test_set, keep),
        "test_labels": test_labels,
    }


def get_folds(labels, groups, n_folds=10, seed=42):
    # all copies of a photo stay in the same fold
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(labels)), labels, groups))
