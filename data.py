import os

import numpy as np
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import ConcatDataset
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


def load_data(data_dir):
    train_dir = os.path.join(data_dir, "train")
    valid_dir = os.path.join(data_dir, "valid")

    # train and valid are pooled for cross-validation
    pool_train = ConcatDataset([datasets.ImageFolder(train_dir, train_transform),
                                datasets.ImageFolder(valid_dir, train_transform)])
    train_set = datasets.ImageFolder(train_dir, eval_transform)
    valid_set = datasets.ImageFolder(valid_dir, eval_transform)
    pool_eval = ConcatDataset([train_set, valid_set])
    labels = np.array([label for _, label in train_set.samples + valid_set.samples])

    test_set = datasets.ImageFolder(os.path.join(data_dir, "test"), eval_transform)
    print(f"pool: {len(labels)} images, test: {len(test_set)} images")

    return {
        "classes": train_set.classes,
        "pool_train": pool_train,
        "pool_eval": pool_eval,
        "labels": labels,
        "test": test_set,
        "test_labels": np.array(test_set.targets),
    }


def get_folds(labels, n_folds=10, seed=42):
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(labels)), labels))
