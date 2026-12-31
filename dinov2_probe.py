import argparse
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from data import get_folds, load_data

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--out", default="outputs")
parser.add_argument("--model", default="dinov2_vitb14")
parser.add_argument("--folds", type=int, default=10)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def features(model, dataset):
    loader = DataLoader(dataset, batch_size=64, num_workers=4)
    return torch.cat([model(x.to(device)).cpu() for x, _ in loader]).numpy()


def main():
    d = load_data(args.data)
    labels = d["labels"]
    folds = get_folds(labels, d["groups"], args.folds, args.seed)
    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)

    # frozen backbone: one feature vector (class token) per image, no augmentation
    feat_file = os.path.join(out_dir, "features.npz")
    if os.path.exists(feat_file):
        f = np.load(feat_file)
        X_pool, X_test = f["pool"], f["test"]
    else:
        model = torch.hub.load("facebookresearch/dinov2", args.model).to(device).eval()
        X_pool, X_test = features(model, d["pool_eval"]), features(model, d["test"])
        np.savez(feat_file, pool=X_pool, test=X_test)
    print(f"features: pool {X_pool.shape}, test {X_test.shape}")

    # linear classifier per fold, regularisation chosen by inner 5-fold cross-validation
    groups = d["groups"]
    for k, (train_idx, val_idx) in enumerate(folds):
        inner = get_folds(labels[train_idx], None if groups is None else groups[train_idx], 5, args.seed)
        clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=np.logspace(-4, 1, 11), cv=inner, scoring="neg_log_loss", class_weight="balanced", max_iter=5000))
        clf.fit(X_pool[train_idx], labels[train_idx])
        oof, test = clf.predict_proba(X_pool[val_idx]), clf.predict_proba(X_test)
        print(f"{args.model} fold {k}: C {clf[-1].C_[0]:.4g}, "
              f"val acc {(oof.argmax(1) == labels[val_idx]).mean():.4f}, "
              f"test acc {(test.argmax(1) == d['test_labels']).mean():.4f}")
        np.save(os.path.join(out_dir, f"fold{k}_oof.npy"), oof)
        np.save(os.path.join(out_dir, f"fold{k}_test.npy"), test)


if __name__ == "__main__":
    main()
