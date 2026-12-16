import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from data import get_folds, load_data
from models import MODEL_NAMES

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--out", default="outputs")
parser.add_argument("--results", default="results")
parser.add_argument("--models", nargs="+", default=MODEL_NAMES)
parser.add_argument("--folds", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()


def load_predictions(name, folds, n_images):
    # out-of-fold probabilities for every pooled image, and the test probabilities averaged over folds
    oof = np.zeros((n_images, 4))
    test = []
    for k, (_, val_idx) in enumerate(folds):
        oof[val_idx] = np.load(os.path.join(args.out, name, f"fold{k}_oof.npy"))
        test.append(np.load(os.path.join(args.out, name, f"fold{k}_test.npy")))
    return oof, np.mean(test, axis=0)


def scores(y, probs):
    pred = probs.argmax(1)
    return (accuracy_score(y, pred), f1_score(y, pred, average="macro"),
            roc_auc_score(y, probs, multi_class="ovr"))


def main():
    os.makedirs(args.results, exist_ok=True)
    d = load_data(args.data)
    labels, groups, test_labels, classes = d["labels"], d["groups"], d["test_labels"], d["classes"]
    folds = get_folds(labels, groups, args.folds, args.seed)

    oof, test = {}, {}
    for name in args.models:
        oof[name], test[name] = load_predictions(name, folds, len(labels))

    # soft voting
    oof["soft_voting"] = np.mean([oof[m] for m in args.models], axis=0)
    test["soft_voting"] = np.mean([test[m] for m in args.models], axis=0)

    # stacking: logistic regression on the base models' out-of-fold probabilities
    X_oof = np.hstack([oof[m] for m in args.models])
    X_test = np.hstack([test[m] for m in args.models])
    meta = LogisticRegression(max_iter=2000)
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    oof["stacking"] = cross_val_predict(meta, X_oof, labels, groups=groups, cv=cv, method="predict_proba")
    meta.fit(X_oof, labels)
    test["stacking"] = meta.predict_proba(X_test)

    # metrics
    columns = ["oof_acc", "oof_f1", "oof_auc", "test_acc", "test_f1", "test_auc"]
    lines = ["model," + ",".join(columns)]
    print("\n" + f"{'model':<16}" + "".join(f"{c:>10}" for c in columns))
    for name in oof:
        s = scores(labels, oof[name]) + scores(test_labels, test[name])
        print(f"{name:<16}" + "".join(f"{v:>10.4f}" for v in s))
        lines.append(name + "," + ",".join(f"{v:.4f}" for v in s))
    with open(os.path.join(args.results, "metrics.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    with open(os.path.join(args.results, "classification_report.txt"), "w") as f:
        for name in ["soft_voting", "stacking"]:
            f.write(f"{name} (cross-validation)\n")
            f.write(classification_report(labels, oof[name].argmax(1), target_names=classes, digits=4))
            f.write(f"\n{name} (test)\n")
            f.write(classification_report(test_labels, test[name].argmax(1), target_names=classes, digits=4))
            f.write("\n")

    # confusion matrices of the two ensembles on the cross-validation predictions
    for name in ["soft_voting", "stacking"]:
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(labels, oof[name].argmax(1), display_labels=classes,
                                                cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name.replace("_", " "))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(os.path.join(args.results, f"confusion_{name}.png"), dpi=200)
        plt.close(fig)

    # one-vs-rest ROC curves of soft voting
    fig, ax = plt.subplots(figsize=(6, 6))
    for i, c in enumerate(classes):
        RocCurveDisplay.from_predictions(labels == i, oof["soft_voting"][:, i], name=c, ax=ax)
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_title("soft voting ROC")
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, "roc_soft_voting.png"), dpi=200)
    plt.close(fig)

    # cross-validation accuracy of every model
    names = list(oof)
    accs = [accuracy_score(labels, oof[n].argmax(1)) for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(names, accs, color=["tab:gray"] * len(args.models) + ["tab:blue", "tab:orange"])
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_ylim(min(accs) - 0.02, 1)
    ax.set_ylabel("accuracy")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, "accuracy.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
