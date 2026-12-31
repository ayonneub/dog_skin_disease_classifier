import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             balanced_accuracy_score, classification_report, cohen_kappa_score,
                             f1_score, log_loss, precision_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict

from data import get_folds, load_data
from models import MODEL_NAMES

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--out", default="outputs")
parser.add_argument("--results", default="results")
parser.add_argument("--models", nargs="+", default=MODEL_NAMES)
parser.add_argument("--baselines", nargs="*", default=[], help="scored and compared, but not ensembled")
parser.add_argument("--folds", type=int, default=10)
parser.add_argument("--head-epochs", type=int, default=10)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()


def load_predictions(name, folds, n_images):
    # out-of-fold probabilities for every pooled image, and the test probabilities of each fold model
    oof = np.zeros((n_images, 4))
    test = []
    for k, (_, val_idx) in enumerate(folds):
        oof[val_idx] = np.load(os.path.join(args.out, name, f"fold{k}_oof.npy"))
        test.append(np.load(os.path.join(args.out, name, f"fold{k}_test.npy")))
    return oof, np.array(test)


def scores(y, probs):
    pred = probs.argmax(1)
    return {
        "acc": accuracy_score(y, pred),
        "bal_acc": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, average="macro"),
        "f1": f1_score(y, pred, average="macro"),
        "weighted_f1": f1_score(y, pred, average="weighted"),
        "kappa": cohen_kappa_score(y, pred),
        "log_loss": log_loss(y, probs, labels=range(4)),
        "auc": roc_auc_score(y, probs, multi_class="ovr"),
    }


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, name), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(args.results, exist_ok=True)
    d = load_data(args.data)
    labels, test_labels, classes = d["labels"], d["test_labels"], d["classes"]
    folds = get_folds(labels, d["groups"], args.folds, args.seed)
    models = args.models

    oof, test, fold_test = {}, {}, {}
    for name in models + args.baselines:
        oof[name], fold_test[name] = load_predictions(name, folds, len(labels))
        test[name] = fold_test[name].mean(0)

    # soft voting
    oof["soft_voting"] = np.mean([oof[m] for m in models], axis=0)
    test["soft_voting"] = np.mean([test[m] for m in models], axis=0)

    # stacking: logistic regression on the base models' out-of-fold probabilities
    X_oof = np.hstack([oof[m] for m in models])
    X_test = np.hstack([test[m] for m in models])
    meta = LogisticRegression(max_iter=2000)
    oof["stacking"] = cross_val_predict(meta, X_oof, labels, cv=folds, method="predict_proba")
    meta.fit(X_oof, labels)
    test["stacking"] = meta.predict_proba(X_test)
    names = list(oof)

    # overall metrics
    for split, y, probs in [("oof", labels, oof), ("test", test_labels, test)]:
        table = pd.DataFrame({n: scores(y, probs[n]) for n in names}).T
        table.round(4).to_csv(os.path.join(args.results, f"metrics_{split}.csv"), index_label="model")
        print(f"\n{split}\n{table.round(4)}")

    with open(os.path.join(args.results, "classification_report.txt"), "w") as f:
        for name in ["soft_voting", "stacking"]:
            f.write(f"{name} (cross-validation)\n")
            f.write(classification_report(labels, oof[name].argmax(1), target_names=classes, digits=4))
            f.write(f"\n{name} (test)\n")
            f.write(classification_report(test_labels, test[name].argmax(1), target_names=classes, digits=4))
            f.write("\n")

    per_class = pd.DataFrame({n: f1_score(labels, oof[n].argmax(1), average=None) for n in names},
                             index=classes).T
    per_class.round(4).to_csv(os.path.join(args.results, "per_class_f1.csv"), index_label="model")

    # training length and curves
    rows = []
    for name in [m for m in models + args.baselines
                 if os.path.exists(os.path.join(args.out, m, "fold0_history.csv"))]:
        hist = [pd.read_csv(os.path.join(args.out, name, f"fold{k}_history.csv")) for k in range(len(folds))]
        epochs = [len(h) for h in hist]
        best = [int(h.epoch[h.val_loss.idxmin()]) for h in hist]
        rows.append([name, np.mean(epochs), min(epochs), max(epochs), np.mean(best), min(best), max(best),
                     sum(h.seconds.sum() for h in hist) / 60])

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, metric in zip(axes, ["loss", "acc"]):
            for col, color in [("train", "tab:blue"), ("val", "tab:orange")]:
                curves = pd.concat([h.set_index("epoch")[f"{col}_{metric}"] for h in hist], axis=1)
                ax.plot(curves.index, curves.values, color=color, lw=0.6, alpha=0.4)
                mean = curves.mean(1).where(curves.count(1) >= len(hist) / 2)
                ax.plot(curves.index, mean, color=color, lw=2,
                        label="training" if col == "train" else "holdout")
            ax.axvline(args.head_epochs + 0.5, color="k", ls="--", lw=1)
            ax.set_xlabel("epoch")
            ax.set_ylabel("accuracy" if metric == "acc" else "loss")
            ax.legend()
        fig.suptitle(name)
        save(fig, f"training_curves_{name}.png")
    pd.DataFrame(rows, columns=["model", "epochs_mean", "epochs_min", "epochs_max", "best_epoch_mean",
                                "best_epoch_min", "best_epoch_max", "minutes"]).round(1).to_csv(
        os.path.join(args.results, "training_length.csv"), index=False)

    # accuracy of the single fold models
    rows = []
    fig, ax = plt.subplots(figsize=(9, 4))
    singles = models + args.baselines
    for i, name in enumerate(singles):
        holdout = [accuracy_score(labels[v], oof[name][v].argmax(1)) for _, v in folds]
        fold_acc = [accuracy_score(test_labels, p.argmax(1)) for p in fold_test[name]]
        rows.append([name, np.mean(holdout), np.std(holdout, ddof=1), min(holdout), max(holdout),
                     np.mean(fold_acc), np.std(fold_acc, ddof=1), accuracy_score(test_labels, test[name].argmax(1))])
        ax.scatter(np.full(len(holdout), i - 0.12), holdout, color="tab:blue", s=15,
                   label="holdout fold" if i == 0 else None)
        ax.scatter(np.full(len(fold_acc), i + 0.12), fold_acc, color="tab:orange", s=15,
                   label="test, single fold model" if i == 0 else None)
    ax.set_xticks(range(len(singles)), singles, rotation=30, ha="right")
    ax.set_ylabel("accuracy")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, "per_fold_accuracy.png")
    pd.DataFrame(rows, columns=["model", "holdout_mean", "holdout_sd", "holdout_min", "holdout_max",
                                "test_fold_mean", "test_fold_sd", "test_averaged"]).round(4).to_csv(
        os.path.join(args.results, "per_fold_accuracy.csv"), index=False)

    # exact McNemar tests on the out-of-fold predictions
    correct = {n: oof[n].argmax(1) == labels for n in names}
    rows = []
    pairs = [(e, m) for e in ["soft_voting", "stacking"] for m in singles] + [("soft_voting", "stacking")]
    for a, b in pairs:
        only_a = int((correct[a] & ~correct[b]).sum())
        only_b = int((~correct[a] & correct[b]).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        rows.append([a, b, only_a, only_b, p])
    pd.DataFrame(rows, columns=["model_a", "model_b", "only_a_correct", "only_b_correct", "p_value"]).to_csv(
        os.path.join(args.results, "mcnemar.csv"), index=False)

    # how similar the base models' errors are
    corr = pd.DataFrame({m: correct[m].astype(float) for m in models}).corr()
    corr.round(3).to_csv(os.path.join(args.results, "correctness_correlation.csv"))
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(models)):
        for j in range(len(models)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(models)), models, rotation=30, ha="right")
    ax.set_yticks(range(len(models)), models)
    fig.colorbar(im)
    save(fig, "correctness_correlation.png")

    wrong = sum(~correct[m] for m in models)
    table = pd.DataFrame({"models_wrong": wrong, "soft_voting_correct": correct["soft_voting"]})
    table = table.groupby("models_wrong").soft_voting_correct.agg(images="size", soft_voting_correct="sum")
    table["share"] = (table.soft_voting_correct / table.images).round(4)
    table.to_csv(os.path.join(args.results, "models_wrong.csv"))

    # stacking coefficients, shape (classes, models * classes)
    coef = meta.coef_
    share = [np.abs(coef[:, 4 * i:4 * i + 4]).sum() / np.abs(coef).sum() for i in range(len(models))]
    own = [np.mean([coef[c, 4 * i + c] for c in range(4)]) for i in range(len(models))]
    pd.DataFrame({"model": models, "share": share, "own_class_coef": own}).round(4).to_csv(
        os.path.join(args.results, "stacking_coefficients.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 2]})
    axes[0].barh(models, share)
    axes[0].set_xlabel("share of |coefficients|")
    axes[0].invert_yaxis()
    lim = np.abs(coef).max()
    im = axes[1].imshow(coef, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    axes[1].set_yticks(range(4), classes)
    axes[1].set_xticks(np.arange(len(models)) * 4 + 1.5, models, rotation=30, ha="right")
    for i in range(1, len(models)):
        axes[1].axvline(4 * i - 0.5, color="k", lw=0.5)
    fig.colorbar(im, ax=axes[1])
    save(fig, "stacking_coefficients.png")

    # figures
    for name in ["soft_voting", "stacking"]:
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(labels, oof[name].argmax(1), display_labels=classes,
                                                cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name.replace("_", " "))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        save(fig, f"confusion_{name}.png")

    fig, ax = plt.subplots(figsize=(6, 6))
    for i, c in enumerate(classes):
        RocCurveDisplay.from_predictions(labels == i, oof["soft_voting"][:, i], name=c, ax=ax)
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_title("soft voting ROC")
    save(fig, "roc_soft_voting.png")

    fig, ax = plt.subplots(figsize=(6, 6))
    onehot = np.eye(4)[test_labels]
    for name in names:
        RocCurveDisplay.from_predictions(onehot.ravel(), test[name].ravel(), name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("test ROC (micro-average)")
    save(fig, "roc_test_all_models.png")

    accs = [accuracy_score(labels, oof[n].argmax(1)) for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(names, accs, color=["tab:gray"] * len(singles) + ["tab:blue", "tab:orange"])
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_ylim(min(accs) - 0.05, 1)
    ax.set_ylabel("accuracy")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save(fig, "accuracy.png")


if __name__ == "__main__":
    main()
