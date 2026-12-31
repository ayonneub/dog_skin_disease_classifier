import argparse
import csv
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from torch.utils.data import DataLoader, Subset
from torchvision.ops import StochasticDepth

from data import get_folds, load_data
from models import MODEL_NAMES, build_model

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--out", default="outputs")
parser.add_argument("--results", default="results")
parser.add_argument("--models", nargs="+", default=MODEL_NAMES)
parser.add_argument("--folds", type=int, default=10)
parser.add_argument("--passes", type=int, default=30)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")


def enable_dropout(model):
    # dropout and stochastic depth stay random, batch norm keeps its running statistics
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, StochasticDepth)):
            m.train()


def load_images(dataset):
    loader = DataLoader(dataset, batch_size=64, num_workers=4)
    return torch.cat([x for x, _ in loader])


@torch.no_grad()
def mc_predict(model, images, passes):
    out = np.zeros((passes, len(images), 4), dtype=np.float32)
    for t in range(passes):
        for i in range(0, len(images), 128):
            x = images[i:i + 128].to(device)
            out[t, i:i + 128] = torch.softmax(model(x), dim=1).cpu().numpy()
    return out


def run_mc(name, folds, pool_images, test_images):
    # returns oof samples (passes, n_pool, 4) and test samples (folds, passes, n_test, 4)
    oof_file = os.path.join(args.out, name, "mc_oof.npy")
    test_file = os.path.join(args.out, name, "mc_test.npy")
    if os.path.exists(oof_file) and os.path.exists(test_file):
        return np.load(oof_file), np.load(test_file)

    oof = np.zeros((args.passes, len(pool_images), 4), dtype=np.float32)
    test = []
    for k, (_, val_idx) in enumerate(folds):
        model, _ = build_model(name)
        model.load_state_dict(torch.load(os.path.join(args.out, name, f"fold{k}_best.pth"),
                                         map_location=device))
        model.to(device)
        enable_dropout(model)
        oof[:, val_idx] = mc_predict(model, pool_images[torch.as_tensor(val_idx)], args.passes)
        test.append(mc_predict(model, test_images, args.passes))
        print(f"{name} fold {k} done", flush=True)
    test = np.stack(test)
    np.save(oof_file, oof)
    np.save(test_file, test)
    return oof, test


def fit_weights(probs, y):
    # non-negative weights summing to one that minimise the log loss of the weighted average
    def loss(w):
        p = np.tensordot(w, probs, axes=1)[np.arange(len(y)), y]
        return -np.log(np.clip(p, 1e-12, 1)).mean()
    n = len(probs)
    res = minimize(loss, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)


def ece(y, probs, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return total


def scores(y, probs):
    probs = probs / probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    return [accuracy_score(y, pred), f1_score(y, pred, average="macro"),
            roc_auc_score(y, probs, multi_class="ovr"), log_loss(y, np.clip(probs, 1e-12, 1)),
            ece(y, probs), int((pred != y).sum())]


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.results, exist_ok=True)

    d = load_data(args.data)
    labels, classes = d["labels"], d["classes"]
    test_labels = d["test_labels"]
    folds = get_folds(labels, d["groups"], args.folds, args.seed)
    test_paths = [p for p, _ in d["test"].samples]
    pool_paths = [p for ds in d["pool_eval"].datasets for p, _ in ds.samples]
    models = args.models

    # saved deterministic predictions
    oof, test, fold_tests = {}, {}, {}
    for m in models:
        oof[m] = np.zeros((len(labels), 4))
        fold_test = []
        for k, (_, val_idx) in enumerate(folds):
            oof[m][val_idx] = np.load(os.path.join(args.out, m, f"fold{k}_oof.npy"))
            fold_test.append(np.load(os.path.join(args.out, m, f"fold{k}_test.npy")))
        test[m] = np.mean(fold_test, axis=0)
        fold_tests[m] = np.array(fold_test)

    # monte carlo dropout predictions
    pool_images = test_images = None
    mc_oof, mc_test = {}, {}
    for m in models:
        if not os.path.exists(os.path.join(args.out, m, "fold0_best.pth")):
            # linear probe without dropout: every pass gives the same prediction
            mc_oof[m] = np.repeat(oof[m][None], args.passes, 0)
            mc_test[m] = np.repeat(fold_tests[m][:, None], args.passes, 1)
            continue
        if not os.path.exists(os.path.join(args.out, m, "mc_test.npy")) and pool_images is None:
            pool_images = load_images(d["pool_eval"])
            test_images = load_images(d["test"])
        mc_oof[m], mc_test[m] = run_mc(m, folds, pool_images, test_images)

    # model weights: fitted inside the cross-validation for the oof scores, on all oof data for the test set
    def weighted(source_oof, source_test):
        w_oof = np.zeros((len(labels), 4))
        for train_idx, val_idx in folds:
            w = fit_weights(np.stack([oof[m][train_idx] for m in models]), labels[train_idx])
            w_oof[val_idx] = np.tensordot(w, np.stack([source_oof[m][val_idx] for m in models]), axes=1)
        w = fit_weights(np.stack([oof[m] for m in models]), labels)
        return w_oof, np.tensordot(w, np.stack([source_test[m] for m in models]), axes=1), w

    mc_oof_mean = {m: mc_oof[m].mean(0) for m in models}
    mc_test_mean = {m: mc_test[m].mean((0, 1)) for m in models}

    results = {}
    for m in models:
        results[m] = (oof[m], test[m])
        results[m + " + MC"] = (mc_oof_mean[m], mc_test_mean[m])
    results["soft voting"] = (np.mean([oof[m] for m in models], 0), np.mean([test[m] for m in models], 0))
    results["soft voting + MC"] = (np.mean([mc_oof_mean[m] for m in models], 0),
                                   np.mean([mc_test_mean[m] for m in models], 0))
    w_oof, w_test, weights = weighted(oof, test)
    results["weighted average"] = (w_oof, w_test)
    wmc_oof, wmc_test, _ = weighted(mc_oof_mean, mc_test_mean)
    results["weighted average + MC"] = (wmc_oof, wmc_test)

    X_oof = np.hstack([oof[m] for m in models])
    stack_oof = np.zeros((len(labels), 4))
    for train_idx, val_idx in folds:
        meta = LogisticRegression(max_iter=2000).fit(X_oof[train_idx], labels[train_idx])
        stack_oof[val_idx] = meta.predict_proba(X_oof[val_idx])
    meta = LogisticRegression(max_iter=2000).fit(X_oof, labels)
    results["stacking"] = (stack_oof, meta.predict_proba(np.hstack([test[m] for m in models])))

    cols = ["acc", "f1", "auc", "log_loss", "ece", "errors"]
    header = ["method"] + [f"oof_{c}" for c in cols] + [f"test_{c}" for c in cols]
    rows = []
    for name, (po, pt) in results.items():
        rows.append([name] + scores(labels, po) + scores(test_labels, pt))
    with open(os.path.join(args.results, "mc_dropout_metrics.csv"), "w", newline="") as f:
        csv.writer(f).writerows([header] + [[r[0]] + [f"{v:.4f}" if isinstance(v, float) else v
                                                      for v in r[1:]] for r in rows])
    print(f"\n{'method':<26}" + "".join(f"{c:>12}" for c in header[1:]))
    for r in rows:
        print(f"{r[0]:<26}" + "".join(f"{v:>12.4f}" if isinstance(v, float) else f"{v:>12}" for v in r[1:]))

    with open(os.path.join(args.results, "model_weights.csv"), "w") as f:
        f.write("model,weight\n")
        for m, w in zip(models, weights):
            f.write(f"{m},{w:.4f}\n")
    print("\nweights:", dict(zip(models, np.round(weights, 3))))

    # uncertainty of the final ensemble (weighted average + MC dropout)
    # samples have shape (fold models, passes, images, 4); oof images have one fold model each
    oof_samples = np.tensordot(weights, np.stack([mc_oof[m] for m in models]), axes=1)[None]
    test_samples = np.tensordot(weights, np.stack([mc_test[m] for m in models]), axes=1)

    def uncertainty(samples, final):
        # mutual information between the dropout passes, averaged over the fold models
        mutual_info = (entropy(samples.mean(1)) - entropy(samples).mean(1)).mean(0)
        return final.max(1), entropy(final), mutual_info

    unc = {"oof": (labels, wmc_oof, uncertainty(oof_samples, wmc_oof)),
           "test": (test_labels, wmc_test, uncertainty(test_samples, wmc_test))}

    lines = ["split,measure,mean_correct,mean_wrong,auroc_error_detection"]
    for split, (y, p, (conf, ent, mi)) in unc.items():
        wrong = p.argmax(1) != y
        for measure, u in [("1 - confidence", 1 - conf), ("entropy", ent), ("mutual information", mi)]:
            auroc = roc_auc_score(wrong, u) if wrong.any() else float("nan")
            lines.append(f"{split},{measure},{u[~wrong].mean():.4f},{u[wrong].mean():.4f},{auroc:.4f}")
    with open(os.path.join(args.results, "uncertainty_summary.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # referral curve: accuracy on the images left after sending the most uncertain ones to a vet
    fig, ax = plt.subplots(figsize=(6, 4.5))
    lines = ["split,referred_fraction,accuracy"]
    for split, style in [("oof", "-"), ("test", "--")]:
        y, p, (_, ent, _) = unc[split]
        order = np.argsort(ent)
        correct = (p.argmax(1) == y)[order]
        fracs = np.linspace(0, 0.3, 31)
        accs = [correct[:len(y) - int(round(f * len(y)))].mean() for f in fracs]
        ax.plot(fracs * 100, accs, style, label="cross-validation" if split == "oof" else "test")
        for f, a in zip(fracs, accs):
            lines.append(f"{split},{f:.2f},{a:.4f}")
    ax.set_xlabel("most uncertain images referred (%)")
    ax.set_ylabel("accuracy on remaining images")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, "referral_curve.png"), dpi=200)
    plt.close(fig)
    with open(os.path.join(args.results, "referral_curve.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # entropy of correct and wrong predictions
    y, p, (_, ent, _) = unc["oof"]
    wrong = p.argmax(1) != y
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bins = np.linspace(0, ent.max(), 40)
    ax.hist(ent[~wrong], bins=bins, alpha=0.7, label=f"correct (n={(~wrong).sum()})", density=True)
    ax.hist(ent[wrong], bins=bins, alpha=0.7, label=f"wrong (n={wrong.sum()})", density=True)
    ax.set_xlabel("predictive entropy")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, "uncertainty_hist.png"), dpi=200)
    plt.close(fig)

    # keep the images the final ensemble got wrong
    for split, paths in [("test", test_paths), ("oof", pool_paths)]:
        y, p, (conf, ent, mi) = unc[split]
        model_preds = {m: (mc_test_mean[m] if split == "test" else mc_oof_mean[m]).argmax(1) for m in models}
        folder = os.path.join(args.results, "failures", split)
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        failed = np.where(p.argmax(1) != y)[0]
        with open(os.path.join(folder, "failures.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "true", "predicted", "confidence", "entropy", "mutual_info"] + models)
            for i in failed:
                name = f"{classes[y[i]]}__as__{classes[p[i].argmax()]}__{os.path.basename(paths[i])}"
                shutil.copy(paths[i], os.path.join(folder, name.replace(" ", "_")))
                w.writerow([os.path.relpath(paths[i], args.data), classes[y[i]], classes[p[i].argmax()],
                            f"{conf[i]:.3f}", f"{ent[i]:.3f}", f"{mi[i]:.4f}"]
                           + [classes[model_preds[m][i]] for m in models])

        if split == "test" and len(failed):
            # the most confident mistakes
            worst = failed[np.argsort(-conf[failed])][:12]
            rows = int(np.ceil(len(worst) / 4))
            fig, axes = plt.subplots(rows, 4, figsize=(12, 4.2 * rows), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for ax, i in zip(axes.flat, worst):
                ax.imshow(Image.open(paths[i]).convert("RGB"))
                ax.set_title(f"true: {classes[y[i]]}\npredicted: {classes[p[i].argmax()]}\n"
                             f"confidence {conf[i]:.2f}, entropy {ent[i]:.2f}", fontsize=9)
                ax.axis("off")
            fig.tight_layout()
            fig.savefig(os.path.join(args.results, "test_failures.png"), dpi=200)
            plt.close(fig)
        print(f"{split}: {len(failed)} failed images saved to {folder}")

    # the most uncertain test images
    y, p, (conf, ent, mi) = unc["test"]
    top = np.argsort(-ent)[:20]
    with open(os.path.join(args.results, "most_uncertain_test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "file", "true", "predicted", "confidence", "entropy", "mutual_info"])
        for r, i in enumerate(top, 1):
            w.writerow([r, os.path.relpath(test_paths[i], args.data), classes[y[i]], classes[p[i].argmax()],
                        f"{conf[i]:.3f}", f"{ent[i]:.3f}", f"{mi[i]:.4f}"])
    short = {c: c.split()[0].capitalize().replace("Hypersensitivity", "Hypersens.") for c in classes}
    fig, axes = plt.subplots(5, 4, figsize=(10, 15.5), layout="constrained")
    for r, (ax, i) in enumerate(zip(axes.flat, top), 1):
        ok = p[i].argmax() == y[i]
        ax.imshow(Image.open(test_paths[i]).convert("RGB").resize((400, 400)))
        ax.set_title(f"{r}. true: {short[classes[y[i]]]}\npredicted: {short[classes[p[i].argmax()]]}\n"
                     f"entropy {ent[i]:.2f}", fontsize=12, color="black" if ok else "firebrick")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("black" if ok else "firebrick")
            sp.set_linewidth(1 if ok else 4)
    fig.savefig(os.path.join(args.results, "most_uncertain_test.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
