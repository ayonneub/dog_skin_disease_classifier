import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data import get_folds, load_data
from models import MODEL_NAMES, build_model

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data")
parser.add_argument("--out", default="outputs")
parser.add_argument("--models", nargs="+", default=MODEL_NAMES)
parser.add_argument("--folds", type=int, default=10)
parser.add_argument("--head-epochs", type=int, default=10)
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--patience", type=int, default=7)
parser.add_argument("--lr", type=float, default=1e-4, help="learning rate for full fine-tuning")
parser.add_argument("--size", type=int, default=224, help="input image size")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader):
    model.eval()
    probs = [torch.softmax(model(x.to(device)), dim=1).cpu() for x, _ in loader]
    return torch.cat(probs).numpy()


def train_fold(name, train_loader, val_loader, class_weights, ckpt):
    model, head = build_model(name)
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    best_loss = float("inf")
    history = []

    def step(epoch, optimizer):
        nonlocal best_loss
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        history.append([epoch, lr, train_loss, train_acc, val_loss, val_acc, time.time() - start])
        print(f"  epoch {epoch:2d}  train loss {train_loss:.4f} acc {train_acc:.4f}  "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), ckpt)
        return val_loss

    # phase 1: backbone frozen, train the new head
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    for epoch in range(1, args.head_epochs + 1):
        step(epoch, optimizer)

    # phase 2: fine-tune the whole network
    for p in model.parameters():
        p.requires_grad = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    stop_loss, wait = float("inf"), 0
    for epoch in range(args.head_epochs + 1, args.head_epochs + args.epochs + 1):
        val_loss = step(epoch, optimizer)
        scheduler.step()
        if val_loss < stop_loss - 1e-4:
            stop_loss, wait = val_loss, 0
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  early stop at epoch {epoch}")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    history = pd.DataFrame(history, columns=["epoch", "lr", "train_loss", "train_acc",
                                             "val_loss", "val_acc", "seconds"])
    history.to_csv(ckpt.replace("_best.pth", "_history.csv"), index=False)
    return model


def main():
    d = load_data(args.data, args.size)
    labels = d["labels"]
    folds = get_folds(labels, d["groups"], args.folds, args.seed)
    test_loader = DataLoader(d["test"], batch_size=args.batch_size, num_workers=4)

    for name in args.models:
        model_dir = os.path.join(args.out, name)
        os.makedirs(model_dir, exist_ok=True)

        for k, (train_idx, val_idx) in enumerate(folds):
            if os.path.exists(os.path.join(model_dir, f"fold{k}_test.npy")):
                print(f"{name} fold {k} already done")
                continue
            print(f"{name} fold {k + 1}/{args.folds}")
            torch.manual_seed(args.seed + k)

            train_loader = DataLoader(Subset(d["pool_train"], train_idx), batch_size=args.batch_size,
                                      shuffle=True, num_workers=4, drop_last=True)
            val_loader = DataLoader(Subset(d["pool_eval"], val_idx), batch_size=args.batch_size,
                                    num_workers=4)

            counts = np.bincount(labels[train_idx], minlength=len(d["classes"]))
            class_weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)

            ckpt = os.path.join(model_dir, f"fold{k}_best.pth")
            model = train_fold(name, train_loader, val_loader, class_weights, ckpt)

            oof = predict(model, val_loader)
            test = predict(model, test_loader)
            print(f"{name} fold {k}: val acc {(oof.argmax(1) == labels[val_idx]).mean():.4f}, "
                  f"test acc {(test.argmax(1) == d['test_labels']).mean():.4f}")
            np.save(os.path.join(model_dir, f"fold{k}_oof.npy"), oof)
            np.save(os.path.join(model_dir, f"fold{k}_test.npy"), test)


if __name__ == "__main__":
    main()
