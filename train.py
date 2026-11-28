"""Train and compare two transfer-learning strategies on the Beans dataset.

  1. linear_probe : freeze the ImageNet backbone, train only the classifier head
  2. fine_tune    : train the whole network (lower LR for the backbone)

The best epoch is picked on the validation set; the test set is only used once at the end.

Usage:  python train.py --epochs 15
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from leafnet.data import loaders, CLASSES
from leafnet.model import build_model

OUT = Path("results")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def run_epoch(model, loader, opt=None, sched=None, scaler=None, loss_fn=None):
    train = opt is not None
    model.train(train)
    total, correct, loss_sum, preds, labels = 0, 0, 0.0, [], []
    for x, y in loader:
        x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(DEV, enabled=DEV == "cuda"):
            out = model(x)
            loss = loss_fn(out, y)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        p = out.argmax(1)
        total += y.numel(); correct += (p == y).sum().item(); loss_sum += loss.item() * y.numel()
        preds.append(p.cpu()); labels.append(y.cpu())
    return loss_sum / total, correct / total, torch.cat(preds).numpy(), torch.cat(labels).numpy()


def train_strategy(name, freeze, epochs, train_dl, val_dl, test_dl):
    torch.manual_seed(42)
    model = build_model(freeze_backbone=freeze).to(DEV)
    head = list(model.classifier.parameters())
    groups = [{"params": head, "lr": 1e-3}]
    if not freeze:
        groups.append({"params": model.features.parameters(), "lr": 2e-4})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups],
                                                total_steps=epochs * len(train_dl), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    hist, best_acc, t0 = [], -1, time.time()
    for ep in range(1, epochs + 1):
        tl, ta, *_ = run_epoch(model, train_dl, opt, sched, scaler, loss_fn)
        vl, va, *_ = run_epoch(model, val_dl, loss_fn=loss_fn)
        hist.append({"epoch": ep, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va})
        print(f"[{name}] epoch {ep:2d}  train {ta:.3f}  val {va:.3f}")
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), OUT / f"{name}.pt")
    train_time = time.time() - t0

    model.load_state_dict(torch.load(OUT / f"{name}.pt", map_location=DEV))
    _, test_acc, preds, labels = run_epoch(model, test_dl, loss_fn=loss_fn)
    print(f"[{name}] best val {best_acc:.3f}  TEST {test_acc:.3f}  ({train_time:.0f}s)")
    return model, hist, {"best_val_acc": best_acc, "test_acc": test_acc, "train_seconds": train_time,
                         "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}, preds, labels


def cpu_latency_ms(model, n=50):
    m = build_model(pretrained=False).eval()
    m.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    x = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        for _ in range(5):
            m(x)
        t0 = time.perf_counter()
        for _ in range(n):
            m(x)
    return (time.perf_counter() - t0) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    train_dl, val_dl, test_dl = loaders()
    print(f"device={DEV}  train={len(train_dl.dataset)} val={len(val_dl.dataset)} test={len(test_dl.dataset)}")

    summary, curves = {}, {}
    for name, freeze in [("linear_probe", True), ("fine_tune", False)]:
        model, hist, stats, preds, labels = train_strategy(name, freeze, args.epochs, train_dl, val_dl, test_dl)
        summary[name], curves[name] = stats, hist

    # detailed report for the fine-tuned model
    report = classification_report(labels, preds, target_names=CLASSES, output_dict=True)
    summary["fine_tune"]["per_class"] = {c: report[c] for c in CLASSES}
    summary["fine_tune"]["cpu_ms_per_image"] = cpu_latency_ms(model)
    summary["fine_tune"]["model_mb"] = (OUT / "fine_tune.pt").stat().st_size / 1e6
    print(classification_report(labels, preds, target_names=CLASSES, digits=3))

    ConfusionMatrixDisplay(confusion_matrix(labels, preds), display_labels=[c.replace("_", "\n") for c in CLASSES]) \
        .plot(cmap="Oranges", colorbar=False)
    plt.title("Fine-tuned EfficientNet-B0 — test set"); plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, hist in curves.items():
        ep = [h["epoch"] for h in hist]
        ax[0].plot(ep, [h["train_loss"] for h in hist], label=f"{name} train")
        ax[0].plot(ep, [h["val_loss"] for h in hist], "--", label=f"{name} val")
        ax[1].plot(ep, [h["val_acc"] for h in hist], label=name)
    ax[0].set_title("Loss"); ax[1].set_title("Validation accuracy"); ax[0].legend(); ax[1].legend()
    for a in ax: a.set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(OUT / "training_curves.png", dpi=150)

    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
    torch.save(torch.load(OUT / "fine_tune.pt"), OUT / "model.pt")
    print(json.dumps({k: {m: v for m, v in s.items() if m != "per_class"} for k, s in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
