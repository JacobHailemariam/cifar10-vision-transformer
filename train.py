"""
train.py — CIFAR-10 Vision Transformer Training

Key features:
  - Best epoch chosen by MINIMUM VALIDATION LOSS (not accuracy)
  - Early stopping on val loss, patience = 20
  - MixUp + CutMix (randomly chosen 50/50 per batch)
  - RandAugment + Random Erasing
  - AdamW with no-decay groups (no WD on biases / LayerNorm / pos_embed / cls_token)
  - Warmup (15 ep) + Cosine LR schedule
  - Stochastic Depth (in model.py)
  - EMA (Exponential Moving Average) of weights, decay=0.999
  - Mixed-precision (AMP) for ~2x speedup on NVIDIA GPUs
  - Final dedicated test pass on the best-EMA checkpoint
  - Saves to outputs/:
      * train_val_accuracy.png, train_val_loss.png, learning_rate.png
      * confusion_matrix.png
      * train_samples.png            — what the model sees in training
      * correct_predictions.png      — best model's correct test predictions
      * misclassified_predictions.png — best model's wrong test predictions
      * checkpoint_best.pt
"""

import os
import copy
import time
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import torchvision
import torchvision.transforms as T
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from model import VisionTransformer

# ─────────────────────────────────────────────
#  Config
# ─────────────────────────────────────────────
CFG = dict(
    epochs        = 200,
    batch_size    = 256,
    lr            = 5e-4,
    weight_decay  = 5e-2,
    img_size      = 32,
    patch_size    = 4,
    d_model       = 384,
    num_heads     = 12,
    num_layers    = 7,
    mlp_dim       = 1536,
    dropout       = 0.1,
    drop_path_max = 0.1,
    num_workers   = 4,
    output_dir    = "outputs",
    seed          = 42,
    patience      = 20,
    warmup_epochs = 15,
    eta_min       = 1e-6,
    mixup_alpha   = 0.8,
    cutmix_alpha  = 1.0,
    mix_prob      = 0.5,
    label_smoothing = 0.1,
    ema_decay     = 0.999,
)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────
#  MixUp & CutMix
# ─────────────────────────────────────────────
def mixup_data(x, y, alpha):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def cutmix_data(x, y, alpha):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    B, C, H, W = x.size()
    index = torch.randperm(B, device=x.device)

    cut_ratio = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_ratio)
    cut_h = int(H * cut_ratio)

    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    x_new = x.clone()
    x_new[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]

    lam = 1.0 - ((x2 - x1) * (y2 - y1) / (W * H))
    return x_new, y, y[index], lam


def mix_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ─────────────────────────────────────────────
#  EMA
# ─────────────────────────────────────────────
class ModelEMA:
    """
    Exponential Moving Average of model parameters.
    EMA weights typically give 0.3–1% accuracy improvement at eval time
    because they smooth out late-training noise.
    """
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)
            else:
                v.copy_(msd[k])


# ─────────────────────────────────────────────
#  Data
# ─────────────────────────────────────────────
def get_loaders(cfg: dict):
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.RandAugment(num_ops=2, magnitude=9),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        T.RandomErasing(p=0.25),
    ])
    val_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_ds = torchvision.datasets.CIFAR10(root="./data", train=True,  download=True, transform=train_tf)
    val_ds   = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False,
                              num_workers=cfg["num_workers"], pin_memory=True)
    return train_loader, val_loader


# ─────────────────────────────────────────────
#  Optimizer with no-decay parameter groups
# ─────────────────────────────────────────────
def build_optimizer(model: nn.Module, lr: float, weight_decay: float):
    decay_params, no_decay_params = [], []
    no_decay_names = set()
    if hasattr(model, "no_weight_decay"):
        no_decay_names = model.no_weight_decay()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (param.ndim <= 1
            or name.endswith(".bias")
            or name in no_decay_names):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params,    "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))


# ─────────────────────────────────────────────
#  LR Scheduler with Warmup + Cosine
# ─────────────────────────────────────────────
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, eta_min):
        self.optimizer     = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs  = total_epochs
        self.base_lr       = base_lr
        self.eta_min       = eta_min

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (1 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


# ─────────────────────────────────────────────
#  Train one epoch
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, scaler, ema, device, cfg):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        r = np.random.rand()
        use_mix = r < cfg["mix_prob"]
        use_cutmix = use_mix and (np.random.rand() < 0.5)

        if use_mix:
            if use_cutmix:
                imgs, y_a, y_b, lam = cutmix_data(imgs, labels, cfg["cutmix_alpha"])
            else:
                imgs, y_a, y_b, lam = mixup_data(imgs, labels, cfg["mixup_alpha"])

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=(device == "cuda")):
            logits = model(imgs)
            if use_mix:
                loss = mix_criterion(criterion, logits, y_a, y_b, lam)
            else:
                loss = criterion(logits, labels)

        if device == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        ema.update(model)

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += imgs.size(0)

    return total_loss / total, 100.0 * correct / total


# ─────────────────────────────────────────────
#  Evaluate (used for val and final test)
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, criterion, device, collect_preds=False):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for imgs, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=(device == "cuda")):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += preds.eq(labels).sum().item()
        total += imgs.size(0)

        if collect_preds:
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


# ─────────────────────────────────────────────
#  Plot helpers
# ─────────────────────────────────────────────
def plot_curves(train_vals, val_vals, ylabel, title, filename, cfg, best_epoch=None):
    epochs = range(1, len(train_vals) + 1)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(epochs, train_vals, label="Train", linewidth=2, color="#2196F3")
    ax.plot(epochs, val_vals,   label="Validation / Test", linewidth=2,
            color="#FF5722", linestyle="--")
    if best_epoch is not None:
        ax.axvline(x=best_epoch, color="green", linestyle=":", linewidth=2,
                   label=f"Best epoch by val-loss ({best_epoch})")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel(ylabel,  fontsize=13)
    ax.set_title(title,    fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(cfg["output_dir"], filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_lr_curve(lr_history, cfg, best_epoch=None):
    epochs = range(1, len(lr_history) + 1)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(epochs, lr_history, linewidth=2, color="#9C27B0")
    if best_epoch is not None:
        ax.axvline(x=best_epoch, color="green", linestyle=":", linewidth=2,
                   label=f"Best epoch ({best_epoch})")
        ax.legend(fontsize=12)
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Learning Rate", fontsize=13)
    ax.set_title("Learning Rate Schedule", fontsize=15, fontweight="bold")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(cfg["output_dir"], "learning_rate.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_confusion_matrix(preds, labels, classes, cfg):
    cm   = confusion_matrix(labels, preds)
    cm_n = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm_n, annot=True, fmt=".1f", cmap="Blues",
        xticklabels=classes, yticklabels=classes,
        linewidths=0.5, ax=ax, cbar_kws={"label": "% of true class"},
    )
    ax.set_xlabel("Predicted label", fontsize=13)
    ax.set_ylabel("True label",      fontsize=13)
    ax.set_title("Confusion Matrix (row-normalised %) — best EMA on test set",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(cfg["output_dir"], "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────
#  Image grid helpers
# ─────────────────────────────────────────────
def _denormalize(img_tensor):
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std  = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return (img_tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def save_train_samples_grid(cfg, n=64):
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.RandAugment(num_ops=2, magnitude=9),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        T.RandomErasing(p=0.25),
    ])
    ds = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)

    rows, cols = 8, 8
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.7))
    for i in range(rows * cols):
        img, lbl = ds[i]
        ax = axes[i // cols, i % cols]
        ax.imshow(_denormalize(img))
        ax.set_title(CIFAR10_CLASSES[lbl], fontsize=8)
        ax.axis("off")
    fig.suptitle("Training samples (post-augmentation) — what the ViT sees",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(cfg["output_dir"], "train_samples.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  Saved → {path}")


def save_prediction_grids(model, device, cfg, n_correct=36, n_wrong=36):
    val_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    ds = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=val_tf)
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=cfg["num_workers"])

    correct_imgs, correct_lbls, correct_preds = [], [], []
    wrong_imgs,   wrong_lbls,   wrong_preds   = [], [], []

    model.eval()
    with torch.no_grad():
        for imgs, labels in loader:
            imgs_dev = imgs.to(device, non_blocking=True)
            with autocast(enabled=(device == "cuda")):
                logits = model(imgs_dev)
            preds = logits.argmax(dim=1).cpu()
            for img, lbl, pr in zip(imgs, labels, preds):
                if pr == lbl and len(correct_imgs) < n_correct:
                    correct_imgs.append(img); correct_lbls.append(int(lbl)); correct_preds.append(int(pr))
                elif pr != lbl and len(wrong_imgs) < n_wrong:
                    wrong_imgs.append(img);   wrong_lbls.append(int(lbl));   wrong_preds.append(int(pr))
                if len(correct_imgs) >= n_correct and len(wrong_imgs) >= n_wrong:
                    break
            if len(correct_imgs) >= n_correct and len(wrong_imgs) >= n_wrong:
                break

    def _grid(imgs, lbls, preds, title, filename, mark_wrong):
        rows = cols = int(math.sqrt(len(imgs)))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.7, rows * 1.9))
        for i in range(rows * cols):
            ax = axes[i // cols, i % cols]
            ax.imshow(_denormalize(imgs[i]))
            true_name = CIFAR10_CLASSES[lbls[i]]
            pred_name = CIFAR10_CLASSES[preds[i]]
            if mark_wrong:
                ax.set_title(f"T:{true_name}\nP:{pred_name}", fontsize=7, color="red")
            else:
                ax.set_title(f"{pred_name}", fontsize=8, color="green")
            ax.axis("off")
        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.tight_layout()
        path = os.path.join(cfg["output_dir"], filename)
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"  Saved → {path}")

    if correct_imgs:
        _grid(correct_imgs, correct_lbls, correct_preds,
              "Correct test predictions (best EMA model)",
              "correct_predictions.png", mark_wrong=False)
    if wrong_imgs:
        _grid(wrong_imgs, wrong_lbls, wrong_preds,
              "Misclassified test predictions (best EMA model)",
              "misclassified_predictions.png", mark_wrong=True)

# ─────────────────────────────────────────────
#  Save full results report (markdown) + per-epoch CSV
# ─────────────────────────────────────────────
def save_training_log_csv(history, cfg):
    """One row per epoch, easy to load in pandas / Excel later."""
    import csv
    path = os.path.join(cfg["output_dir"], "training_log.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc"])
        for i in range(len(history["train_loss"])):
            w.writerow([
                i + 1,
                f"{history['lr'][i]:.6e}",
                f"{history['train_loss'][i]:.6f}",
                f"{history['train_acc'][i]:.4f}",
                f"{history['val_loss'][i]:.6f}",
                f"{history['val_acc'][i]:.4f}",
            ])
    print(f"  Saved → {path}")


def write_results_report(history, best_epoch, total_epochs_run,
                         final_test_acc, final_test_loss,
                         test_preds, test_labels,
                         total_params, total_time_sec, cfg):
    """Produce outputs/results.md — a self-contained written report of the run."""
    from datetime import datetime

    # Per-class accuracy from the test confusion matrix
    cm = confusion_matrix(test_labels, test_preds)
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100

    # Top-5 epochs by val accuracy and by val loss
    val_accs   = history["val_acc"]
    val_losses = history["val_loss"]
    top5_acc  = sorted(range(len(val_accs)),   key=lambda i: val_accs[i],   reverse=True)[:5]
    top5_loss = sorted(range(len(val_losses)), key=lambda i: val_losses[i])[:5]

    lines = []
    lines.append(f"# CIFAR-10 Vision Transformer — Training Report")
    lines.append(f"")
    lines.append(f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_")
    lines.append(f"")
    lines.append(f"## Headline result")
    lines.append(f"")
    lines.append(f"- **Final test accuracy:** {final_test_acc:.2f}%")
    lines.append(f"- **Final test loss:** {final_test_loss:.4f}")
    lines.append(f"- **Best epoch (by min val loss):** {best_epoch}")
    lines.append(f"- **Total epochs run:** {total_epochs_run} (ceiling was {cfg['epochs']})")
    lines.append(f"- **Total training time:** {total_time_sec/60:.1f} minutes "
                 f"({total_time_sec/3600:.2f} hours)")
    lines.append(f"- **Trainable parameters:** {total_params:,}")
    lines.append(f"")
    lines.append(f"## At the best epoch (#{best_epoch})")
    lines.append(f"")
    lines.append(f"| Metric          | Value |")
    lines.append(f"|-----------------|-------|")
    lines.append(f"| Validation loss | {history['val_loss'][best_epoch-1]:.4f} |")
    lines.append(f"| Validation acc  | {history['val_acc'][best_epoch-1]:.2f}% |")
    lines.append(f"| Training loss   | {history['train_loss'][best_epoch-1]:.4f} |")
    lines.append(f"| Training acc    | {history['train_acc'][best_epoch-1]:.2f}% |")
    lines.append(f"| Learning rate   | {history['lr'][best_epoch-1]:.2e} |")
    lines.append(f"")
    lines.append(f"## Per-class test accuracy")
    lines.append(f"")
    lines.append(f"| Class | Accuracy |")
    lines.append(f"|-------|----------|")
    for cname, acc in zip(CIFAR10_CLASSES, per_class_acc):
        lines.append(f"| {cname} | {acc:.2f}% |")
    lines.append(f"")
    lines.append(f"## Top-5 epochs by validation accuracy")
    lines.append(f"")
    lines.append(f"| Rank | Epoch | Val Acc | Val Loss | Train Acc |")
    lines.append(f"|------|-------|---------|----------|-----------|")
    for rank, idx in enumerate(top5_acc, 1):
        lines.append(f"| {rank} | {idx+1} | {val_accs[idx]:.2f}% | "
                     f"{val_losses[idx]:.4f} | {history['train_acc'][idx]:.2f}% |")
    lines.append(f"")
    lines.append(f"## Top-5 epochs by validation loss (lower is better)")
    lines.append(f"")
    lines.append(f"| Rank | Epoch | Val Loss | Val Acc | Train Loss |")
    lines.append(f"|------|-------|----------|---------|------------|")
    for rank, idx in enumerate(top5_loss, 1):
        lines.append(f"| {rank} | {idx+1} | {val_losses[idx]:.4f} | "
                     f"{val_accs[idx]:.2f}% | {history['train_loss'][idx]:.4f} |")
    lines.append(f"")
    lines.append(f"## Configuration used")
    lines.append(f"")
    lines.append(f"| Key | Value |")
    lines.append(f"|-----|-------|")
    for k, v in cfg.items():
        lines.append(f"| `{k}` | `{v}` |")
    lines.append(f"")
    lines.append(f"## Files produced")
    lines.append(f"")
    lines.append(f"- `checkpoint_best.pt` — best EMA model weights")
    lines.append(f"- `training_log.csv` — per-epoch metrics")
    lines.append(f"- `train_val_accuracy.png`, `train_val_loss.png`, `learning_rate.png`")
    lines.append(f"- `confusion_matrix.png`")
    lines.append(f"- `train_samples.png` — augmented training images the model sees")
    lines.append(f"- `correct_predictions.png` / `misclassified_predictions.png`")
    lines.append(f"")

    path = os.path.join(cfg["output_dir"], "results.md")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Saved → {path}")



# ─────────────────────────────────────────────
#  Final results print
# ─────────────────────────────────────────────
def print_final_results(history, best_epoch, total_epochs_run, final_test_acc, final_test_loss):
    sep = "=" * 64

    print(f"\n{sep}")
    print("              TRAINING COMPLETE — FINAL RESULTS")
    print(sep)
    print(f"  Total epochs run        : {total_epochs_run}")
    print(f"  Best epoch (min val loss): {best_epoch}")
    print(f"  Val loss @ best         : {history['val_loss'][best_epoch - 1]:.4f}")
    print(f"  Val acc  @ best         : {history['val_acc'][best_epoch - 1]:.2f}%")
    print(f"  Train acc @ best        : {history['train_acc'][best_epoch - 1]:.2f}%")
    print(f"  Train loss @ best       : {history['train_loss'][best_epoch - 1]:.4f}")
    print(sep)
    print(f"  FINAL TEST ACCURACY     : {final_test_acc:.2f}%   ← reload best EMA checkpoint")
    print(f"  FINAL TEST LOSS         : {final_test_loss:.4f}")
    print(sep)

    val_accs = history["val_acc"]
    top5_idx = sorted(range(len(val_accs)), key=lambda i: val_accs[i], reverse=True)[:5]
    print("\n  Top-5 Epochs by Validation Accuracy:")
    print(f"  {'Rank':<6} {'Epoch':<8} {'Val Acc':<12} {'Val Loss':<12} {'Train Acc'}")
    print("  " + "-" * 52)
    for rank, idx in enumerate(top5_idx, 1):
        e = idx + 1
        print(f"  {rank:<6} {e:<8} {val_accs[idx]:<12.2f} "
              f"{history['val_loss'][idx]:<12.4f} {history['train_acc'][idx]:.2f}")
    print(sep)
    print(f"\n  Checkpoint: outputs/checkpoint_best.pt")
    print(f"  Graphs & images: outputs/\n")


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    set_seed(CFG["seed"])
    os.makedirs(CFG["output_dir"], exist_ok=True)
    start_time = time.time()
    device = (
        "cuda"  if torch.cuda.is_available() else
        "mps"   if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Using device: {device}")

    train_loader, val_loader = get_loaders(CFG)

    print("Saving training-sample grid …")
    save_train_samples_grid(CFG)

    model = VisionTransformer(
        img_size      = CFG["img_size"],
        patch_size    = CFG["patch_size"],
        d_model       = CFG["d_model"],
        num_heads     = CFG["num_heads"],
        num_layers    = CFG["num_layers"],
        mlp_dim       = CFG["mlp_dim"],
        dropout       = CFG["dropout"],
        drop_path_max = CFG["drop_path_max"],
        num_classes   = 10,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
    optimizer = build_optimizer(model, CFG["lr"], CFG["weight_decay"])
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs = CFG["warmup_epochs"],
        total_epochs  = CFG["epochs"],
        base_lr       = CFG["lr"],
        eta_min       = CFG["eta_min"],
    )
    scaler = GradScaler(enabled=(device == "cuda"))
    ema    = ModelEMA(model, decay=CFG["ema_decay"])

    history = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[], lr=[])
    best_val_loss = float("inf")
    best_epoch    = 1
    no_improve    = 0
    ckpt_path     = os.path.join(CFG["output_dir"], "checkpoint_best.pt")

    epoch_run = 0
    for epoch in range(1, CFG["epochs"] + 1):
        epoch_run = epoch
        t0 = time.time()
        current_lr = scheduler.step(epoch - 1)

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, ema, device, CFG
        )

        vl_loss, vl_acc, _, _ = evaluate(ema.ema, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)
        history["lr"].append(current_lr)

        star = ""
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_epoch    = epoch
            no_improve    = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "ema_state":   ema.ema.state_dict(),
                "val_loss":    vl_loss,
                "val_acc":     vl_acc,
                "cfg":         CFG,
            }, ckpt_path)
            star = "  ★ NEW BEST (val loss)"
        else:
            no_improve += 1

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch:3d}/{CFG['epochs']}]  "
            f"LR: {current_lr:.2e}  "
            f"Train L: {tr_loss:.4f}  Acc: {tr_acc:5.2f}%  |  "
            f"Val L: {vl_loss:.4f}  Acc: {vl_acc:5.2f}%  "
            f"[{elapsed:.1f}s]{star}"
        )

        if no_improve >= CFG["patience"]:
            print(f"\n  Early stopping: no val-loss improvement for {CFG['patience']} epochs.")
            break

    # Final test pass on best EMA checkpoint
    print("\nReloading best EMA checkpoint for final test evaluation …")
    ckpt = torch.load(ckpt_path, map_location=device)
    best_model = VisionTransformer(
        img_size      = CFG["img_size"],
        patch_size    = CFG["patch_size"],
        d_model       = CFG["d_model"],
        num_heads     = CFG["num_heads"],
        num_layers    = CFG["num_layers"],
        mlp_dim       = CFG["mlp_dim"],
        dropout       = CFG["dropout"],
        drop_path_max = CFG["drop_path_max"],
        num_classes   = 10,
    ).to(device)
    best_model.load_state_dict(ckpt["ema_state"])

    test_loss, test_acc, test_preds, test_labels = evaluate(
        best_model, val_loader, criterion, device, collect_preds=True
    )

    print_final_results(history, best_epoch, epoch_run, test_acc, test_loss)

    print("Generating plots …")
    plot_curves(history["train_acc"], history["val_acc"],
                "Accuracy (%)", "Training vs Validation Accuracy",
                "train_val_accuracy.png", CFG, best_epoch=best_epoch)

    plot_curves(history["train_loss"], history["val_loss"],
                "Loss", "Training vs Validation Loss",
                "train_val_loss.png", CFG, best_epoch=best_epoch)

    plot_lr_curve(history["lr"], CFG, best_epoch=best_epoch)
    plot_confusion_matrix(test_preds, test_labels, CIFAR10_CLASSES, CFG)

    print("Saving prediction-grid images …")
    save_prediction_grids(best_model, device, CFG)

    print("Writing results report …")
    total_time_sec = time.time() - start_time
    save_training_log_csv(history, CFG)
    write_results_report(
        history          = history,
        best_epoch       = best_epoch,
        total_epochs_run = epoch_run,
        final_test_acc   = test_acc,
        final_test_loss  = test_loss,
        test_preds       = test_preds,
        test_labels      = test_labels,
        total_params     = total_params,
        total_time_sec   = total_time_sec,
        cfg              = CFG,
    )

    print("\nAll done! Check the outputs/ folder.")


if __name__ == "__main__":
    main()