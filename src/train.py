"""GPU-accelerated training script for SAR oil-spill segmentation."""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.dataset import build_dataloaders
from src.losses import BCEDiceLoss
from src.metrics import SegmentationMetrics
from src.model import build_model


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_sanity_check(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> None:
    """Run a single-batch forward/backward GPU sanity check and print diagnostics."""
    model.train()
    images, masks = next(iter(loader))

    unique_vals = torch.unique(masks)
    assert torch.all((unique_vals == 0.0) | (unique_vals == 1.0)), (
        f"Expected binary masks in {{0, 1}}, got {unique_vals.tolist()}"
    )

    images = images.to(device, non_blocking=True)
    masks = masks.to(device, non_blocking=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        logits = model(images)
        loss = criterion(logits, masks)

    assert logits.shape == masks.shape, f"Shape mismatch: {logits.shape} vs {masks.shape}"
    assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    probs = torch.sigmoid(logits.detach())
    print("=== 1-Batch GPU Sanity Check Passed ===")
    print(f"Device:        {device}")
    print(f"Input shape:   {tuple(images.shape)} ({images.dtype})")
    print(f"Mask shape:    {tuple(masks.shape)} ({masks.dtype}), unique={unique_vals.tolist()}")
    print(f"Logits shape:  {tuple(logits.shape)} ({logits.dtype})")
    print(f"Probs range:   [{probs.min().item():.4f}, {probs.max().item():.4f}]")
    print(f"Initial loss:  {loss.item():.4f}")
    if device.type == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_resv = torch.cuda.max_memory_reserved(device) / (1024**2)
        print(f"Peak VRAM:     {peak_alloc:.1f} MB allocated / {peak_resv:.1f} MB reserved")


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    grad_accum: int,
) -> float:
    """Train for one epoch with AMP mixed precision and gradient accumulation."""
    model.train()
    running_loss = 0.0
    num_batches = len(loader)
    use_cuda = device.type == "cuda"

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc="Train", leave=False)
    for step, (images, masks) in enumerate(pbar, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(images)
            raw_loss = criterion(logits, masks)
            loss = raw_loss / grad_accum

        scaler.scale(loss).backward()

        if step % grad_accum == 0 or step == num_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += raw_loss.item()
        pbar.set_postfix(loss=f"{raw_loss.item():.4f}")

    return running_loss / max(num_batches, 1)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate model on validation DataLoader and return loss + metrics."""
    model.eval()
    running_loss = 0.0
    metrics = SegmentationMetrics(threshold=threshold)
    use_cuda = device.type == "cuda"

    for images, masks in tqdm(loader, desc="Val  ", leave=False):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(images)
            loss = criterion(logits, masks)

        running_loss += loss.item()
        metrics.update(logits, masks)

    results = metrics.compute()
    results["loss"] = running_loss / max(len(loader), 1)
    return results


def plot_training_curves(history: List[Dict[str, float]], out_path: Path) -> None:
    """Plot and save training/validation loss, IoU, Dice, and Precision/Recall curves."""
    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o", ms=3)
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s", ms=3)
    axes[0].set_title("BCE + Dice Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_iou"] for h in history], label="Val IoU", color="tab:green", marker="o", ms=3)
    axes[1].plot(epochs, [h["val_dice"] for h in history], label="Val Dice", color="tab:blue", marker="s", ms=3)
    axes[1].set_title("Validation IoU & Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, [h["val_precision"] for h in history], label="Precision", color="tab:orange", marker="o", ms=3)
    axes[2].plot(epochs, [h["val_recall"] for h in history], label="Recall", color="tab:red", marker="s", ms=3)
    axes[2].plot(epochs, [h["val_accuracy"] for h in history], label="Accuracy", color="tab:purple", linestyle="--")
    axes[2].set_title("Validation Precision / Recall / Acc")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAR Oil Spill Segmentation U-Net")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--sanity-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_loader, val_loader, _ = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        seed=args.seed,
    )

    model = build_model(
        encoder_name=args.encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(device)
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)

    if args.sanity_check:
        run_sanity_check(model, train_loader, criterion, device)
        return

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = model_dir / "best_model.pth"

    best_iou = -1.0
    epochs_without_improve = 0
    history: List[Dict[str, float]] = []

    print(
        f"Training {args.encoder}-UNet on {device} | "
        f"train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, "
        f"batch={args.batch_size}x{args.grad_accum}, epochs={args.epochs}"
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, args.grad_accum
        )
        val_stats = validate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.perf_counter() - t0

        current_lr = optimizer.param_groups[0]["lr"]
        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_loss,
            "val_loss": val_stats["loss"],
            "val_iou": val_stats["iou"],
            "val_dice": val_stats["dice"],
            "val_precision": val_stats["precision"],
            "val_recall": val_stats["recall"],
            "val_accuracy": val_stats["accuracy"],
            "epoch_sec": elapsed,
        }
        history.append(record)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:5.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_stats['loss']:.4f} | "
            f"IoU={val_stats['iou']:.4f} | Dice={val_stats['dice']:.4f} | "
            f"P={val_stats['precision']:.4f} | R={val_stats['recall']:.4f}"
        )

        if val_stats["iou"] > best_iou:
            best_iou = val_stats["iou"]
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_stats,
                    "config": {
                        "encoder_name": args.encoder,
                        "in_channels": 3,
                        "classes": 1,
                        "image_size": args.image_size,
                    },
                },
                best_ckpt_path,
            )
            print(f"  -> Saved new best checkpoint (val_IoU={best_iou:.4f})")
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs (patience={args.patience}).")
                break

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    plot_training_curves(history, output_dir / "training_curves.png")
    print(f"Training complete. Best val IoU: {best_iou:.4f}. Saved curves to {output_dir / 'training_curves.png'}.")


if __name__ == "__main__":
    main()
