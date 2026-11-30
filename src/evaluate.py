"""Held-out test evaluation, inference helpers, and visual comparison grid."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.dataset import build_dataloaders
from src.metrics import SegmentationMetrics
from src.model import load_checkpoint
from src.transforms import get_eval_transform


def create_red_overlay(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a translucent red mask overlay onto an RGB uint8 image."""
    overlay = image_rgb.astype(np.float32).copy()
    mask_bool = binary_mask.astype(bool)
    red = np.array([255.0, 40.0, 40.0], dtype=np.float32)
    overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * red
    return np.clip(overlay, 0, 255).astype(np.uint8)


@torch.no_grad()
def predict_single_image(
    model: torch.nn.Module,
    image_rgb: np.ndarray,
    device: torch.device,
    image_size: int = 256,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run model inference on a single uint8 RGB image and return (probs, binary_mask)."""
    orig_h, orig_w = image_rgb.shape[:2]
    transform = get_eval_transform(image_size)
    tensor = transform(image=image_rgb)["image"].unsqueeze(0).to(device)

    use_cuda = device.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_cuda):
        logits = model(tensor)
    probs = torch.sigmoid(logits.float()).squeeze().cpu().numpy()

    if probs.shape != (orig_h, orig_w):
        probs_img = Image.fromarray((probs * 255.0).astype(np.uint8))
        probs_img = probs_img.resize((orig_w, orig_h), resample=Image.BILINEAR)
        probs = np.array(probs_img, dtype=np.float32) / 255.0

    binary_mask = (probs >= threshold).astype(np.uint8)
    return probs, binary_mask


def save_comparison_grid(
    samples: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Save 4-column visual grid: Original | Ground Truth | Predicted Mask | Red Overlay."""
    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Original SAR", "Ground Truth", "Predicted Mask", "Red Overlay"]
    for row, (fname, img, gt_mask, pred_mask) in enumerate(samples):
        overlay = create_red_overlay(img, pred_mask, alpha=0.45)
        panels = [img, gt_mask * 255, pred_mask * 255, overlay]
        cmaps = [None, "gray", "gray", None]

        for col in range(4):
            ax = axes[row, col]
            ax.imshow(panels[col], cmap=cmaps[col], vmin=0, vmax=255 if cmaps[col] else None)
            ax.axis("off")
            if row == 0:
                ax.set_title(col_titles[col], fontsize=12, fontweight="bold")
            if col == 0:
                ax.text(
                    4, 18, fname, color="yellow", fontsize=9,
                    bbox=dict(facecolor="black", alpha=0.65, pad=2),
                )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def evaluate_test_set(
    checkpoint_path: str | Path = "models/best_model.pth",
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs",
    threshold: float = 0.5,
    batch_size: int = 16,
    num_workers: int = 2,
    num_vis: int = 8,
) -> Dict[str, Dict[str, float]]:
    """Evaluate checkpoint on held-out test set and save metrics + visual grid."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device)
    image_size = ckpt.get("config", {}).get("image_size", 256)

    _, _, test_loader = build_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
    )

    overall_metrics = SegmentationMetrics(threshold=threshold)
    sensor_metrics = {
        "palsar": SegmentationMetrics(threshold=threshold),
        "sentinel": SegmentationMetrics(threshold=threshold),
    }

    candidate_records: List[Tuple[str, float]] = []
    use_cuda = device.type == "cuda"

    for images, masks, fnames in tqdm(test_loader, desc="Test "):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(images)

        overall_metrics.update(logits, masks)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        masks_np = masks.cpu().numpy()

        for i, fname in enumerate(fnames):
            sensor = fname.split("_")[0]
            if sensor in sensor_metrics:
                sensor_metrics[sensor].update(logits[i : i + 1], masks[i : i + 1])
            fg_frac = float(masks_np[i, 0].mean())
            if 0.03 <= fg_frac <= 0.65:
                candidate_records.append((fname, fg_frac))

    results = {
        "overall": overall_metrics.compute(),
        "palsar": sensor_metrics["palsar"].compute(),
        "sentinel": sensor_metrics["sentinel"].compute(),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "test_samples": len(test_loader.dataset),
        "threshold": threshold,
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Pick balanced visual samples across PALSAR & Sentinel-1
    palsar_cands = [f for f, _ in candidate_records if f.startswith("palsar_")]
    sentinel_cands = [f for f, _ in candidate_records if f.startswith("sentinel_")]
    half = num_vis // 2
    selected_names = palsar_cands[:half] + sentinel_cands[: num_vis - half]
    if len(selected_names) < num_vis:
        selected_names = test_loader.dataset.filenames[:num_vis]

    vis_samples = []
    data_root = Path(data_dir) / "test"
    for fname in selected_names:
        with Image.open(data_root / "images" / fname) as im:
            img_rgb = np.array(im.convert("RGB"), dtype=np.uint8)
        with Image.open(data_root / "masks" / fname) as mk:
            gt_mask = (np.array(mk.convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
        _, pred_mask = predict_single_image(
            model, img_rgb, device, image_size=image_size, threshold=threshold
        )
        vis_samples.append((fname, img_rgb, gt_mask, pred_mask))

    save_comparison_grid(vis_samples, output_path / "test_predictions_grid.png")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Oil Spill Segmentation Model")
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-vis", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = evaluate_test_set(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        threshold=args.threshold,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_vis=args.num_vis,
    )
    print("=== Held-Out Test Set Evaluation ===")
    for key in ["overall", "palsar", "sentinel"]:
        m = results[key]
        print(
            f"{key.upper():8s} | Acc={m['accuracy']:.4f} | IoU={m['iou']:.4f} | "
            f"Dice={m['dice']:.4f} | P={m['precision']:.4f} | R={m['recall']:.4f}"
        )


if __name__ == "__main__":
    main()
