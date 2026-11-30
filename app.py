"""Streamlit web application for real-time SAR oil-spill segmentation."""

import io
import os
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
import matplotlib.cm as cm
import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.evaluate import create_red_overlay, predict_single_image
from src.model import load_checkpoint

CHECKPOINT_PATH = Path("models/best_model.pth")
SAMPLE_IMAGES_DIR = Path("samples") if Path("samples").is_dir() else Path("data/test/images")
SAMPLE_MASKS_DIR = Path("samples/masks") if Path("samples/masks").is_dir() else Path("data/test/masks")


def _get_weight_url() -> str:
    """Read MODEL_WEIGHT_URL from Streamlit secrets or environment variables."""
    try:
        if "MODEL_WEIGHT_URL" in st.secrets:
            return str(st.secrets["MODEL_WEIGHT_URL"]).strip()
    except Exception:
        pass
    return os.environ.get("MODEL_WEIGHT_URL", "").strip()


def _ensure_checkpoint_exists() -> None:
    """Download checkpoint if missing locally and a valid URL is configured."""
    if CHECKPOINT_PATH.exists():
        return

    weight_url = _get_weight_url()
    if not weight_url:
        return

    import urllib.request

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = CHECKPOINT_PATH.with_suffix(".pth.part")
    try:
        with st.spinner("Downloading model weights from Hugging Face..."):
            urllib.request.urlretrieve(weight_url, tmp_path)
            tmp_path.replace(CHECKPOINT_PATH)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download checkpoint from MODEL_WEIGHT_URL: {exc}") from exc


@st.cache_resource
def get_model_and_device() -> Tuple[torch.nn.Module, dict, torch.device]:
    """Load trained segmentation checkpoint once per session."""
    _ensure_checkpoint_exists()
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{CHECKPOINT_PATH}'. Run 'python -m src.train' first."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(CHECKPOINT_PATH, device)
    return model, ckpt, device


def classify_severity(coverage_pct: float) -> Tuple[str, str]:
    """Map oil-spill coverage percentage to a clear operational severity tier."""
    if coverage_pct == 0.0:
        return "None (Clean Water)", "normal"
    if coverage_pct < 1.0:
        return "Trace (< 1%)", "normal"
    if coverage_pct < 5.0:
        return "Low (1% - 5%)", "off"
    if coverage_pct < 20.0:
        return "Moderate (5% - 20%)", "inverse"
    return "Severe (> 20%)", "inverse"


def array_to_png_bytes(arr: np.ndarray) -> bytes:
    """Encode an RGB or grayscale uint8 NumPy array into PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def render_heatmap_rgb(probs: np.ndarray) -> np.ndarray:
    """Convert [0, 1] probability map into an RGB uint8 heatmap using inferno."""
    colored = matplotlib.colormaps["inferno"](np.clip(probs, 0.0, 1.0))[..., :3]
    return (colored * 255.0).astype(np.uint8)


def list_sample_images(limit_per_sensor: int = 12) -> list[str]:
    """Return balanced test filenames from PALSAR and Sentinel-1 for quick testing."""
    if not SAMPLE_IMAGES_DIR.is_dir():
        return []
    files = sorted(f.name for f in SAMPLE_IMAGES_DIR.iterdir() if f.is_file())
    palsar = [f for f in files if f.startswith("palsar_")][:limit_per_sensor]
    sentinel = [f for f in files if f.startswith("sentinel_")][:limit_per_sensor]
    return palsar + sentinel


def main() -> None:
    st.set_page_config(
        page_title="SAR Oil Spill Segmentation",
        page_icon="🛰️",
        layout="wide",
    )

    st.title("🛰️ Marine Oil Spill Detection from Satellite SAR Imagery")
    st.caption(
        "Real-time semantic segmentation powered by a ResNet34-UNet trained on PALSAR & Sentinel-1 SAR imagery."
    )

    try:
        model, ckpt, device = get_model_and_device()
    except (FileNotFoundError, RuntimeError) as exc:
        st.error(str(exc))
        st.stop()

    config = ckpt.get("config", {})
    image_size = int(config.get("image_size", 256))
    val_metrics = ckpt.get("val_metrics", {})

    with st.sidebar:
        st.header("Inference Controls")
        threshold = st.slider(
            "Detection Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Minimum predicted probability required to classify a pixel as oil spill.",
        )
        overlay_alpha = st.slider(
            "Overlay Opacity",
            min_value=0.15,
            max_value=0.85,
            value=0.45,
            step=0.05,
        )

        st.divider()
        st.subheader("Image Source")
        input_mode = st.radio(
            "Select input mode",
            options=["Quick-Try Test Sample", "Upload SAR Image"],
            index=0,
        )

        selected_sample: Optional[str] = None
        uploaded_file = None
        if input_mode == "Quick-Try Test Sample":
            sample_names = list_sample_images()
            if sample_names:
                selected_sample = st.selectbox("Held-out test sample", sample_names)
            else:
                st.warning(f"No test samples found in {SAMPLE_IMAGES_DIR}.")
        else:
            uploaded_file = st.file_uploader(
                "Upload a satellite/SAR image",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
            )

        st.divider()
        st.subheader("Model Diagnostics")
        st.write(f"**Architecture:** `{config.get('encoder_name', 'resnet34')}-UNet`")
        st.write(f"**Device:** `{str(device).upper()}`")
        st.write(f"**Best Epoch:** `{ckpt.get('epoch', 'N/A')}`")
        if val_metrics:
            st.write(f"**Val IoU:** `{val_metrics.get('iou', 0.0):.4f}`")
            st.write(f"**Val Dice:** `{val_metrics.get('dice', 0.0):.4f}`")

    image_rgb: Optional[np.ndarray] = None
    gt_mask: Optional[np.ndarray] = None
    image_label = "uploaded_image.png"

    if input_mode == "Quick-Try Test Sample" and selected_sample is not None:
        image_label = selected_sample
        with Image.open(SAMPLE_IMAGES_DIR / selected_sample) as im:
            image_rgb = np.array(im.convert("RGB"), dtype=np.uint8)
        gt_path = SAMPLE_MASKS_DIR / selected_sample
        if gt_path.exists():
            with Image.open(gt_path) as mk:
                gt_mask = (np.array(mk.convert("L"), dtype=np.uint8) > 127).astype(np.uint8)
    elif uploaded_file is not None:
        image_label = uploaded_file.name
        with Image.open(uploaded_file) as im:
            image_rgb = np.array(im.convert("RGB"), dtype=np.uint8)

    if image_rgb is None:
        st.info("Upload a SAR image or choose a held-out test sample from the sidebar to run inference.")
        return

    probs, binary_mask = predict_single_image(
        model=model,
        image_rgb=image_rgb,
        device=device,
        image_size=image_size,
        threshold=threshold,
    )
    overlay_rgb = create_red_overlay(image_rgb, binary_mask, alpha=overlay_alpha)
    heatmap_rgb = render_heatmap_rgb(probs)

    total_pixels = int(binary_mask.size)
    spill_pixels = int(binary_mask.sum())
    coverage_pct = 100.0 * spill_pixels / max(total_pixels, 1)
    peak_prob = float(probs.max())
    severity_label, _ = classify_severity(coverage_pct)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Spill Coverage", f"{coverage_pct:.2f}%")
    m2.metric("Severity Level", severity_label)
    m3.metric("Peak Probability", f"{peak_prob:.3f}")
    m4.metric("Spill Pixels", f"{spill_pixels:,} / {total_pixels:,}")

    if gt_mask is not None:
        inter = int(np.logical_and(binary_mask == 1, gt_mask == 1).sum())
        union = int(np.logical_or(binary_mask == 1, gt_mask == 1).sum())
        gt_sum = int(gt_mask.sum())
        pred_sum = int(binary_mask.sum())
        img_iou = inter / union if union > 0 else 1.0
        img_dice = (2.0 * inter) / (gt_sum + pred_sum) if (gt_sum + pred_sum) > 0 else 1.0
        st.caption(
            f"Test Sample `{image_label}` vs. Ground Truth — "
            f"**Sample IoU:** `{img_iou:.4f}` | **Sample Dice:** `{img_dice:.4f}` | "
            f"**GT Coverage:** `{100.0 * gt_sum / total_pixels:.2f}%`"
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.subheader("Original SAR")
        st.image(image_rgb, width="stretch")
    with c2:
        st.subheader("Probability Heatmap")
        st.image(heatmap_rgb, width="stretch")
    with c3:
        st.subheader("Predicted Mask")
        st.image(binary_mask * 255, width="stretch")
    with c4:
        st.subheader("Red Spill Overlay")
        st.image(overlay_rgb, width="stretch")

    if gt_mask is not None:
        with st.expander("View Ground Truth Mask", expanded=False):
            st.image(gt_mask * 255, caption=f"Ground Truth ({image_label})", width=300)

    stem = Path(image_label).stem
    d1, d2, _ = st.columns([1, 1, 2])
    with d1:
        st.download_button(
            label="Download Binary Mask (PNG)",
            data=array_to_png_bytes((binary_mask * 255).astype(np.uint8)),
            file_name=f"{stem}_mask.png",
            mime="image/png",
        )
    with d2:
        st.download_button(
            label="Download Red Overlay (PNG)",
            data=array_to_png_bytes(overlay_rgb),
            file_name=f"{stem}_overlay.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()