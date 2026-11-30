"""PyTorch Dataset and DataLoader builders for SAR oil-spill segmentation."""

import random
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.transforms import get_eval_transform, get_train_transform


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class OilSpillDataset(Dataset):
    """Paired SAR image and binary oil-spill mask dataset."""

    def __init__(
        self,
        root_dir: str | Path,
        split: str,
        transform: Optional[Callable] = None,
        return_filename: bool = False,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_dir = self.root_dir / split / "images"
        self.mask_dir = self.root_dir / split / "masks"
        self.transform = transform
        self.return_filename = return_filename

        if not self.image_dir.is_dir() or not self.mask_dir.is_dir():
            raise FileNotFoundError(
                f"Expected '{self.image_dir}' and '{self.mask_dir}' directories."
            )

        image_files = sorted(f.name for f in self.image_dir.iterdir() if f.is_file())
        mask_files = sorted(f.name for f in self.mask_dir.iterdir() if f.is_file())
        if image_files != mask_files:
            raise ValueError(
                f"Mismatch between images ({len(image_files)}) and masks ({len(mask_files)}) in '{split}'."
            )
        if not image_files:
            raise ValueError(f"No samples found in '{self.image_dir}'.")

        self.filenames = image_files

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        fname = self.filenames[idx]
        with Image.open(self.image_dir / fname) as im:
            image = np.array(im.convert("RGB"), dtype=np.uint8)
        with Image.open(self.mask_dir / fname) as mk:
            # Masks can be stored as 'L' or 'RGB' with {0, 255} or anti-aliased edges;
            # convert to single-channel grayscale and threshold at 127 -> {0.0, 1.0}.
            mask_gray = np.array(mk.convert("L"), dtype=np.uint8)
        mask = (mask_gray > 127).astype(np.float32)

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image_t = augmented["image"]
            mask_t = augmented["mask"]
        else:
            image_t = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask_t = torch.from_numpy(mask)

        if mask_t.ndim == 2:
            mask_t = mask_t.unsqueeze(0)
        mask_t = mask_t.float()

        if self.return_filename:
            return image_t, mask_t, fname
        return image_t, mask_t


def build_dataloaders(
    data_dir: str | Path = "data",
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 256,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create deterministic train, validation, and test DataLoaders."""
    train_ds = OilSpillDataset(
        data_dir, "train", transform=get_train_transform(image_size)
    )
    val_ds = OilSpillDataset(
        data_dir, "val", transform=get_eval_transform(image_size)
    )
    test_ds = OilSpillDataset(
        data_dir, "test", transform=get_eval_transform(image_size), return_filename=True
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    common_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": _seed_worker,
    }

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        drop_last=True,
        generator=generator,
        **common_kwargs,
    )
    val_loader = DataLoader(val_ds, shuffle=False, **common_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **common_kwargs)
    return train_loader, val_loader, test_loader
