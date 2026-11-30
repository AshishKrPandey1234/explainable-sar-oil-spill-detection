"""Oil Spill Semantic Segmentation package."""

import os
from pathlib import Path

_LOCAL_HF_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "huggingface"
if _LOCAL_HF_CACHE.exists():
    os.environ.setdefault("HF_HOME", str(_LOCAL_HF_CACHE))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
