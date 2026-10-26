"""BloodMNIST loading.

Source: MedMNIST v2 (Yang et al., Scientific Data 2023), BloodMNIST subset,
CC BY 4.0. The images are downloaded on first use into data/raw/ and are never
committed to the repository.

The whole split fits in memory (about 17k images of 3x28x28), so I keep it as
tensors instead of going through PIL on every batch. On a 4-core CPU this is
the difference between a data-bound and a compute-bound training loop.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
SPLITS = ("train", "val", "test")


def load_split_arrays(split: str, root: Path = DEFAULT_ROOT) -> tuple[np.ndarray, np.ndarray]:
    """Return (images uint8 [N,28,28,3], labels int64 [N])."""
    if split not in SPLITS:
        raise ValueError(f"unknown split '{split}', expected one of {SPLITS}")
    from medmnist import BloodMNIST  # imported lazily: heavy, only needed here

    root.mkdir(parents=True, exist_ok=True)
    ds = BloodMNIST(split=split, download=True, root=str(root), size=28)
    return ds.imgs, ds.labels.reshape(-1).astype(np.int64)


def to_tensor_dataset(images: np.ndarray, labels: np.ndarray) -> TensorDataset:
    """uint8 HWC -> float CHW in [-1, 1]."""
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
    y = torch.from_numpy(labels)
    return TensorDataset(x, y)
