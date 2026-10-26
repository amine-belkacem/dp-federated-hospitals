"""Small CNN used by every hospital.

GroupNorm instead of BatchNorm on purpose: BatchNorm mixes statistics across
the samples of a batch, so a per-sample gradient no longer depends on one
sample only. DP-SGD needs that independence, and Opacus rejects BatchNorm.
"""

import torch
from torch import nn

NUM_CLASSES = 8  # BloodMNIST
GROUPS = 8


def _block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.GroupNorm(min(GROUPS, out_ch), out_ch),
        nn.ReLU(),
    )


class SmallCNN(nn.Module):
    """3x28x28 -> 8 logits, about 57k parameters."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _block(3, 32),
            nn.MaxPool2d(2),  # 14x14
            _block(32, 64),
            nn.MaxPool2d(2),  # 7x7
            _block(64, 64),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.flatten(self.features(x), 1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
