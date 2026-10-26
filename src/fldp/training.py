"""Training and evaluation loops shared by the Flower clients and the
baselines, so FedAvg and the centralized/local references differ only in
who sees which data, never in how a step is taken.

The loops follow the model: batches are moved to whatever device the model
lives on, so the same code runs on my laptop CPU and on a Kaggle GPU."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

EVAL_BATCH_SIZE = 512


def resolve_device(name: str = "auto") -> torch.device:
    """'auto' picks CUDA when present. cuDNN is pinned to deterministic
    kernels: the model is tiny, so reproducibility costs almost nothing."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return device


def _device_of(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


@dataclass(frozen=True)
class EvalResult:
    loss: float
    accuracy: float
    num_examples: int


def train_epochs(model: nn.Module, loader: DataLoader, epochs: int, lr: float) -> float:
    """Plain SGD; returns the mean training loss over the last epoch."""
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    device = _device_of(model)
    model.train()
    last_epoch_loss = float("nan")
    for _ in range(epochs):
        total, seen = 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            seen += len(y)
        last_epoch_loss = total / max(seen, 1)
    return last_epoch_loss


@torch.no_grad()
def evaluate(model: nn.Module, dataset: Dataset) -> EvalResult:
    if len(dataset) == 0:
        raise ValueError("cannot evaluate on an empty dataset")
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    device = _device_of(model)
    model.eval()
    total_loss, correct = 0.0, 0
    for x, y in DataLoader(dataset, batch_size=EVAL_BATCH_SIZE):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item()
        correct += (logits.argmax(1) == y).sum().item()
    n = len(dataset)
    return EvalResult(loss=total_loss / n, accuracy=correct / n, num_examples=n)


def seeded_loader(dataset: Dataset, batch_size: int, seed: int) -> DataLoader:
    """Shuffling loader whose order depends only on `seed`, so a client gives
    the same update whatever Ray worker it lands on."""
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=gen)
