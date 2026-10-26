"""J0 feasibility probe: how long does one local epoch take on this CPU,
with plain SGD and with DP-SGD (Opacus)?

The answer sets the size of every later sweep, so it is measured, not guessed.
One "client" here is a random subset of the BloodMNIST train split with the
average size a hospital gets when the split is divided by 20.

Usage:
    python scripts/feasibility_probe.py --repeats 5 --out results/j0_feasibility.json
"""

import argparse
import json
import platform
import statistics
import time
import warnings
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from fldp.data import load_split_arrays, to_tensor_dataset
from fldp.federation import runtime_info
from fldp.model import SmallCNN, count_parameters
from fldp.training import resolve_device

NUM_CLIENTS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.05
NOISE_MULTIPLIER = 1.0  # timing barely depends on it, any value > 0 works
MAX_GRAD_NORM = 1.0


def run_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer) -> float:
    loss_fn = nn.CrossEntropyLoss()
    device = next(model.parameters()).device
    model.train()
    start = time.perf_counter()
    for x, y in loader:
        if len(y) == 0:  # Poisson sampling can produce an empty batch
            continue
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()  # GPU calls are async: stop the clock only when the work is done
    return time.perf_counter() - start


def time_plain(client_ds, repeats: int, seed: int, device: torch.device) -> list[float]:
    torch.manual_seed(seed)
    model = SmallCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(client_ds, batch_size=BATCH_SIZE, shuffle=True)
    run_one_epoch(model, loader, opt)  # warm-up, not counted
    return [run_one_epoch(model, loader, opt) for _ in range(repeats)]


def time_dp(client_ds, repeats: int, seed: int, device: torch.device) -> list[float]:
    from opacus import PrivacyEngine

    torch.manual_seed(seed)
    model = SmallCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    loader = DataLoader(client_ds, batch_size=BATCH_SIZE, shuffle=True)
    engine = PrivacyEngine(accountant="rdp")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # secure_mode warning, irrelevant for timing
        model, opt, loader = engine.make_private(
            module=model,
            optimizer=opt,
            data_loader=loader,
            noise_multiplier=NOISE_MULTIPLIER,
            max_grad_norm=MAX_GRAD_NORM,
        )
    run_one_epoch(model, loader, opt)
    return [run_one_epoch(model, loader, opt) for _ in range(repeats)]


def summarize(samples: list[float]) -> dict:
    return {
        "mean_s": statistics.mean(samples),
        "std_s": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "samples_s": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or auto")
    parser.add_argument("--out", type=Path, default=Path("results/j0_feasibility.json"))
    args = parser.parse_args()
    device = resolve_device(args.device)

    images, labels = load_split_arrays("train")
    full = to_tensor_dataset(images, labels)
    client_size = len(full) // NUM_CLIENTS
    gen = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(len(full), generator=gen)[:client_size].tolist()
    client_ds = Subset(full, idx)

    plain = summarize(time_plain(client_ds, args.repeats, args.seed, device))
    dp = summarize(time_dp(client_ds, args.repeats, args.seed, device))

    report = {
        "cpu": platform.processor(),
        **runtime_info(device),
        "model_parameters": count_parameters(SmallCNN()),
        "train_split_size": len(full),
        "client_size": client_size,
        "batch_size": BATCH_SIZE,
        "repeats": args.repeats,
        "epoch_plain": plain,
        "epoch_dp": dp,
        "dp_slowdown": dp["mean_s"] / plain["mean_s"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

    print(f"device          : {report['device']} {report.get('gpu', '')}")
    print(f"parameters      : {report['model_parameters']}")
    print(f"client size     : {client_size} images, batch {BATCH_SIZE}")
    print(f"epoch plain SGD : {plain['mean_s']:.3f} +/- {plain['std_s']:.3f} s (n={args.repeats})")
    print(f"epoch DP-SGD    : {dp['mean_s']:.3f} +/- {dp['std_s']:.3f} s (n={args.repeats})")
    print(f"DP slowdown     : x{report['dp_slowdown']:.2f}")


if __name__ == "__main__":
    main()
