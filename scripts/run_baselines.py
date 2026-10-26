"""Reference points for FedAvg, with the same model, optimizer and number of
passes over the data (one local epoch per round <-> one epoch here).

  centralized : all 11,959 training images pooled in one place. Upper bound,
                and exactly what privacy rules forbid.
  local       : each hospital trains alone on its own images. Lower bound,
                what a hospital gets if it refuses to collaborate.

Both are evaluated per hospital on the same local test sets as FedAvg.

Usage:
    python scripts/run_baselines.py centralized --seed 0 --epochs 50 --alphas 100 1 0.3 0.1 --out results/j1/centralized_s0.json
    python scripts/run_baselines.py local --alpha 0.3 --seed 0 --epochs 50 --out results/j1/local_a0.3_s0.json
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import Subset

from fldp.federation import FedConfig, dataset_split, get_partition, runtime_info
from fldp.model import SmallCNN
from fldp.training import evaluate, resolve_device, seeded_loader, train_epochs

EVAL_EVERY = 5


def run_centralized(seed: int, epochs: int, alphas: list[float], cfg: FedConfig, device: torch.device) -> dict:
    train_set, test_set = dataset_split("train"), dataset_split("test")
    torch.manual_seed(seed)
    model = SmallCNN().to(device)
    log = {"seed": seed, "epochs": epochs, "global_accuracy": [evaluate(model, test_set).accuracy], "epoch_time_s": []}
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_epochs(model, seeded_loader(train_set, cfg.batch_size, seed * 1_000_003 + epoch), 1, cfg.lr)
        log["epoch_time_s"].append(time.perf_counter() - start)
        log["global_accuracy"].append(evaluate(model, test_set).accuracy)

    # Same final model, scored on each hospital's local test set for each split.
    log["per_client_accuracy"] = {}
    for alpha in alphas:
        part = get_partition(cfg.num_clients, alpha, seed)
        log["per_client_accuracy"][str(alpha)] = [
            evaluate(model, Subset(test_set, idx.tolist())).accuracy for idx in part.test
        ]
    return log


def run_local(alpha: float, seed: int, epochs: int, cfg: FedConfig, device: torch.device) -> dict:
    train_set, test_set = dataset_split("train"), dataset_split("test")
    part = get_partition(cfg.num_clients, alpha, seed)
    checkpoints = [e for e in range(0, epochs + 1) if e % EVAL_EVERY == 0 or e == epochs]
    curves = []
    for pid in range(cfg.num_clients):
        tr = Subset(train_set, part.train[pid].tolist())
        te = Subset(test_set, part.test[pid].tolist())
        torch.manual_seed(seed * 1_000_003 + pid)
        model = SmallCNN().to(device)
        curve = [evaluate(model, te).accuracy]
        for epoch in range(1, epochs + 1):
            train_epochs(model, seeded_loader(tr, cfg.batch_size, seed * 1_000_003 + epoch * 1_009 + pid), 1, cfg.lr)
            if epoch in checkpoints:
                curve.append(evaluate(model, te).accuracy)
        curves.append(curve)
    return {
        "alpha": alpha,
        "seed": seed,
        "epochs": epochs,
        "checkpoints": checkpoints,
        "per_client_accuracy": curves,  # [client][checkpoint]
        "train_sizes": [len(t) for t in part.train],
        "test_sizes": [len(t) for t in part.test],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["centralized", "local"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--alpha", type=float, help="partition for 'local'")
    parser.add_argument("--alphas", type=float, nargs="*", default=[], help="partitions scored by 'centralized'")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg = FedConfig()
    device = resolve_device(args.device)
    start = time.perf_counter()
    if args.kind == "centralized":
        log = run_centralized(args.seed, args.epochs, args.alphas, cfg, device)
    else:
        if args.alpha is None:
            parser.error("'local' needs --alpha")
        log = run_local(args.alpha, args.seed, args.epochs, cfg, device)
    log["config"] = {"lr": cfg.lr, "batch_size": cfg.batch_size}
    log["runtime"] = runtime_info(device)
    log["wall_time_s"] = time.perf_counter() - start

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(log, indent=1))
    print(f"{args.kind} done in {log['wall_time_s']:.0f} s -> {args.out}")


if __name__ == "__main__":
    main()
