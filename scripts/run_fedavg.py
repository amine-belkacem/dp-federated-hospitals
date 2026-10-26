"""Run one FedAvg simulation over the 20 hospitals and save the round log.

Usage:
    python scripts/run_fedavg.py --alpha 0.3 --seed 0 --rounds 50 --out results/j1/fedavg_a0.3_s0.json
"""

import argparse
import logging
import time
from pathlib import Path

from flwr.simulation import run_simulation

from fldp.federation import FedConfig, client_app, get_partition, make_server_app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=FedConfig.rounds)
    parser.add_argument("--clients", type=int, default=FedConfig.num_clients)
    parser.add_argument("--lr", type=float, default=FedConfig.lr)
    parser.add_argument("--cpus-per-client", type=float, default=2.0,
                        help="Ray CPUs per client; 2 on a 4-core/8-thread laptop gives 4 clients in parallel")
    parser.add_argument("--gpus-per-client", type=float, default=0.0,
                        help="fraction of a GPU per client, e.g. 0.25 lets 4 clients share one GPU")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    threads = max(1, int(args.cpus_per_client))
    cfg = FedConfig(num_clients=args.clients, alpha=args.alpha, seed=args.seed, rounds=args.rounds,
                    lr=args.lr, torch_threads_per_client=threads, device=args.device)
    get_partition(cfg.num_clients, cfg.alpha, cfg.seed)  # download + check before Ray starts

    start = time.perf_counter()
    run_simulation(
        server_app=make_server_app(cfg, args.out),
        client_app=client_app,
        num_supernodes=cfg.num_clients,
        backend_config={"client_resources": {"num_cpus": args.cpus_per_client, "num_gpus": args.gpus_per_client}},
        verbose_logging=False,
    )
    logging.getLogger(__name__).info("done")
    print(f"wall time {time.perf_counter() - start:.1f} s -> {args.out}")


if __name__ == "__main__":
    main()
