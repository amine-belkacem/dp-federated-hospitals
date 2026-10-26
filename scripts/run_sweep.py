"""Run every experiment of a sweep config, one subprocess per run.

One process per run keeps Ray sessions from leaking memory into the next run.
A run whose result file already exists is skipped, so a crashed or timed-out
sweep is resumed by launching the same command again (on Kaggle: re-attach
the previous output and run the notebook again).

Usage:
    python scripts/run_sweep.py configs/j1.yaml
    python scripts/run_sweep.py configs/j1_kaggle.yaml --out-dir /kaggle/working/results/j1 --seeds 0
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

SCRIPTS = Path(__file__).resolve().parent


def planned_runs(cfg: dict, out: Path, seeds: list[int]) -> list[tuple[Path, list[str]]]:
    epochs = str(cfg["rounds"])
    alphas = [str(a) for a in cfg["alphas"]]
    device = str(cfg.get("device", "auto"))
    ray_resources = ["--cpus-per-client", str(cfg["cpus_per_client"]),
                     "--gpus-per-client", str(cfg.get("gpus_per_client", 0.0))]
    runs = []
    for seed in seeds:
        s = str(seed)
        target = out / f"centralized_s{s}.json"
        runs.append((target, ["run_baselines.py", "centralized", "--seed", s, "--epochs", epochs,
                              "--alphas", *alphas, "--device", device, "--out", str(target)]))
        for a in alphas:
            target = out / f"fedavg_a{a}_s{s}.json"
            runs.append((target, ["run_fedavg.py", "--alpha", a, "--seed", s, "--rounds", epochs,
                                  *ray_resources, "--device", device, "--out", str(target)]))
            target = out / f"local_a{a}_s{s}.json"
            runs.append((target, ["run_baselines.py", "local", "--alpha", a, "--seed", s, "--epochs", epochs,
                                  "--device", device, "--out", str(target)]))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--out-dir", type=Path, help="overrides out_dir from the config")
    parser.add_argument("--seeds", type=int, nargs="*", help="subset of the config seeds")
    parser.add_argument("--max-minutes", type=float, default=float("inf"),
                        help="start no new run after this; Kaggle kills a session at 12 h")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    out = args.out_dir or Path(cfg["out_dir"])
    seeds = args.seeds if args.seeds else cfg["seeds"]
    unknown = set(seeds) - set(cfg["seeds"])
    if unknown:
        parser.error(f"seeds {sorted(unknown)} are not in {args.config}")

    runs = planned_runs(cfg, out, seeds)
    failed = []
    sweep_start = time.perf_counter()
    for i, (target, cmd) in enumerate(runs, 1):
        if target.exists():
            print(f"[{i}/{len(runs)}] skip (exists) {target}", flush=True)
            continue
        if (time.perf_counter() - sweep_start) / 60 > args.max_minutes:
            print(f"time budget of {args.max_minutes:.0f} min used, stopping before {target}; "
                  "run the same command again to resume", flush=True)
            break
        print(f"[{i}/{len(runs)}] run {target}", flush=True)
        start = time.perf_counter()
        proc = subprocess.run([sys.executable, str(SCRIPTS / cmd[0]), *cmd[1:]],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not target.exists():
            failed.append(target)
            print(f"    FAILED (code {proc.returncode}); last stderr lines:", flush=True)
            print("\n".join(proc.stderr.strip().splitlines()[-15:]), flush=True)
        else:
            elapsed = time.perf_counter() - start
            print(f"    ok in {elapsed:.0f} s (sweep at {(time.perf_counter() - sweep_start) / 60:.1f} min)",
                  flush=True)
    print(f"done, {len(failed)} failed: {[str(f) for f in failed]}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
