# Federated learning with differential privacy across 20 simulated hospitals

![tests](https://github.com/amine-belkacem/dp-federated-hospitals/actions/workflows/tests.yml/badge.svg)

> Work in progress. This is milestone J0: environment, feasibility numbers and
> test/CI skeleton. No accuracy results yet.

I'm building a federated learning setup where 20 simulated hospitals train one
blood-cell classifier without ever sending their images, with differential
privacy on top. The questions I want to answer with measurements:

1. How much accuracy does privacy cost, as a function of epsilon?
2. Who pays that cost? I expect small hospitals to suffer more than large ones
   under DP, and I want to measure it per hospital rather than in the average.
3. How many bytes go over the wire to reach a target accuracy?

Later milestones attack my own system (gradient inversion, membership
inference) to check that the privacy guarantee actually shows up as less
leakage, and optionally run one hospital on a Raspberry Pi 5.

## Stack

Flower 1.42 (simulation engine on Ray), Opacus 1.6 (DP-SGD, RDP accountant),
PyTorch 2.14 CPU-only. Everything runs on a laptop CPU (Ryzen 3 7320U, 4 cores,
8 GB RAM of which 7.3 GB usable), which shapes most of the design choices below.

## Data

[BloodMNIST](https://medmnist.com/) from MedMNIST v2: 17,092 blood-cell images,
8 classes, 28x28 RGB, license CC BY 4.0. Downloaded automatically on first use
into `data/raw/`, never committed.

> Yang, J. et al. *MedMNIST v2: A large-scale lightweight benchmark for 2D and
> 3D biomedical image classification.* Scientific Data 10, 41 (2023).

## J0 feasibility numbers

Measured with `scripts/feasibility_probe.py` (raw numbers in
`results/j0_feasibility.json`). One "client" is 597 training images (the
11,959-image train split divided by 20), batch size 32, 4 PyTorch threads,
one warm-up epoch discarded, then 5 timed epochs.

| Local epoch | Mean | Std (n=5) |
|---|---|---|
| Plain SGD | 0.560 s | 0.017 s |
| DP-SGD (Opacus) | 1.344 s | 0.088 s |

DP-SGD is about 2.4x slower here. That's the cost of computing one gradient per
sample so each one can be clipped before averaging.

The model is a small CNN with 57,160 parameters. I used GroupNorm instead of
BatchNorm because BatchNorm mixes samples inside a batch, which breaks the
per-sample gradient that DP-SGD relies on (Opacus refuses it).

Flower's simulation engine runs natively on Windows, no WSL needed. One thing
I hit right away: Ray ships the client functions to worker processes by module
name, so the client code has to live in an importable module
(`src/fldp/smoke.py`), not in the script that is run as `__main__`.

## Run it

```bash
python -m venv .venv
.venv/Scripts/activate          # Linux: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
pytest
python scripts/feasibility_probe.py --repeats 5
python scripts/flower_smoke.py --clients 3 --rounds 2
```

## Layout

```
src/fldp/      model, data loading, Flower apps
scripts/       entry points (probe, smoke test, later sweeps and figures)
tests/         pytest, every expected value checked by hand in comments
results/       raw JSON measurements
```

## License

Code: MIT. Data: BloodMNIST, CC BY 4.0, not redistributed here.
