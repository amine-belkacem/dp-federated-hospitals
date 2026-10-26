"""J1 figures and summary table, rebuilt from the raw JSON in results/j1/.

Usage:
    python scripts/make_figures_j1.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fldp.federation import dataset_split, get_partition  # noqa: E402
from fldp.plotting import CLASS_COLORS, REFERENCE, SERIES, style  # noqa: E402

RESULTS = Path("results/j1")
FIGURES = Path("figures")
ALPHAS = ["100", "1.0", "0.3", "0.1"]
SEEDS = [0, 1, 2]
CLASS_NAMES = ["basophil", "eosinophil", "erythroblast", "immature gran.",
               "lymphocyte", "monocyte", "neutrophil", "platelet"]
CONVERGED_FRACTION = 0.95


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def mean_std(rows: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    a = np.array(rows)
    return a.mean(0), a.std(0, ddof=1)


def first_round_reaching(curve: np.ndarray, fraction: float) -> int:
    """First round at which accuracy reaches `fraction` of its final value."""
    return int(np.argmax(curve >= fraction * curve[-1]))


def weighted(acc: list[float], sizes: list[int]) -> float:
    return float(np.average(acc, weights=sizes))


def fig_accuracy_vs_rounds() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    central = [load(f"centralized_s{s}.json")["global_accuracy"] for s in SEEDS]
    m, sd = mean_std(central)
    x = np.arange(len(m))
    ax.plot(x, m, color=REFERENCE, linestyle="--", label="centralized (all data pooled)")
    ax.fill_between(x, m - sd, m + sd, color=REFERENCE, alpha=0.15, linewidth=0)
    for alpha, color in zip(ALPHAS, SERIES):
        runs = [load(f"fedavg_a{alpha}_s{s}.json")["global_accuracy"] for s in SEEDS]
        m, sd = mean_std(runs)
        ax.plot(x, m, color=color, label=f"FedAvg, alpha = {alpha}")
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.18, linewidth=0)
    ax.set_xlabel("round (FedAvg) / epoch (centralized)")
    ax.set_ylabel("accuracy on the full test split")
    ax.set_title("FedAvg without DP, 20 hospitals (mean +/- std, 3 seeds)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIGURES / "j1_accuracy_vs_rounds.png", dpi=160)
    plt.close(fig)


def fig_per_hospital() -> None:
    fig, axes = plt.subplots(1, len(ALPHAS), figsize=(14, 4), sharey=True)
    for ax, alpha in zip(axes, ALPHAS):
        for s in SEEDS:
            fed = load(f"fedavg_a{alpha}_s{s}.json")
            loc = load(f"local_a{alpha}_s{s}.json")
            cen = load(f"centralized_s{s}.json")["per_client_accuracy"][str(float(alpha))]
            sizes = fed["train_sizes"]
            first = s == SEEDS[0]
            ax.scatter(sizes, [c[-1] for c in loc["per_client_accuracy"]], s=14, color=SERIES[3],
                       marker="v", label="local only" if first else None)
            ax.scatter(sizes, fed["per_client"][-1]["accuracy"], s=14, color=SERIES[0],
                       label="FedAvg" if first else None)
            ax.scatter(sizes, cen, s=14, color=REFERENCE, marker="x", linewidths=1,
                       label="centralized" if first else None)
        ax.set_xscale("log")
        ax.set_title(f"alpha = {alpha}")
        ax.set_xlabel("hospital training images")
    axes[0].set_ylabel("accuracy on the hospital's own test set")
    axes[0].legend(loc="lower left", frameon=False)
    fig.suptitle("Per-hospital accuracy after 50 rounds/epochs (20 hospitals x 3 seeds per panel)")
    fig.tight_layout()
    fig.savefig(FIGURES / "j1_per_hospital.png", dpi=160)
    plt.close(fig)


def fig_partitions() -> None:
    fig, axes = plt.subplots(len(ALPHAS), 1, figsize=(9, 9), sharex=True)
    for ax, alpha in zip(axes, ALPHAS):
        part = get_partition(20, float(alpha), SEEDS[0])
        labels = dataset_split("train").tensors[1].numpy()
        counts = np.array([np.bincount(labels[idx], minlength=8) for idx in part.train])  # [client, class]
        bottom = np.zeros(len(counts))
        for c in range(8):
            ax.bar(np.arange(20), counts[:, c], bottom=bottom, color=CLASS_COLORS[c],
                   label=CLASS_NAMES[c], width=0.85)
            bottom += counts[:, c]
        ax.set_ylabel(f"alpha = {alpha}\nimages")
    axes[-1].set_xlabel("hospital id")
    axes[-1].set_xticks(range(20))
    axes[0].legend(ncol=4, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.45))
    fig.suptitle("Training images per hospital and class (seed 0)", y=0.995)
    fig.tight_layout()
    fig.savefig(FIGURES / "j1_partitions.png", dpi=160)
    plt.close(fig)


def summary_table() -> str:
    lines = [
        "| Setting | Global accuracy (round 50) | Hospital-weighted mean | Worst hospital | Rounds to 95 % of final |",
        "|---|---|---|---|---|",
    ]
    cen = [load(f"centralized_s{s}.json") for s in SEEDS]
    acc = [c["global_accuracy"][-1] for c in cen]
    conv = [first_round_reaching(np.array(c["global_accuracy"]), CONVERGED_FRACTION) for c in cen]
    lines.append(f"| centralized | {np.mean(acc):.3f} +/- {np.std(acc, ddof=1):.3f} | same | see below | "
                 f"{np.mean(conv):.1f} (min {min(conv)}, max {max(conv)}) |")
    for alpha in ALPHAS:
        fed = [load(f"fedavg_a{alpha}_s{s}.json") for s in SEEDS]
        loc = [load(f"local_a{alpha}_s{s}.json") for s in SEEDS]
        g = [f["global_accuracy"][-1] for f in fed]
        worst = [min(f["per_client"][-1]["accuracy"]) for f in fed]
        conv = [first_round_reaching(np.array(f["global_accuracy"]), CONVERGED_FRACTION) for f in fed]
        lines.append(f"| FedAvg, alpha = {alpha} | {np.mean(g):.3f} +/- {np.std(g, ddof=1):.3f} | same | "
                     f"{np.mean(worst):.3f} +/- {np.std(worst, ddof=1):.3f} | "
                     f"{np.mean(conv):.1f} (min {min(conv)}, max {max(conv)}) |")
        lw = [weighted([c[-1] for c in l["per_client_accuracy"]], l["test_sizes"]) for l in loc]
        lworst = [min(c[-1] for c in l["per_client_accuracy"]) for l in loc]
        lines.append(f"| local only, alpha = {alpha} | n/a | {np.mean(lw):.3f} +/- {np.std(lw, ddof=1):.3f} | "
                     f"{np.mean(lworst):.3f} +/- {np.std(lworst, ddof=1):.3f} | n/a |")
    for alpha in ALPHAS:
        worst = [min(c["per_client_accuracy"][str(float(alpha))]) for c in cen]
        lines.append(f"| centralized model, worst hospital of alpha = {alpha} split | | | "
                     f"{np.mean(worst):.3f} +/- {np.std(worst, ddof=1):.3f} | |")

    # Sanity identity: weighted per-hospital accuracy must equal global accuracy.
    gaps = []
    for alpha in ALPHAS:
        for s in SEEDS:
            f = load(f"fedavg_a{alpha}_s{s}.json")
            gaps.append(abs(weighted(f["per_client"][-1]["accuracy"], f["test_sizes"]) - f["global_accuracy"][-1]))
    durations = []
    for alpha in ALPHAS:
        for s in SEEDS:
            t = np.array(load(f"fedavg_a{alpha}_s{s}.json")["round_end_time_s"])
            durations.extend(np.diff(t)[1:])  # drop round 1 (Ray start-up)
    lines += [
        "",
        f"Check: max |hospital-weighted accuracy - global accuracy| over all FedAvg runs = {max(gaps):.2e}",
        f"FedAvg round duration after round 1 (n={len(durations)}): median {np.median(durations):.1f} s, "
        f"p10 {np.percentile(durations, 10):.1f} s, p90 {np.percentile(durations, 90):.1f} s",
    ]
    return "\n".join(lines)


def main() -> None:
    style()
    FIGURES.mkdir(exist_ok=True)
    fig_partitions()
    fig_accuracy_vs_rounds()
    fig_per_hospital()
    table = summary_table()
    (RESULTS / "summary.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
