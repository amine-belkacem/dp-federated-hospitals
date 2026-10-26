"""Flower apps for the hospital federation (J1: FedAvg, no DP yet).

Every experiment parameter (alpha, seed, learning rate...) travels from the
server to the clients inside the ConfigRecord of each message. Clients hold
no configuration of their own, so one ClientApp serves every run of a sweep.

This module must be imported, never run as __main__: Ray workers look up the
client functions by module name.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset, TensorDataset

from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from fldp.data import load_split_arrays, to_tensor_dataset
from fldp.model import SmallCNN
from fldp.partition import Partition, dirichlet_partition
from fldp.training import evaluate, resolve_device, seeded_loader, train_epochs

NUM_EXAMPLES_KEY = "num-examples"


@dataclass(frozen=True)
class FedConfig:
    num_clients: int = 20
    alpha: float = 100.0
    seed: int = 0
    rounds: int = 50
    local_epochs: int = 1
    lr: float = 0.05
    batch_size: int = 32
    torch_threads_per_client: int = 1
    device: str = "auto"  # "auto" -> CUDA if available, else CPU

    def to_record(self) -> ConfigRecord:
        return ConfigRecord(asdict(self))

    @classmethod
    def from_record(cls, record: ConfigRecord) -> "FedConfig":
        return cls(**{k: record[k] for k in cls.__dataclass_fields__})


# ---------------------------------------------------------------- data access
@lru_cache(maxsize=2)
def dataset_split(split: str) -> TensorDataset:
    """Whole BloodMNIST split as CPU tensors, loaded once per process."""
    return to_tensor_dataset(*load_split_arrays(split))


@lru_cache(maxsize=8)
def get_partition(num_clients: int, alpha: float, seed: int) -> Partition:
    train_labels = dataset_split("train").tensors[1].numpy()
    test_labels = dataset_split("test").tensors[1].numpy()
    return dirichlet_partition(train_labels, test_labels, num_clients, alpha, seed)


def client_datasets(cfg: FedConfig, partition_id: int) -> tuple[Subset, Subset]:
    part = get_partition(cfg.num_clients, cfg.alpha, cfg.seed)
    return (
        Subset(dataset_split("train"), part.train[partition_id].tolist()),
        Subset(dataset_split("test"), part.test[partition_id].tolist()),
    )


def runtime_info(device: torch.device) -> dict:
    """Stored with every result: numbers only mean something next to the
    hardware and library versions that produced them."""
    info = {"torch": torch.__version__, "device": str(device), "cpu_threads": torch.get_num_threads()}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


# ------------------------------------------------------------------- clients
client_app = ClientApp()


def _local_model(msg: Message, device: torch.device) -> SmallCNN:
    model = SmallCNN()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    return model.to(device)


@client_app.train()
def train(msg: Message, context: Context) -> Message:
    cfg = FedConfig.from_record(msg.content["config"])
    torch.set_num_threads(cfg.torch_threads_per_client)
    pid = int(context.node_config["partition-id"])
    server_round = int(msg.content["config"]["server-round"])

    train_ds, _ = client_datasets(cfg, pid)
    # One seed per (run, round, hospital): reproducible regardless of which
    # Ray worker runs the client or in what order.
    step_seed = cfg.seed * 1_000_003 + server_round * 1_009 + pid
    torch.manual_seed(step_seed)
    model = _local_model(msg, resolve_device(cfg.device))
    loss = train_epochs(model, seeded_loader(train_ds, cfg.batch_size, step_seed), cfg.local_epochs, cfg.lr)

    metrics = MetricRecord({"train-loss": loss, NUM_EXAMPLES_KEY: len(train_ds)})
    # Back to CPU before serialisation: the server may not have a GPU.
    arrays = ArrayRecord(model.cpu().state_dict())
    return Message(RecordDict({"arrays": arrays, "metrics": metrics}), reply_to=msg)


@client_app.evaluate()
def evaluate_client(msg: Message, context: Context) -> Message:
    cfg = FedConfig.from_record(msg.content["config"])
    torch.set_num_threads(cfg.torch_threads_per_client)
    pid = int(context.node_config["partition-id"])
    _, test_ds = client_datasets(cfg, pid)
    res = evaluate(_local_model(msg, resolve_device(cfg.device)), test_ds)
    metrics = MetricRecord(
        {"accuracy": res.accuracy, "loss": res.loss, NUM_EXAMPLES_KEY: res.num_examples, "partition-id": pid}
    )
    return Message(RecordDict({"metrics": metrics}), reply_to=msg)


# -------------------------------------------------------------------- server
@dataclass
class RunLog:
    config: dict
    global_accuracy: list[float] = field(default_factory=list)  # index = round, 0 = init
    global_loss: list[float] = field(default_factory=list)
    round_end_time_s: list[float] = field(default_factory=list)
    per_client: list[dict] = field(default_factory=list)  # one entry per round >= 1
    train_sizes: list[int] = field(default_factory=list)
    test_sizes: list[int] = field(default_factory=list)
    runtime: dict = field(default_factory=dict)


def make_server_app(cfg: FedConfig, out_path: Path) -> ServerApp:
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        part = get_partition(cfg.num_clients, cfg.alpha, cfg.seed)
        device = resolve_device(cfg.device)
        log = RunLog(
            config=asdict(cfg),
            train_sizes=[len(t) for t in part.train],
            test_sizes=[len(t) for t in part.test],
            runtime=runtime_info(device),
        )
        test_set = dataset_split("test")
        start = time.perf_counter()

        def central_eval(server_round: int, arrays: ArrayRecord) -> MetricRecord:
            model = SmallCNN()
            model.load_state_dict(arrays.to_torch_state_dict())
            res = evaluate(model.to(device), test_set)
            log.global_accuracy.append(res.accuracy)
            log.global_loss.append(res.loss)
            log.round_end_time_s.append(time.perf_counter() - start)
            return MetricRecord({"accuracy": res.accuracy, "loss": res.loss})

        def collect_client_metrics(records: list[RecordDict], weighting_key: str) -> MetricRecord:
            rows = []
            for rec in records:
                m = next(iter(rec.metric_records.values()))
                rows.append({k: m[k] for k in ("partition-id", "accuracy", "loss", NUM_EXAMPLES_KEY)})
            rows.sort(key=lambda r: r["partition-id"])
            log.per_client.append({"accuracy": [r["accuracy"] for r in rows], "loss": [r["loss"] for r in rows]})
            n = np.array([r[NUM_EXAMPLES_KEY] for r in rows], dtype=float)
            acc = np.array([r["accuracy"] for r in rows])
            return MetricRecord({"accuracy": float((acc * n).sum() / n.sum())})

        strategy = FedAvg(
            fraction_train=1.0,
            fraction_evaluate=1.0,
            min_train_nodes=cfg.num_clients,
            min_evaluate_nodes=cfg.num_clients,
            min_available_nodes=cfg.num_clients,
            weighted_by_key=NUM_EXAMPLES_KEY,
            evaluate_metrics_aggr_fn=collect_client_metrics,
        )
        strategy.start(
            grid=grid,
            initial_arrays=ArrayRecord(_initial_model(cfg.seed).state_dict()),
            num_rounds=cfg.rounds,
            train_config=cfg.to_record(),
            evaluate_config=cfg.to_record(),
            evaluate_fn=central_eval,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(asdict(log), indent=1))

    return app


def _initial_model(seed: int) -> SmallCNN:
    torch.manual_seed(seed)
    return SmallCNN()
