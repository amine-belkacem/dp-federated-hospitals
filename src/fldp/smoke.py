"""J0 check: does the Flower simulation engine (Ray backend) run on this
machine? Three clients, two rounds of FedAvg on an IID slice of BloodMNIST.

Not an experiment, only a plumbing test. The real client/server code comes
in J1. Launch it through scripts/flower_smoke.py, never as __main__.
"""

import argparse
import time
from functools import lru_cache

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.simulation import run_simulation

from fldp.data import load_split_arrays, to_tensor_dataset
from fldp.model import SmallCNN

BATCH_SIZE = 32
LEARNING_RATE = 0.05


@lru_cache(maxsize=1)
def _train_set():
    return to_tensor_dataset(*load_split_arrays("train"))


def _client_subset(partition_id: int, num_partitions: int) -> Subset:
    # Strided IID split, enough for a smoke test.
    ds = _train_set()
    return Subset(ds, list(range(partition_id, len(ds), num_partitions)))


client_app = ClientApp()


@client_app.train()
def train(msg: Message, context: Context) -> Message:
    torch.set_num_threads(1)  # several Ray actors share 4 cores
    model = SmallCNN()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    subset = _client_subset(context.node_config["partition-id"], context.node_config["num-partitions"])
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)
    opt = torch.optim.SGD(model.parameters(), lr=msg.content["config"]["lr"])
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    total = 0.0
    for x, y in loader:
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
    metrics = MetricRecord({"train_loss": total / len(subset), "num-examples": len(subset)})
    return Message(RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics}), reply_to=msg)


@client_app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    model = SmallCNN()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    subset = _client_subset(context.node_config["partition-id"], context.node_config["num-partitions"])
    correct = 0
    model.eval()
    with torch.no_grad():
        for x, y in DataLoader(subset, batch_size=256):
            correct += (model(x).argmax(1) == y).sum().item()
    metrics = MetricRecord({"accuracy": correct / len(subset), "num-examples": len(subset)})
    return Message(RecordDict({"metrics": metrics}), reply_to=msg)


def make_server_app(num_rounds: int) -> ServerApp:
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        strategy = FedAvg(fraction_train=1.0, fraction_evaluate=1.0)
        result = strategy.start(
            grid=grid,
            initial_arrays=ArrayRecord(SmallCNN().state_dict()),
            train_config=ConfigRecord({"lr": LEARNING_RATE}),
            num_rounds=num_rounds,
        )
        print("evaluate metrics per round:", dict(result.evaluate_metrics_clientapp))

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--cpus-per-client", type=float, default=1.0)
    args = parser.parse_args()

    _train_set()  # download once in the driver, not concurrently in every actor
    start = time.perf_counter()
    run_simulation(
        server_app=make_server_app(args.rounds),
        client_app=client_app,
        num_supernodes=args.clients,
        backend_config={"client_resources": {"num_cpus": args.cpus_per_client, "num_gpus": 0.0}},
    )
    print(f"simulation wall time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
