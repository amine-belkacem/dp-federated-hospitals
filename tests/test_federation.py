import numpy as np
import pytest
import torch
from torch.utils.data import Subset, TensorDataset

from flwr.app import ArrayRecord, MetricRecord, RecordDict
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords

from fldp.federation import NUM_EXAMPLES_KEY, FedConfig
from fldp.model import SmallCNN
from fldp.training import evaluate, seeded_loader, train_epochs


def _reply(values: list[float], n: int) -> RecordDict:
    arrays = ArrayRecord([np.array(values)])
    return RecordDict({"arrays": arrays, "metrics": MetricRecord({NUM_EXAMPLES_KEY: n})})


def test_fedavg_weighted_mean_hand_example():
    # Flower's own aggregation code, not a re-implementation.
    # Hospital A: w = [1, 2], 100 images ; hospital B: w = [5, 6], 300 images.
    # weights 100/400 = 0.25 and 300/400 = 0.75
    #   w0 = 0.25*1 + 0.75*5 = 4.0
    #   w1 = 0.25*2 + 0.75*6 = 5.0
    expected = [4.0, 5.0]
    agg = aggregate_arrayrecords([_reply([1.0, 2.0], 100), _reply([5.0, 6.0], 300)], NUM_EXAMPLES_KEY)
    got = next(iter(agg.values())).numpy()
    np.testing.assert_allclose(got, expected, err_msg=f"ECHEC: obtenu {got}, attendu {expected}")


def test_config_survives_the_message_roundtrip():
    cfg = FedConfig(alpha=0.3, seed=2, rounds=7, lr=0.01)
    got = FedConfig.from_record(cfg.to_record())
    assert got == cfg, f"ECHEC: obtenu {got}, attendu {cfg}"


def _synthetic(n: int = 60, seed: int = 0) -> TensorDataset:
    gen = torch.Generator().manual_seed(seed)
    return TensorDataset(torch.randn(n, 3, 28, 28, generator=gen), torch.randint(0, 8, (n,), generator=gen))


def test_weighted_local_accuracies_equal_global_accuracy():
    # sum_k acc_k * n_k / N = (sum_k correct_k) / N = global accuracy, exactly,
    # because the local test sets partition the global one. The server logs
    # both, so this is the identity the J1 results are checked against.
    torch.manual_seed(0)
    model = SmallCNN()
    ds = _synthetic()
    parts = [list(range(0, 10)), list(range(10, 35)), list(range(35, 60))]
    local = [evaluate(model, Subset(ds, p)) for p in parts]
    weighted = sum(r.accuracy * r.num_examples for r in local) / len(ds)
    global_acc = evaluate(model, ds).accuracy
    assert weighted == pytest.approx(global_acc, abs=1e-12), f"ECHEC: obtenu {weighted}, attendu {global_acc}"


def test_evaluate_rejects_empty_dataset():
    with pytest.raises(ValueError):
        evaluate(SmallCNN(), Subset(_synthetic(), []))


def test_seeded_loader_order_depends_only_on_seed():
    ds = TensorDataset(torch.arange(50).float(), torch.arange(50))
    order = lambda seed: torch.cat([y for _, y in seeded_loader(ds, 8, seed)]).tolist()  # noqa: E731
    assert order(3) == order(3), "ECHEC: meme graine, ordres differents"
    assert order(3) != order(4), "ECHEC: graines differentes, meme ordre"


def _color_coded(n: int = 64, seed: int = 0) -> TensorDataset:
    # Label c in 0..7 written in binary in the colour channels: channel k is
    # around +1 if bit k of c is set, around -1 otherwise, plus noise.
    # Learnable by design (my first version used pure noise images, which a
    # global-average-pooled CNN cannot memorise in a few steps).
    gen = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 8, (n,), generator=gen)
    bits = torch.stack([(y >> k) & 1 for k in range(3)], dim=1).float() * 2 - 1  # [n, 3] in {-1, 1}
    x = bits[:, :, None, None] + 0.3 * torch.randn(n, 3, 28, 28, generator=gen)
    return TensorDataset(x, y)


def test_training_learns_a_learnable_task():
    # Chance level is 1/8 = 12.5 %; after 30 epochs the colour code should be
    # read almost perfectly.
    torch.manual_seed(0)
    model = SmallCNN()
    train_epochs(model, seeded_loader(_color_coded(), 16, 0), 30, lr=0.05)
    acc = evaluate(model, _color_coded(seed=1)).accuracy
    assert acc > 0.9, f"ECHEC: precision {acc:.3f} sur donnees jamais vues, attendu > 0.9"
