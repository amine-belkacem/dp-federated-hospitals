import numpy as np
import pytest

from fldp.partition import _split_by_proportions, dirichlet_partition

NUM_CLIENTS = 20
NUM_CLASSES = 8


def _labels(per_class: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(np.repeat(np.arange(NUM_CLASSES), per_class))


TRAIN = _labels(600)  # 4800 images, 600 per class
TEST = _labels(150, seed=1)


def test_split_by_proportions_hand_example():
    # 4 images of class 0, 4 of class 1, 2 clients.
    # class 0 at [0.5, 0.5]  -> cut at int(0.5*4)  = 2 -> 2 / 2
    # class 1 at [0.25, 0.75] -> cut at int(0.25*4) = 1 -> 1 / 3
    # client sizes: 2+1 = 3 and 2+3 = 5
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    proportions = np.array([[0.5, 0.5], [0.25, 0.75]])
    parts = _split_by_proportions(labels, proportions, np.random.default_rng(0))
    got = [len(p) for p in parts]
    assert got == [3, 5], f"ECHEC: obtenu {got}, attendu [3, 5]"
    got_c1 = [int((labels[p] == 1).sum()) for p in parts]
    assert got_c1 == [1, 3], f"ECHEC: classe 1 obtenu {got_c1}, attendu [1, 3]"


@pytest.mark.parametrize("alpha", [100.0, 1.0, 0.3])
def test_every_image_used_exactly_once(alpha):
    p = dirichlet_partition(TRAIN, TEST, NUM_CLIENTS, alpha, seed=0)
    for name, parts, n in (("train", p.train, len(TRAIN)), ("test", p.test, len(TEST))):
        merged = np.sort(np.concatenate(parts))
        assert len(merged) == n, f"ECHEC {name}: obtenu {len(merged)} images, attendu {n}"
        assert np.array_equal(merged, np.arange(n)), f"ECHEC {name}: doublon ou image manquante"


def test_same_seed_same_partition_other_seed_differs():
    a = dirichlet_partition(TRAIN, TEST, NUM_CLIENTS, 0.3, seed=7)
    b = dirichlet_partition(TRAIN, TEST, NUM_CLIENTS, 0.3, seed=7)
    c = dirichlet_partition(TRAIN, TEST, NUM_CLIENTS, 0.3, seed=8)
    same = all(np.array_equal(x, y) for x, y in zip(a.train, b.train))
    assert same, "ECHEC: meme graine, partitions differentes"
    differs = any(not np.array_equal(x, y) for x, y in zip(a.train, c.train))
    assert differs, "ECHEC: graines differentes, partitions identiques"


def test_large_alpha_is_close_to_uniform():
    # Dir(alpha*1_K) component: mean 1/K = 0.05,
    # std = sqrt(p(1-p) / (K*alpha + 1)) = sqrt(0.05*0.95 / 20001) ~ 0.0015.
    # A 0.01 tolerance is about 6.5 std, so the test is not flaky.
    p = dirichlet_partition(TRAIN, TEST, NUM_CLIENTS, 1000.0, seed=0)
    worst = float(np.abs(p.proportions - 1 / NUM_CLIENTS).max())
    assert worst < 0.01, f"ECHEC: ecart max {worst:.4f}, attendu < 0.01"


def test_small_alpha_concentrates_classes():
    # With alpha = 0.1 most of a class lands on very few hospitals.
    p = dirichlet_partition(TRAIN, TEST, NUM_CLIENTS, 0.1, seed=0)
    top_share = float(p.proportions.max(axis=1).mean())
    assert top_share > 0.3, f"ECHEC: part moyenne du plus gros client {top_share:.2f}, attendu > 0.3"


def test_train_and_test_share_class_mix():
    p = dirichlet_partition(TRAIN, TEST, NUM_CLIENTS, 1.0, seed=0)
    big = int(np.argmax(p.train_sizes()))
    tr = np.bincount(TRAIN[p.train[big]], minlength=NUM_CLASSES) / len(p.train[big])
    te = np.bincount(TEST[p.test[big]], minlength=NUM_CLASSES) / len(p.test[big])
    gap = float(np.abs(tr - te).max())
    # Same proportions applied to both splits; only integer rounding differs.
    assert gap < 0.05, f"ECHEC: ecart de proportions train/test {gap:.3f}, attendu < 0.05"


def test_minimum_sizes_respected():
    p = dirichlet_partition(TRAIN, TEST, NUM_CLIENTS, 0.1, seed=0, min_train_size=10, min_test_size=5)
    got_tr, got_te = int(p.train_sizes().min()), min(len(t) for t in p.test)
    assert got_tr >= 10, f"ECHEC: plus petit train {got_tr}, attendu >= 10"
    assert got_te >= 5, f"ECHEC: plus petit test {got_te}, attendu >= 5"


@pytest.mark.parametrize("kwargs", [{"alpha": 0.0}, {"alpha": -1.0}, {"num_clients": 0}])
def test_invalid_arguments_rejected(kwargs):
    args = {"num_clients": NUM_CLIENTS, "alpha": 1.0, **kwargs}
    with pytest.raises(ValueError):
        dirichlet_partition(TRAIN, TEST, seed=0, **args)
