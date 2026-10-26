"""Split BloodMNIST into hospitals with controllable label skew.

Label skew follows the usual Dirichlet recipe (Hsu et al., 2019): for each
class c, draw q_c ~ Dir(alpha * 1_K) over the K hospitals and hand out the
images of class c in those proportions. Large alpha gives every hospital
roughly the same class mix; alpha = 0.1 gives hospitals that see mostly one
or two classes.

The same q_c is applied to the train and the test split. That way each
hospital's local test set has the same class mix as its training data, which
is what a real hospital would evaluate on, and it is what makes the
per-hospital accuracy in later milestones meaningful.
"""

from dataclasses import dataclass

import numpy as np

MAX_ATTEMPTS = 1000


@dataclass(frozen=True)
class Partition:
    """Index lists into the original splits, one entry per hospital."""

    train: list[np.ndarray]
    test: list[np.ndarray]
    proportions: np.ndarray  # [num_classes, num_clients], rows sum to 1

    @property
    def num_clients(self) -> int:
        return len(self.train)

    def train_sizes(self) -> np.ndarray:
        return np.array([len(idx) for idx in self.train])


def _split_by_proportions(
    labels: np.ndarray, proportions: np.ndarray, rng: np.random.Generator
) -> list[np.ndarray]:
    num_classes, num_clients = proportions.shape
    parts: list[list[np.ndarray]] = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx_c = rng.permutation(np.flatnonzero(labels == c))
        # Cut points from cumulative proportions; the last chunk takes the
        # rounding remainder so no image is dropped.
        cuts = (np.cumsum(proportions[c])[:-1] * len(idx_c)).astype(int)
        for k, chunk in enumerate(np.split(idx_c, cuts)):
            parts[k].append(chunk)
    return [np.sort(np.concatenate(p)) for p in parts]


def dirichlet_partition(
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    min_train_size: int = 10,
    min_test_size: int = 5,
) -> Partition:
    """Label-skewed split, redrawn until every hospital has at least
    min_train_size training and min_test_size test images (a hospital with
    2 images can neither run a batch nor report a usable accuracy)."""
    if num_clients < 1:
        raise ValueError(f"num_clients must be >= 1, got {num_clients}")
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")

    num_classes = int(max(train_labels.max(), test_labels.max())) + 1
    rng = np.random.default_rng(seed)
    for _ in range(MAX_ATTEMPTS):
        proportions = rng.dirichlet(np.full(num_clients, alpha), size=num_classes)
        train = _split_by_proportions(train_labels, proportions, rng)
        test = _split_by_proportions(test_labels, proportions, rng)
        if min(map(len, train)) >= min_train_size and min(map(len, test)) >= min_test_size:
            return Partition(train=train, test=test, proportions=proportions)
    raise RuntimeError(
        f"no partition with >= {min_train_size} train / {min_test_size} test images "
        f"per client after {MAX_ATTEMPTS} draws (alpha={alpha}, clients={num_clients})"
    )
