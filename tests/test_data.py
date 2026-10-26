import numpy as np
import pytest

from fldp.data import load_split_arrays, to_tensor_dataset


def _synthetic(n: int = 4) -> tuple[np.ndarray, np.ndarray]:
    images = np.zeros((n, 28, 28, 3), dtype=np.uint8)
    images[1] = 255
    images[2, 0, 0, 2] = 51  # one pixel, blue channel
    return images, np.arange(n, dtype=np.int64)


def test_layout_is_channels_first():
    x, _ = to_tensor_dataset(*_synthetic())[0]
    assert tuple(x.shape) == (3, 28, 28), f"ECHEC: obtenu {tuple(x.shape)}, attendu (3, 28, 28)"


@pytest.mark.parametrize(
    "index, channel, expected",
    [
        (0, 0, -1.0),  # 0 / 127.5 - 1 = -1
        (1, 0, 1.0),  # 255 / 127.5 - 1 = 1
        (2, 2, -0.6),  # 51 / 127.5 - 1 = 0.4 - 1 = -0.6
    ],
)
def test_pixel_scaling(index, channel, expected):
    x, _ = to_tensor_dataset(*_synthetic())[index]
    got = x[channel, 0, 0].item()
    assert got == pytest.approx(expected, abs=1e-6), f"ECHEC: obtenu {got}, attendu {expected}"


def test_labels_are_kept_in_order():
    ds = to_tensor_dataset(*_synthetic())
    got = [int(ds[i][1]) for i in range(len(ds))]
    assert got == [0, 1, 2, 3], f"ECHEC: obtenu {got}, attendu [0, 1, 2, 3]"


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError):
        load_split_arrays("training")
