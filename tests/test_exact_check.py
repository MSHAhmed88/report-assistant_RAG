import numpy as np
import pytest

from evals.exact_check import exact_closest, overlap


@pytest.mark.parametrize("exact, found, share", [
    ([1, 2, 3], [3, 1, 9], 2 / 3), ([1, 2, 3], [3, 2, 1], 1), ([1, 2], [], 0), ([], [], 1),
])
def test_overlap(exact, found, share):
    assert overlap(exact, found) == pytest.approx(share)


def test_exact_closest_compares_every_passage():
    rows = np.array([[0, 1], [1, 0], [0.8, 0.6]], dtype="float32")
    assert exact_closest(np.array([1, 0], dtype="float32"), [10, 11, 12], rows, 2) == [11, 12]
    assert exact_closest(np.array([1, 0], dtype="float32"), [10, 11, 12], rows, 5) == [11, 12, 10]
