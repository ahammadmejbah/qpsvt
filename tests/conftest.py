import numpy as np
import pytest

import qpsvt


@pytest.fixture
def blur_pair():
    return qpsvt.Pair(*qpsvt.datasets.blur_difference_pair(n=16))


@pytest.fixture
def rand_pair():
    return qpsvt.Pair.random(m=6, p=5, n=4, seed=3)


@pytest.fixture
def tiny_pair():
    """Small enough for the circuit and full-stack backends."""
    return qpsvt.Pair.random(m=4, p=4, n=3, seed=7)


@pytest.fixture
def singular_pair():
    """B has a zero column, so B is singular; A is rank-deficient too."""
    rng = np.random.default_rng(11)
    A = rng.standard_normal((5, 6))
    A[:, 1] = 0
    B = rng.standard_normal((7, 6))
    B[:, 0] = 0
    return qpsvt.Pair(A, B)
