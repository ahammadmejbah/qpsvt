"""Test pairs (A, B)."""
import numpy as np


def blur_difference_pair(n=64, width=3.0):
    """A: n x n Gaussian blur (rows normalised); B: (n-1) x n first-difference operator (rank n-1)."""
    i = np.arange(n)
    A = np.exp(-(i[:, None] - i[None, :]) ** 2 / (2 * width ** 2))
    A /= A.sum(1, keepdims=True)
    B = np.zeros((n - 1, n))
    B[np.arange(n - 1), np.arange(n - 1)] = -1
    B[np.arange(n - 1), np.arange(1, n)] = 1
    return A, B


def random_pair(m=12, p=10, n=8, seed=0):
    """Random Gaussian pair with the same number of columns."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((m, n)), rng.standard_normal((p, n))
