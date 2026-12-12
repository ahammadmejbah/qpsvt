"""Test pairs and random quantum states."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .examples import blur_difference_pair, random_pair

__all__ = ["blur_difference_pair", "random_pair", "random_state", "random_state_pair"]


def random_state(n: int, rank: Optional[int] = None, seed: Optional[int] = None, spread: float = 0.0,
                 support=None) -> np.ndarray:
    """Random n x n density matrix of the given rank (default full).

    spread > 0 makes the spectrum decay as exp(-spread * k). support: optional projector the state lives in.
    """
    rng = np.random.default_rng(seed)
    r = n if rank is None else int(rank)
    G = rng.standard_normal((n, r)) + 1j * rng.standard_normal((n, r))
    if support is not None:
        G = np.asarray(support) @ G
    w = np.exp(-spread * np.arange(r))
    R = (G * w) @ G.conj().T
    return R / np.trace(R).real


def random_state_pair(n: int = 8, rank_rho: Optional[int] = None, rank_sigma: Optional[int] = None,
                      seed: Optional[int] = 0, nested: bool = False):
    """Two random states; with nested=True rho lives inside supp(sigma) (so D_max is finite)."""
    rng = np.random.default_rng(seed)
    sigma = random_state(n, rank_sigma, seed=rng.integers(2**31))
    support = None
    if nested:
        w, V = np.linalg.eigh(sigma)
        Vs = V[:, w > 1e-12]
        support = Vs @ Vs.conj().T
    rho = random_state(n, rank_rho, seed=rng.integers(2**31), support=support)
    return rho, sigma
