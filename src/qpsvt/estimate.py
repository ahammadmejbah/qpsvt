"""Generalized singular value estimation by phase estimation on the walk operator.

The walk (2P - I)(2 Pi_top - I) has eigenphases +-2 theta_i with cos(theta_i) = c_i, so t-qubit
phase estimation on an input state Q x returns c_i (and mu_i = cot theta_i) with probability
equal to the weight of x on direction i, to resolution about pi / 2^t.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .pair import Pair
from .spectrum import mu_from_phase, qpe_distribution, walk_operator

__all__ = ["SpectrumEstimate", "estimate_spectrum"]


@dataclass
class SpectrumEstimate:
    """Outcome of :func:`estimate_spectrum`."""
    c: np.ndarray            # cosine of each outcome
    mu: np.ndarray           # generalized singular value of each outcome
    probs: np.ndarray        # exact outcome probabilities (``shots is None``), or empirical frequencies
    samples: Optional[np.ndarray] = None   # sampled mu values when ``shots`` is given
    queries: int = 0         # walk steps used per shot: 2^t - 1

    def mode(self) -> float:
        """Most likely mu."""
        return float(self.mu[np.argmax(self.probs)])


def estimate_spectrum(pair: Pair, x=None, bits: int = 8, shots: Optional[int] = None,
                      seed: Optional[int] = None) -> SpectrumEstimate:
    """Phase-estimate the generalized spectrum seen by the input state Q x.

    x : vector in C^n (default: a random vector from ``seed``).
    bits : number of phase-estimation qubits t.
    shots : None for the exact outcome distribution; an integer to sample that many outcomes.
    """
    rng = np.random.default_rng(seed)
    W, Qt, _ = walk_operator(pair.A, pair.B, pair.normalise)
    if x is None:
        x = rng.standard_normal(pair.n)
    psi = Qt @ np.asarray(x)
    if np.linalg.norm(psi) < 1e-14:
        raise ValueError("x lies in the null space of [A; B]: the input state is zero")
    phases, probs = qpe_distribution(W, psi, bits)
    c, mu = mu_from_phase(phases)
    q = 2 ** bits - 1
    if shots is None:
        return SpectrumEstimate(c=c, mu=mu, probs=probs, queries=q)
    idx = rng.choice(len(probs), size=int(shots), p=probs)
    freq = np.bincount(idx, minlength=len(probs)) / shots
    return SpectrumEstimate(c=c, mu=mu, probs=freq, samples=mu[idx], queries=q)
