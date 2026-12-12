import numpy as np
import pytest
from scipy.special import erf

import qpsvt as q
from qpsvt.full_stack import full_stack_block, reflection_unitary


def test_reflection_unitary_is_unitary_and_close():
    A, B = q.random_pair(m=4, p=4, n=3, seed=7)
    M, _ = q.stack(A, B)
    W, info = reflection_unitary(M, eps=1e-7, scale=1 - 1e-3)
    # 1e-10 in v1.1; the PSD square roots in the dilation lose about sqrt(machine eps) on recent NumPy/SciPy
    assert np.abs(W.conj().T @ W - np.eye(W.shape[0])).max() < 1e-8
    assert info["block_error"] < 2e-3


@pytest.mark.parametrize("gap", [1e-2, 1e-3, 1e-4])
def test_full_stack_error_linear_in_reflection_error(gap):
    """Whole stack (block encoding -> threshold QSVT -> reflection -> two-projector QSVT)
    agrees with the exact algorithm, with error O(reflection block error)."""
    A, B = q.random_pair(m=4, p=4, n=3, seed=7)
    f = lambda x: 0.8 * erf(3 * x)
    block, info = full_stack_block(A, B, f, 9, eps=1e-7, scale=1 - gap)
    ref, _ = q.qpsvt_two_projector(A, B, f=f, degree=9)
    delta = info["reflection"]["block_error"]
    k = (9 - 1) // 2                                  # reflections about range(M)
    err = np.abs(block - ref).max()
    assert err <= k * k * delta                       # supplement, leakage lemma
    assert err <= 2 * delta                           # observed: about 0.5 delta
