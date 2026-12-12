"""Checks of the classical-data lemma and of the hard instance behind the
Omega(kappa_M d) lower bound (Proposition "Lower bound")."""
import numpy as np
from numpy.polynomial import chebyshev as C

from qpsvt.data import kp_block_encoding, pair_from_data, kappa_F
from qpsvt.linalg import kappa_M


def _gsv(A, B):
    M = np.vstack([A, B])
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    Q = U[:, : (s > 1e-10 * s[0]).sum()]
    c = np.sort(np.clip(np.linalg.svd(Q[: A.shape[0]], compute_uv=False), 0, 1))
    return c


def test_kp_block_encoding_exact():
    rng = np.random.default_rng(0)
    for _ in range(50):
        A = rng.standard_normal((rng.integers(1, 6), rng.integers(1, 6)))
        E, F = kp_block_encoding(A)
        assert np.allclose(E, A / F, atol=1e-14)


def test_common_normalisation_keeps_cosines_and_separate_does_not():
    rng = np.random.default_rng(1)
    for t in range(60):
        n = rng.integers(2, 7)
        A = rng.standard_normal((rng.integers(1, 6), n))
        B = 3.0 * rng.standard_normal((rng.integers(1, 6), n))
        if t % 3 == 0:
            B[:, 0] = 0  # singular B
        Aa, Bb, alpha, kap = pair_from_data(A, B)
        assert np.allclose(_gsv(A, B), _gsv(Aa, Bb), atol=1e-9)
        assert np.linalg.norm(Aa, 2) <= 1 + 1e-12 and np.linalg.norm(Bb, 2) <= 1 + 1e-12
        # hypothesis of Theorem 1: nonzero singular values of [Aa;Bb]/sqrt2 >= 1/kap
        s = np.linalg.svd(np.vstack([Aa, Bb]) / np.sqrt(2), compute_uv=False)
        assert s[s > 1e-10 * s[0]].min() >= 1 / kap - 1e-12
        kF = kappa_F(A, B)
        kM = kappa_M(A, B)
        r = np.linalg.matrix_rank(np.vstack([A, B]))
        assert kap <= np.sqrt(2) * kF + 1e-9
        assert kF <= np.sqrt(r) * kM * (1 + 1e-9) + 1e-9


def test_lower_bound_hard_instance():
    for k in [np.sqrt(2), 3, 10, 100]:
        b = (k * k - 1) ** -0.5
        nu = np.sqrt(1 + b * b)
        for d in [3, 9, 51]:
            for sig in np.linspace(0, 1, 21):
                M = np.vstack([np.diag([sig, 1]) / nu, b * np.eye(2) / nu])
                assert np.linalg.cond(M) <= k + 1e-9
            ss = b * np.tan(np.pi / (2 * d))
            c = ss / np.sqrt(ss * ss + b * b)
            assert abs(abs(C.chebval(c, [0] * d + [1])) - 1) < 1e-9
            assert np.arcsin(ss / nu) <= np.pi * b / d + 1e-15
            assert ss <= 1
