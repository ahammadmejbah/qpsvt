import numpy as np

import qpsvt as q


def test_walk_eigenphases_are_twice_principal_angles():
    A, B = q.random_pair(m=5, p=6, n=4, seed=3)
    W, Qt, r = q.walk_operator(A, B)
    assert np.allclose(W.conj().T @ W, np.eye(r), atol=1e-12)
    g = q.gsvd(A, B)
    phis = np.angle(np.linalg.eigvals(W))
    for c in g.c:
        if 1e-6 < c < 1 - 1e-6:
            assert np.min(np.abs(np.abs(phis) - 2 * np.arccos(c))) < 1e-10


def test_qpe_recovers_spectrum():
    """With enough ancilla qubits, the QPE outcome distribution, mapped to c, matches the
    true weights of the input state on the generalized singular directions."""
    A, B = q.random_pair(m=5, p=6, n=4, seed=3)
    W, Qt, r = q.walk_operator(A, B)
    x = np.random.default_rng(0).standard_normal(4)
    phases, probs = q.qpe_distribution(W, Qt @ x, t=9)
    c_est, _ = q.mu_from_phase(phases)
    c_true, w_true = q.spectral_weights(A, B, x)
    # probability mass within 4 grid steps of each true c reproduces its weight
    dc = 4 * np.pi / 2 ** 9
    for c, w in zip(c_true, w_true):
        near = probs[np.abs(np.arccos(np.clip(c_est, -1, 1)) - np.arccos(c)) < dc].sum()
        assert abs(near - w) < 0.03 or w < 0.03
    assert abs(probs.sum() - 1) < 1e-9
