"""Map-back error budget (Theorem 1, Step 5) and factors from purifications (Lemma 10)."""
import numpy as np
import qpsvt as q


def _haar(n, rng):
    Z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    Qm, R = np.linalg.qr(Z)
    return Qm * (np.diag(R) / np.abs(np.diag(R)))


def test_mapback_budget_with_quarter_accuracy():
    """With ||Q~ - Q|| <= eps/4, map-back adds at most eps/2 in both parities."""
    rng = np.random.default_rng(3)
    eps = 1e-3
    for t in range(6):
        n = 4
        A = rng.standard_normal((3, n))
        B = rng.standard_normal((3, n))
        if t % 2:
            B[:, 0] = 0                                   # singular B
        M = np.vstack([A, B]) / np.sqrt(2)
        M = M / np.linalg.norm(M, 2)
        U, s, Vh = np.linalg.svd(M, full_matrices=False)
        r = int((s > 1e-10 * s[0]).sum())
        Q = U[:, :r] @ Vh[:r]
        Qa, _, errQ = q.sign_sv(M, eps=eps / 40)
        assert errQ <= eps / 4
        N = M.shape[0]
        F = _haar(N, rng)[:, :N] * 0.9                      # any operator of norm <= 1
        E = rng.standard_normal((N, N)); E *= (eps / 8) / np.linalg.norm(E, 2)
        Ft = F + E
        odd = np.linalg.norm(Ft @ Qa - F @ Q, 2)
        even = np.linalg.norm(Qa.conj().T @ Ft @ Qa - Q.conj().T @ F @ Q, 2)
        assert odd <= eps / 8 + eps / 4 + 1e-12
        assert even <= eps / 8 + eps / 2 + 1e-12


def test_factor_from_purification():
    """Lemma 10: the circuit block is psi^dagger / sqrt(d_E), and F^* F = rho."""
    rng = np.random.default_rng(4)
    for d, dE in [(2, 2), (3, 4), (4, 2)]:
        Up = _haar(d * dE, rng)                             # U_rho on C^d (x) C^dE
        psi = Up[:, 0].reshape(d, dE)                       # U|0>|0> = sum psi_ae |a>|e>
        rho = psi @ psi.conj().T
        # circuit on |a>|0>_E|0>_E': H on E, copy E -> E', U^dagger on (A,E), project (A,E) on |00>
        block = np.zeros((dE, d), dtype=complex)            # maps |a> -> state of E'
        for a in range(d):
            state = np.zeros((d * dE, dE), dtype=complex)   # (A,E) x E'
            for e in range(dE):
                state[a * dE + e, e] = 1 / np.sqrt(dE)
            state = Up.conj().T @ state
            block[:, a] = state[0, :]                       # <00|_(A,E)
        F = np.sqrt(dE) * block
        assert np.allclose(F, psi.conj().T, atol=1e-12)
        assert np.allclose(F.conj().T @ F, rho, atol=1e-12)
        # stacking two factors with 1/sqrt(2 d_E): smallest nonzero singular value = 1/kappa_eff
        Us = _haar(d * dE, rng); phi = Us[:, 0].reshape(d, dE); sigma = phi @ phi.conj().T
        Mst = np.vstack([block, (phi.conj().T) / np.sqrt(dE)]) / np.sqrt(2)
        lam = np.linalg.eigvalsh(rho + sigma); lam = lam[lam > 1e-12].min()
        sv = np.linalg.svd(Mst, compute_uv=False); sv = sv[sv > 1e-12].min()
        assert abs(sv - 1 / np.sqrt(2 * dE / lam)) < 1e-10
