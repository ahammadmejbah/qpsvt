import numpy as np
import pytest

import qpsvt


def test_spectrum_estimate_peaks_at_true_mu(rand_pair):
    g = rand_pair.gsvd()
    x = g.Rpinv @ g.W[:, 0]                                # input along the top direction
    est = qpsvt.estimate_spectrum(rand_pair, x=x, bits=10)
    assert est.queries == 2 ** 10 - 1
    assert abs(np.arccos(np.cos(np.arctan(1 / est.mode()))) - np.arctan(1 / g.mu[0])) < 2 * np.pi / 2 ** 10


def test_spectrum_sampling(rand_pair):
    est = qpsvt.estimate_spectrum(rand_pair, bits=6, shots=500, seed=1)
    assert est.samples.shape == (500,)
    assert est.probs.sum() == pytest.approx(1.0)


def test_lda_matches_sklearn():
    pytest.importorskip("sklearn")
    from sklearn.datasets import load_wine
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    X, y = load_wine(return_X_y=True)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=0)
    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    ref = LinearDiscriminantAnalysis().fit(Xtr, y[tr]).predict(Xte)
    for method in ("exact", "qsvt"):
        m = qpsvt.PairLDA(method=method).fit(Xtr, y[tr])
        assert np.array_equal(m.predict(Xte), ref), method


def test_lda_more_features_than_samples():
    """S_w singular: still fits and separates two shifted Gaussian classes."""
    rng = np.random.default_rng(0)
    n, d = 10, 40
    X = np.vstack([rng.standard_normal((n, d)), rng.standard_normal((n, d)) + 1.5])
    y = np.r_[np.zeros(n), np.ones(n)]
    m = qpsvt.PairLDA().fit(X, y)
    assert m.score(X, y) == 1.0
