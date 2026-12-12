import numpy as np
import pytest
from scipy.special import erf

import qpsvt as q

pytest.importorskip("qiskit")
from qpsvt.circuit import circuit_block  # noqa: E402


@pytest.mark.parametrize("pair", ["random", "blur"])
@pytest.mark.parametrize("degree", [3, 9, 15])
def test_circuit_matches_matrix_level(pair, degree):
    A, B = q.random_pair(m=4, p=3, n=3, seed=7) if pair == "random" else q.blur_difference_pair(n=4)
    f = lambda x: 0.8 * erf(3 * x)
    block, qc = circuit_block(A, B, f=f, degree=degree)
    ref, _ = q.qpsvt_two_projector(A, B, f=f, degree=degree)
    k = ref.shape[1]
    assert np.abs(block[:, :k] - ref).max() < 1e-10
    assert np.abs(block[:, k:]).max() < 1e-10        # zero-padding rows of B stay empty
    assert qc.num_qubits == 5                          # 3 system qubits + ancilla + LCU qubit
