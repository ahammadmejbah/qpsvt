# Concepts

## The pair and its CS decomposition

Stack M = [A; B] and scale it so that ||M|| = 1. Let Q = M (M* M)^{+1/2} = [Q1; Q2] be its polar
factor, a partial isometry onto range(M). The CS decomposition gives

Q1 = U C W*,  Q2 = V S W*,  C² + S² = I,

and the generalized singular values are μᵢ = cᵢ / sᵢ (μᵢ = ∞ for directions that A sees and B does
not). `Pair.c`, `Pair.s` and `Pair.mu` return them; `Pair.kappa` is κ_M, the ratio of the largest
to the smallest *nonzero* singular value of M. It stays finite when B is singular.

## Two projectors

The cosines cᵢ are the singular values of Π_top P, where P projects onto range(M) and Π_top onto
the first m coordinates. QSVT on this projector pair, with alternating phase-reflections about
Π_top and range(M), applies a polynomial p to the cᵢ:

* odd p: Π_top O P = U p(C) W* Q*, and map-back with Q gives U p(C) W*;
* even p: P O P gives W p(C) W* on the row space.

A reflection about range(M) costs O(κ_M log(1/ε)) queries to a block encoding of M, so a degree-d
transformation costs Õ(κ_M d). The paper proves this is optimal: Ω(κ_M d).

## Polynomials and phases

QSP phases exist for a real polynomial with definite parity and |p| ≤ 1 on [-1, 1]. `Polynomial`
checks both and solves symmetric Wx-convention phases (Dong, Meng, Whaley and Lin 2021) when
`.phases` is first read. Reflection-convention phases are obtained with `wx_to_reflection`.

## Backends

All backends compute the same matrix; they differ in what they simulate.

* `exact`: p(cᵢ) from the classical GSVD. The reference.
* `reduced` (default): the alternating sequence with the actual phases, restricted exactly to
  span(range(Π_top) + range(M)), of dimension at most m + n. Cheap when B has many rows.
* `projector`: the same sequence on the whole (m + p)-dimensional space.
* `polar`: ordinary QSVT on a block encoding of Q1 (the polar-factor route).
* `qiskit`: a Qiskit circuit with projector-controlled phases and an LCU qubit for the real part.
* `full_stack`: every layer from a unitary dilation of M: threshold QSVT for the reflection,
  controlled projector NOTs, and the two-projector sequence.

Add your own with `qpsvt.register_backend(name, fn, parities)`, where `fn(pair, poly)` returns the
matrix.

## Quantum states

With A = ρ^{1/2} and B = σ^{1/2}, μᵢ² are the eigenvalues of σ^{-1/2} ρ σ^{-1/2} on the common support.
Then D_max(ρ‖σ) = 2 log max μᵢ, and every maximal f-divergence is
Tr[(ρ + σ) W h(C) W*] with h(c) = (1 - c²) g(c² / (1 - c²)): an even pair transformation. No
inverse of ρ or σ appears, so σ may be singular and the supports may differ.

## Phase estimation

The walk (2P - I)(2Π_top - I) has eigenphases ±2θᵢ with cos θᵢ = cᵢ. `estimate_spectrum` returns
the exact t-qubit phase-estimation distribution (or samples from it) for an input state Q x.
