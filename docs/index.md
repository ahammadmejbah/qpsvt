# qpsvt

`qpsvt` transforms the generalized singular values of a matrix pair (A, B), with B allowed to be
singular, and estimates divergences between two quantum states, without inverting either one.

It is a classical simulator and reference implementation of the QPSVT algorithm, organised like
PyTorch:

| PyTorch | qpsvt |
|---|---|
| `torch.tensor` | [`Pair`](api.md#qpsvt.Pair) |
| `nn.Module` | [`PairSVT`](api.md#qpsvt.PairSVT) |
| `nn.functional` | [`qpsvt.functional`](api.md#functional) |
| devices | [backends](concepts.md#backends) |
| `nn.Parameter` | [`qpsvt.nn.PairFilter`](api.md#trainable-phases-pytorch) (trainable QSP phases) |

Pair transformations also run as PennyLane `qml.QSVT` circuits: see [PennyLane](pennylane.md).

Start with the [quick start](quickstart.md), or read the [concepts](concepts.md) for the
mathematics behind each object.
