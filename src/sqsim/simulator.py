"""Public entry point: a drop-in for Qiskit's simulators.

    counts = sqsim.Simulator().run(qc, shots=1024).result().get_counts()
    counts = sqsim.Simulator(method="mps", max_bond_dimension=64).run(qc).result().get_counts()
"""

from __future__ import annotations

import inspect
from typing import Any

from qiskit import QuantumCircuit

from sqsim.convert import from_qiskit
from sqsim.engines import get_engine
from sqsim.engines.sampling import SeedLike


class Result:
    """Outcome of one run. Mirrors qiskit.result.Result.get_counts()."""

    def __init__(self, counts: dict[str, int]) -> None:
        self._counts = counts

    def get_counts(self) -> dict[str, int]:
        return dict(self._counts)


class Job:
    """Finished job. Simulation runs synchronously, so result() returns immediately."""

    def __init__(self, result: Result) -> None:
        self._result = result

    def result(self) -> Result:
        return self._result


class Simulator:
    """Samples measurement counts of a QuantumCircuit.

    ``method`` picks the engine (see :data:`sqsim.engines.ENGINES`):

    * ``"dense"`` (default): full state vector, exact, memory 16 * 2**n bytes.
    * ``"mps"``: matrix product state. Options: ``max_bond_dimension``
      (default unlimited, i.e. exact), ``cutoff`` (relative discarded weight
      per SVD), ``layout`` (qubit placed on each chain site).

    Any other keyword arguments are passed to the engine, and are checked here
    so a typo fails immediately rather than at ``run``.
    """

    def __init__(self, method: str = "dense", **options: Any) -> None:
        self._engine = get_engine(method)
        try:
            inspect.signature(self._engine.sample_counts).bind(None, 1, **options)
        except TypeError as exc:
            raise ValueError(f"invalid options for method {method!r}: {exc}") from None
        self.method = method
        self.options = options

    def run(self, circuit: QuantumCircuit, shots: int = 1024, seed: SeedLike = None) -> Job:
        flat = self._engine.sample_counts(from_qiskit(circuit), shots, seed=seed, **self.options)
        counts = {_split_registers(circuit, key): n for key, n in flat.items()}
        return Job(Result(counts))


def _split_registers(qc: QuantumCircuit, key: str) -> str:
    """Insert spaces between classical registers like Qiskit, e.g. "011" -> "01 1".

    The last-added register comes first; within a register, bit 0 is rightmost.
    """
    if len(qc.cregs) <= 1:
        return key
    width = len(key)
    parts = []
    for creg in reversed(qc.cregs):
        indices = [qc.find_bit(bit).index for bit in creg]
        parts.append("".join(key[width - 1 - i] for i in reversed(indices)))
    return " ".join(parts)
