"""Public entry point: a drop-in for Qiskit's simulators.

    counts = sqsim.Simulator().run(qc, shots=1024).result().get_counts()
    counts = sqsim.Simulator(method="mps", max_bond_dimension=64).run(qc).result().get_counts()
"""

from __future__ import annotations

from dataclasses import asdict
import inspect
from typing import Any

from qiskit import QuantumCircuit

from sqsim.convert import from_qiskit
from sqsim.engines import get_engine
from sqsim.engines.sampling import SeedLike, check_sampling_args


class Result:
    """Outcome of one run. Mirrors qiskit.result.Result.get_counts()."""

    def __init__(self, counts: dict[str, int], stats: dict[str, int | float] | None = None) -> None:
        self._counts = counts
        self._stats = {} if stats is None else stats

    def get_counts(self) -> dict[str, int]:
        return dict(self._counts)

    def get_stats(self) -> dict[str, int | float]:
        """Return tensor-network cost statistics when available."""
        return dict(self._stats)


class Job:
    """Finished job. Simulation runs synchronously, so result() returns immediately."""

    def __init__(self, result: Result) -> None:
        self._result = result

    def result(self) -> Result:
        return self._result


class Simulator:
    """Sample measurement counts using a registered engine.

    Engine settings are checked at construction. Pass shots and seed to run().
    """

    def __init__(self, method: str = "dense", **options: Any) -> None:
        self._engine = get_engine(method)
        try:
            inspect.signature(self._engine.sample_counts).bind(None, 1, seed=None, **options)
        except TypeError as exc:
            raise ValueError(f"invalid options for method {method!r}: {exc}") from None
        self.method = method
        self.options = options

    def run(self, circuit: QuantumCircuit, shots: int = 1024, seed: SeedLike = None) -> Job:
        ir = from_qiskit(circuit, decompose_wide_gates=self.method == "ttn")
        run_with_state = getattr(self._engine, "run", None)
        stats = {}
        if run_with_state is None:
            flat = self._engine.sample_counts(ir, shots, seed=seed, **self.options)
        elif not ir.num_qubits:
            check_sampling_args(ir, shots)
            flat = {"0" * ir.num_clbits: shots}
        else:
            flat, state = run_with_state(ir, shots, seed=seed, **self.options)
            stats = asdict(state.stats)
        counts: dict[str, int] = {}
        for key, count in flat.items():
            formatted = _split_registers(circuit, key)
            counts[formatted] = counts.get(formatted, 0) + count
        return Job(Result(counts, stats))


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
