"""Front end: convert a Qiskit QuantumCircuit into the sqsim IR.

This is the only module (besides the public simulator wrapper) that knows about
Qiskit's data model. Engines consume Circuit objects exclusively.

Supported input
---------------
* Any unitary operation: standard gates, UnitaryGate, composite gates such
  as QFTGate, and gate-only sub-circuits appended via to_instruction().
  The matrix comes from Qiskit itself, so no basis-gate transpilation is needed.
* measure, as long as each measured qubit is not acted on afterwards
  (terminal measurement) and each clbit is written at most once.
* barrier and delay are ignored (no effect on an ideal simulation).

Everything else (reset, control flow such as if_test, mid-circuit
measurement, unbound parameters) raises UnsupportedCircuitError.
"""

from __future__ import annotations

import numbers
from dataclasses import replace

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ControlFlowOp, Gate as QiskitGate, Instruction, ParameterExpression
from qiskit.circuit.library import UnitaryGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator

from sqsim.ir import Circuit, Gate, Measure

_IGNORED = frozenset({"barrier", "delay"})


class UnsupportedCircuitError(ValueError):
    """The circuit uses a feature the sqsim front end cannot represent."""


def from_qiskit(qc: QuantumCircuit, *, decompose_wide_gates: bool = False) -> Circuit:
    """Convert qc to an IR :class:~sqsim.ir.Circuit.

    Qubit/clbit indices are Qiskit's flat indices (qc.find_bit(bit).index),
    and gate matrices keep Qiskit's little-endian ordering, so no bit
    reordering happens here. When requested, wider operations are synthesized
    into one- and two-qubit gates for the TTN engine.
    """
    if qc.parameters:
        names = ", ".join(sorted(p.name for p in qc.parameters))
        raise UnsupportedCircuitError(
            f"circuit has unbound parameters ({names}); "
            "bind them first with qc.assign_parameters({...})"
        )

    circuit = Circuit(
        num_qubits=qc.num_qubits,
        num_clbits=qc.num_clbits,
        global_phase=float(qc.global_phase),
    )
    measured_qubits: set[int] = set()
    written_clbits: set[int] = set()

    for position, inst in enumerate(qc.data):
        op = inst.operation
        name = op.name
        qubits = tuple(qc.find_bit(q).index for q in inst.qubits)
        # Used for debugging errors
        where = f"instruction {position} ({name!r} on qubits {qubits})"

        if name in _IGNORED:
            continue

        if name == "measure":
            (qubit,) = qubits
            (clbit,) = (qc.find_bit(c).index for c in inst.clbits)
            if qubit in measured_qubits:
                raise UnsupportedCircuitError(f"{where}: qubit {qubit} is measured twice")
            if clbit in written_clbits:
                raise UnsupportedCircuitError(f"{where}: clbit {clbit} is written twice")
            measured_qubits.add(qubit)
            written_clbits.add(clbit)
            circuit.add_measure(Measure(qubit=qubit, clbit=clbit))
            continue

        if isinstance(op, ControlFlowOp):
            raise UnsupportedCircuitError(f"{where}: control flow is not supported")

        touched = measured_qubits.intersection(qubits)
        if touched:
            raise UnsupportedCircuitError(
                f"{where}: acts on already-measured qubit(s) {sorted(touched)}; "
                "only terminal measurements are supported"
            )

        if decompose_wide_gates and len(qubits) > 2:
            if op.num_clbits:
                raise UnsupportedCircuitError(f"{where}: operation uses classical bits")
            gates, phase = _lower_to_pairs(op, qubits, where)
            circuit.global_phase += phase
            for gate in gates:
                circuit.add_gate(gate)
            continue

        circuit.add_gate(
            Gate(
                name=name,
                qubits=qubits,
                matrix=_unitary(op, where),
                params=_numeric_params(op),
            )
        )

    return circuit


def lower_gate(gate: Gate) -> tuple[list[Gate], float]:
    """Synthesize a unitary already stored in the IR into one- and two-qubit gates."""
    return _lower_to_pairs(UnitaryGate(gate.matrix), gate.qubits, f"gate {gate.name!r}")


def _lower_to_pairs(
    op: Instruction, qubits: tuple[int, ...], where: str
) -> tuple[list[Gate], float]:
    local = QuantumCircuit(len(qubits))
    local.append(op, range(len(qubits)))
    try:
        compiled = transpile(local, basis_gates=["u", "cx"], optimization_level=0)
    except QiskitError as exc:
        if isinstance(op, UnitaryGate):
            raise UnsupportedCircuitError(f"{where}: could not synthesize a two-qubit gate basis") from exc
        # Some Qiskit gates expose a matrix but no definition for the transpiler.
        return _lower_to_pairs(UnitaryGate(_unitary(op, where)), qubits, where)
    lowered = from_qiskit(compiled)
    gates = [replace(gate, qubits=tuple(qubits[q] for q in gate.qubits)) for gate in lowered.gates]
    return gates, lowered.global_phase


def _unitary(op: Instruction, where: str) -> np.ndarray:
    """Return the unitary matrix of op in Qiskit's little-endian ordering."""
    if op.num_clbits:
        raise UnsupportedCircuitError(f"{where}: operation uses classical bits")
    if isinstance(op, QiskitGate):
        try:
            return op.to_matrix()
        except (AttributeError, QiskitError, TypeError):
            pass  # no direct matrix; fall back to synthesizing from its definition
    try:
        # Operator recurses through op.definition, which covers composite gates
        # and gate-only sub-circuits appended with to_instruction().
        return Operator(op).data
    except QiskitError as exc:
        raise UnsupportedCircuitError(f"{where}: not a unitary operation") from exc


def _numeric_params(op: Instruction) -> tuple[float, ...]:
    """Real scalar params of op. Non-scalar params (e.g. UnitaryGate's matrix) are dropped."""
    out = []
    for p in op.params:
        if isinstance(p, ParameterExpression):
            out.append(float(p))  # parameters are bound (checked in from_qiskit)
        elif isinstance(p, numbers.Real):
            out.append(float(p))
    return tuple(out)
