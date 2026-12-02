"""Check tensor-network evolution, sampling, and truncation against references."""

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector, hellinger_fidelity, random_unitary
from qiskit_aer import AerSimulator

from sqsim import Simulator
from sqsim.convert import from_qiskit
from sqsim.engines import dense, mps, ttn


@pytest.mark.parametrize("engine", [mps, ttn])
@pytest.mark.parametrize("seed", range(5))
def test_statevector_matches_dense(engine, seed):
    qc = random_circuit(5, 8, max_operands=2, seed=seed)
    qc.global_phase = 0.4
    qc.unitary(random_unitary(4, seed=seed), [4, 0])
    qc.cp(0.37, 1, 4)
    circuit = from_qiskit(qc)
    np.testing.assert_allclose(engine.statevector(circuit), dense.statevector(circuit), atol=1e-10)


@pytest.mark.parametrize("method", ["mps", "ttn"])
def test_partial_counts_match_aer(method):
    q = QuantumRegister(5)
    a = ClassicalRegister(1, "a")
    b = ClassicalRegister(2, "b")
    qc = QuantumCircuit(q, a, b)
    qc.h(q[4])
    qc.cx(q[4], q[0])
    qc.ry(0.5, q[1])
    qc.measure(q[0], b[1])
    qc.measure(q[4], a[0])

    shots = 8192
    simulator = Simulator(method=method)
    result = simulator.run(qc, shots, seed=1).result()
    counts = result.get_counts()
    reference = AerSimulator(method="matrix_product_state", seed_simulator=7)
    expected = reference.run(qc, shots=shots).result().get_counts()
    assert set(counts) == {"00 0", "10 1"}
    assert sum(counts.values()) == shots
    assert counts == simulator.run(qc, shots, seed=1).result().get_counts()
    assert hellinger_fidelity(counts, expected) > 0.99
    assert result.get_stats()["max_bond_dimension"] == 2


@pytest.mark.parametrize("engine", [mps, ttn])
def test_bond_cap_discards_entanglement_and_keeps_norm(engine):
    qc = QuantumCircuit(5)
    qc.ry(0.8, 0)
    qc.cx(0, 4)
    circuit = from_qiskit(qc)
    state = engine.simulate(circuit, max_bond_dimension=1)
    assert state.stats.max_bond_dimension == 1
    assert state.stats.discarded_weight > 0
    vector = state.to_statevector()
    np.testing.assert_allclose(np.linalg.norm(vector), 1.0)
    np.testing.assert_allclose(np.abs(vector[0]), 1.0)


def test_mps_interaction_layout_reduces_swaps():
    order = [0, 5, 1, 4, 2, 3]
    qc = QuantumCircuit(len(order))
    qc.h(0)
    for a, b in zip(order, order[1:]):
        qc.cx(a, b)
    circuit = from_qiskit(qc)
    baseline = mps.simulate(circuit)
    reordered = mps.simulate(circuit, layout="interaction")
    assert reordered.stats.num_swaps < baseline.stats.num_swaps
    np.testing.assert_allclose(reordered.to_statevector(), baseline.to_statevector(), atol=1e-12)
    manual = mps.statevector(circuit, layout=order[::-1])
    np.testing.assert_allclose(manual, baseline.to_statevector(), atol=1e-12)


def test_ttn_sampling_matches_exact_complex_marginals():
    qc = QuantumCircuit(5, 2)
    qc.h([0, 2, 4])
    qc.unitary(random_unitary(4, seed=10), [4, 0])
    qc.cp(0.82, 2, 0)
    qc.s(2)
    qc.cx(2, 4)
    qc.measure([4, 0], [1, 0])
    circuit = from_qiskit(qc)
    expected = {f"{i:02b}": p for i, p in enumerate(dense.marginal_probabilities(circuit))}
    counts = ttn.sample_counts(circuit, shots=30_000, seed=31)
    assert hellinger_fidelity(counts, expected) > 0.999


def test_ttn_decomposes_wide_gates_preserving_phase_and_qubit_order():
    qc = QuantumCircuit(5, 1)
    qc.x([0, 4])
    qc.unitary(random_unitary(8, seed=11), [4, 0, 2])
    qc.ccx(4, 0, 2)
    qc.global_phase = 0.7
    qc.measure(2, 0)
    lowered = from_qiskit(qc, decompose_wide_gates=True)
    assert max(gate.num_qubits for gate in lowered.gates) == 2
    original = from_qiskit(qc)
    expected = dense.statevector(original)
    np.testing.assert_allclose(ttn.statevector(lowered), expected, atol=1e-9)
    np.testing.assert_allclose(ttn.statevector(original), expected, atol=1e-9)
    assert sum(Simulator(method="ttn").run(qc, shots=64, seed=3).result().get_counts().values()) == 64


def test_ttn_synthesizes_a_wide_gate_with_only_a_matrix():
    class MatrixOnlyGate(Gate):
        def __init__(self):
            super().__init__("matrix_only", 3, [])

        def to_matrix(self):
            return random_unitary(8, seed=12).data

    qc = QuantumCircuit(3)
    qc.append(MatrixOnlyGate(), [2, 0, 1])
    np.testing.assert_allclose(
        ttn.statevector(from_qiskit(qc, decompose_wide_gates=True)),
        dense.statevector(from_qiskit(qc)),
        atol=1e-9,
    )


def test_ttn_samples_large_ghz_without_a_dense_statevector(monkeypatch):
    def forbid_statevector(_):
        pytest.fail("sampling expanded the tree to a statevector")

    monkeypatch.setattr(ttn.TTN, "to_statevector", forbid_statevector)
    num_qubits = 65
    qc = QuantumCircuit(num_qubits)
    qc.h(0)
    for qubit in range(1, num_qubits):
        qc.cx(qubit - 1, qubit)
    qc.measure_all()
    result = Simulator(method="ttn").run(qc, shots=128, seed=3).result()
    assert set(result.get_counts()) == {"0" * num_qubits, "1" * num_qubits}
    assert result.get_stats()["max_bond_dimension"] == 2


@pytest.mark.parametrize("method", ["dense", "mps", "ttn"])
@pytest.mark.parametrize("qubits", [0, 1])
def test_unmeasured_classical_register(method, qubits):
    qc = QuantumCircuit(qubits, 1)
    assert Simulator(method=method).run(qc, shots=3).result().get_counts() == {"0": 3}


def test_invalid_engine_options():
    with pytest.raises(ValueError, match="unknown method"):
        Simulator(method="unknown")
    with pytest.raises(ValueError, match="invalid options.*layout"):
        Simulator(method="ttn", layout="interaction")
    with pytest.raises(ValueError, match="invalid options.*seed"):
        Simulator(method="ttn", seed=1)


@pytest.mark.parametrize("engine", [mps, ttn])
@pytest.mark.parametrize("seed", [0, 2])
def test_fidelity_estimate_tracks_true_fidelity(engine, seed):
    qc = random_circuit(8, 12, max_operands=2, seed=seed)
    circuit = from_qiskit(qc)
    exact = Statevector(qc).data
    assert engine.simulate(circuit).stats.fidelity_estimate > 1 - 1e-12  # uncapped is exact
    for cap in (4, 8):
        state = engine.simulate(circuit, max_bond_dimension=cap)
        true = abs(np.vdot(exact, np.exp(1j * circuit.global_phase) * state.to_statevector())) ** 2
        # The product of per-SVD fidelities is an estimate, not a bound; it should be close.
        assert state.stats.fidelity_estimate < 1
        assert abs(state.stats.fidelity_estimate - true) < 0.05
