"""Public Simulator API, checked against Aer."""

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Clbit
from qiskit.quantum_info import hellinger_fidelity
from qiskit_aer import AerSimulator

import sqsim


def aer_counts(qc, shots):
    aer = AerSimulator(seed_simulator=7)
    return aer.run(transpile(qc, aer), shots=shots).result().get_counts()


def test_run_bell_matches_aer():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    counts = sqsim.Simulator().run(qc, shots=10_000, seed=1).result().get_counts()
    assert set(counts) <= {"00", "11"}
    assert sum(counts.values()) == 10_000
    assert hellinger_fidelity(counts, aer_counts(qc, 10_000)) > 0.99


def test_register_spacing_matches_aer():
    q, a, b = QuantumRegister(3), ClassicalRegister(1, "a"), ClassicalRegister(2, "b")
    qc = QuantumCircuit(q, a, b)
    qc.x(1)
    qc.measure([0, 1, 2], [0, 1, 2])  # a[0]=q0=0, b[0]=q1=1, b[1]=q2=0
    ours = sqsim.Simulator().run(qc, shots=100, seed=0).result().get_counts()
    assert ours == aer_counts(qc, 100) == {"01 0": 100}


def test_default_shots():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    assert sqsim.Simulator().run(qc).result().get_counts() == {"0": 1024}


def test_register_formatting_combines_counts_for_matching_keys():
    qc = QuantumCircuit(3)
    qc.add_bits([Clbit()])
    qc.add_register(ClassicalRegister(1, "a"), ClassicalRegister(1, "b"))
    qc.h(0)
    qc.measure(range(3), range(3))
    assert sqsim.Simulator().run(qc, shots=100, seed=1).result().get_counts() == {"0 0": 100}


# --- engine selection ----------------------------------------------------------

import pytest  # noqa: E402
from qiskit.circuit.random import random_circuit  # noqa: E402

from sqsim.engines import ENGINES  # noqa: E402


@pytest.mark.parametrize("method", list(ENGINES))
def test_every_method_matches_aer(method):
    qc = random_circuit(6, 6, max_operands=2, seed=4, measure=True)
    ours = sqsim.Simulator(method=method).run(qc, shots=10_000, seed=1).result().get_counts()
    assert hellinger_fidelity(ours, aer_counts(qc, 10_000)) > 0.99


def test_mps_options_are_passed_through():
    qc = QuantumCircuit(40, 40)
    qc.h(0)
    for q in range(39):
        qc.cx(q, q + 1)
    qc.measure(range(40), range(40))
    sim = sqsim.Simulator(method="mps", max_bond_dimension=2)
    counts = sim.run(qc, shots=100, seed=0).result().get_counts()
    assert set(counts) <= {"0" * 40, "1" * 40}


def test_unknown_method():
    with pytest.raises(ValueError, match="unknown method"):
        sqsim.Simulator(method="nope")


def test_bad_option_fails_at_construction():
    with pytest.raises(ValueError, match="invalid options"):
        sqsim.Simulator(method="dense", max_bond_dimension=4)  # dense has no options
    with pytest.raises(ValueError, match="invalid options"):
        sqsim.Simulator(method="mps", max_bond_dim=4)  # typo
