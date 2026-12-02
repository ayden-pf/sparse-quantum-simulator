"""Contract tests run against every engine in sqsim.engines.ENGINES.

A newly registered engine is picked up here automatically. Engine-specific
behaviour (statevectors, truncation, stats, ...) belongs in its own test file.
"""

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector, hellinger_fidelity

from sqsim.convert import from_qiskit
from sqsim.engines import ENGINES, get_engine

SHOTS = 20_000


@pytest.fixture(params=list(ENGINES))
def engine(request):
    return get_engine(request.param)


def exact_probs(qc):
    """Exact outcome probabilities of qc, whose qubit q is measured into clbit q."""
    return Statevector(qc.remove_final_measurements(inplace=False)).probabilities_dict()


def test_unknown_engine():
    with pytest.raises(ValueError, match="unknown method"):
        get_engine("nope")


@pytest.mark.parametrize("seed", range(5))
def test_random_circuit_distribution(engine, seed):
    qc = random_circuit(6, 8, max_operands=3, seed=seed)
    qc.measure_all()
    counts = engine.sample_counts(from_qiskit(qc), SHOTS, seed=seed)
    assert sum(counts.values()) == SHOTS
    assert all(len(k) == 6 for k in counts)
    assert hellinger_fidelity(counts, exact_probs(qc)) > 0.99


def test_deterministic_with_permuted_and_unmeasured_clbits(engine):
    qc = QuantumCircuit(4, 5)
    qc.x([1, 2])
    qc.cx(2, 0)  # state |0111> (q3..q0)
    qc.measure([0, 1, 2, 3], [4, 0, 3, 1])  # clbit 2 is never written
    assert engine.sample_counts(from_qiskit(qc), 100, seed=0) == {"11001": 100}


def test_partial_measurement_ghz(engine):
    qc = QuantumCircuit(5, 2)
    qc.h(0)
    for q in range(4):
        qc.cx(q, q + 1)
    qc.measure([1, 4], [0, 1])
    counts = engine.sample_counts(from_qiskit(qc), 1000, seed=3)
    assert set(counts) <= {"00", "11"}
    assert sum(counts.values()) == 1000


def test_same_seed_same_counts(engine):
    qc = random_circuit(5, 6, seed=11)
    qc.measure_all()
    c = from_qiskit(qc)
    assert engine.sample_counts(c, 500, seed=42) == engine.sample_counts(c, 500, seed=42)


def test_large_shot_totals_stay_exact(engine):
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    shots = 2**53 + 1
    assert engine.sample_counts(from_qiskit(qc), shots, seed=1) == {"0": shots}


def test_input_validation(engine):
    with pytest.raises(ValueError):
        engine.sample_counts(from_qiskit(QuantumCircuit(1)), 10)  # no clbits
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with pytest.raises(ValueError):
        engine.sample_counts(from_qiskit(qc), 0)
