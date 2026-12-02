"""MPS engine: exact statevectors, layouts, wide circuits, truncation and stats."""

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector, hellinger_fidelity
from qiskit_aer import AerSimulator

from sqsim.convert import from_qiskit
from sqsim.engines import mps


def ghz(n, measure=True):
    qc = QuantumCircuit(n, n if measure else 0)
    qc.h(0)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    if measure:
        qc.measure(range(n), range(n))
    return qc


def brickwork(n, layers, seed):
    """Random 2-qubit gates on neighbouring pairs: entanglement grows with depth."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for layer in range(layers):
        for q in range(layer % 2, n - 1, 2):
            qc.ry(rng.uniform(0, np.pi), q)
            qc.rz(rng.uniform(0, np.pi), q + 1)
            qc.cx(q, q + 1)
    return qc


# --- exact statevectors ----------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_statevector_random(seed):
    # max_operands=3 gives non-adjacent 2- and 3-qubit gates, so SWAPs are exercised.
    qc = random_circuit(7, 10, max_operands=3, seed=seed)
    np.testing.assert_allclose(mps.statevector(from_qiskit(qc)), Statevector(qc).data, atol=1e-10)


def test_statevector_qft_block_gate():
    qc = QuantumCircuit(5)
    qc.h([0, 2])
    qc.append(QFTGate(4), [3, 0, 4, 1])  # one 4-qubit gate on scattered qubits
    np.testing.assert_allclose(mps.statevector(from_qiskit(qc)), Statevector(qc).data, atol=1e-10)


def test_statevector_includes_global_phase():
    qc = QuantumCircuit(1, global_phase=np.pi / 3)
    qc.h(0)
    np.testing.assert_allclose(mps.statevector(from_qiskit(qc)), Statevector(qc).data)


@pytest.mark.parametrize("layout", [[4, 3, 2, 1, 0], [2, 0, 4, 1, 3]])
def test_layout_does_not_change_state(layout):
    qc = random_circuit(5, 8, max_operands=2, seed=5)
    np.testing.assert_allclose(
        mps.statevector(from_qiskit(qc), layout=layout), Statevector(qc).data, atol=1e-10
    )


def test_default_cutoff_is_exact():
    final = mps.simulate(from_qiskit(random_circuit(8, 12, max_operands=3, seed=2)))
    # The default cutoff only drops floating-point noise (~1e-30 relative weight).
    assert final.stats.fidelity_estimate > 1 - 1e-12
    assert final.stats.discarded_weight < 1e-12


# --- sampling --------------------------------------------------------------------


def test_matches_aer_mps():
    qc = random_circuit(8, 8, max_operands=2, seed=9, measure=True)
    aer = AerSimulator(method="matrix_product_state", seed_simulator=7)
    theirs = aer.run(transpile(qc, aer), shots=20_000).result().get_counts()
    ours = mps.sample_counts(from_qiskit(qc), 20_000, seed=1)
    assert hellinger_fidelity(ours, theirs) > 0.99


def test_wide_ghz():
    # 100 measured qubits: beyond the dense engine and beyond 64-bit outcome indices.
    n = 100
    counts, final = mps.run(from_qiskit(ghz(n)), 2000, seed=0)
    assert set(counts) == {"0" * n, "1" * n}
    assert abs(counts["0" * n] - 1000) < 150
    assert final.stats.max_bond_dimension == 2
    assert final.stats.num_swaps == 0


def test_branching_sampler_counts_distinct_outcomes():
    # 1M shots of GHZ should still produce exactly two outcomes, quickly.
    counts = mps.sample_counts(from_qiskit(ghz(30)), 1_000_000, seed=0)
    assert len(counts) == 2 and sum(counts.values()) == 1_000_000


# --- stats and truncation --------------------------------------------------------


def test_long_range_gate_inserts_swaps():
    qc = QuantumCircuit(6)
    qc.h(0)
    qc.cx(0, 5)
    final = mps.simulate(from_qiskit(qc))
    assert final.stats.num_swaps == 4
    np.testing.assert_allclose(final.to_statevector(), Statevector(qc).data, atol=1e-12)


def test_layout_can_remove_swaps():
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.cx(0, 3)
    qc.cx(3, 1)
    qc.cx(1, 2)
    assert mps.simulate(from_qiskit(qc), layout=[0, 3, 1, 2]).stats.num_swaps == 0


def test_bond_dimension_is_capped():
    c = from_qiskit(brickwork(10, 20, seed=0))
    exact = mps.simulate(c)
    capped = mps.simulate(c, max_bond_dimension=4)
    assert exact.stats.max_bond_dimension > 4
    assert max(capped.bond_dimensions) <= 4
    assert capped.stats.max_bond_dimension == 4
    assert 0 < capped.stats.fidelity_estimate < 1
    assert capped.stats.discarded_weight > 0
    np.testing.assert_allclose(np.linalg.norm(capped.to_statevector()), 1.0)


def test_fidelity_estimate_tracks_true_fidelity():
    qc = brickwork(10, 20, seed=1)
    c = from_qiskit(qc)
    capped = mps.simulate(c, max_bond_dimension=8)
    true = abs(np.vdot(Statevector(qc).data, capped.to_statevector())) ** 2
    # The product of per-SVD fidelities is an estimate, not a bound; it should be close.
    assert abs(capped.stats.fidelity_estimate - true) < 0.05


def test_product_state_has_bond_dimension_one():
    qc = QuantumCircuit(5)
    qc.h(range(5))
    qc.rz(0.3, 2)
    final = mps.simulate(from_qiskit(qc))
    assert final.bond_dimensions == [1, 1, 1, 1]
    assert final.stats.peak_state_bytes == 5 * 2 * 16


# --- argument validation ----------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [{"layout": [0, 0, 1]}, {"layout": [0, 1]}, {"max_bond_dimension": 0}, {"cutoff": -1.0}],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        mps.MPS(3, **kwargs)
