"""Accuracy of the sqsim MPS engine on SupermarQ HamiltonianSimulation (1D TFIM).

Part A (exact): n in SIZES_EXACT, compare the MPS state with Qiskit's exact Statevector.
Part B (large): n=40, no exact reference; use the MPS fidelity estimate and the
sampled magnetization compared with an uncapped run.

Usage: python tfim_accuracy.py [exact|large|all]
"""

import sys
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import supermarq.benchmarks as B
from qiskit import transpile
from qiskit.quantum_info import Statevector

from sqsim.convert import from_qiskit
from sqsim.engines import ttn as engine  # TTN version of tfim_accuracy.py

SIZES_EXACT = (12, 16, 20)
STEPS = range(1, 9)
CAPS = (None, 2, 4, 8, 16, 32)


def tfim(n, steps):
    qc = B.HamiltonianSimulation(n, time_step=1, total_time=steps).qiskit_circuit()
    return transpile(qc, basis_gates=["u", "cx", "measure"], optimization_level=0)


def magnetization(psi, n):
    """Average <Z> over all qubits, from a flat little-endian state vector."""
    probs = np.abs(psi) ** 2
    tensor = probs.reshape((2,) * n)  # axis n-1-q is qubit q
    z = 0.0
    for axis in range(n):
        p = tensor.sum(axis=tuple(a for a in range(n) if a != axis))
        z += p[0] - p[1]
    return z / n


def sampled_magnetization(counts):
    shots = sum(counts.values())
    total = 0.0
    for key, c in counts.items():
        bits = key.replace(" ", "")
        total += c * np.mean([1 - 2 * int(b) for b in bits])
    return total / shots


def part_exact():
    print("n  steps  cap   | bond  state-fidelity  discarded-wt  |mag error|   time ms", flush=True)
    for n in SIZES_EXACT:
        for steps in STEPS:
            qc = tfim(n, steps)
            exact = Statevector(qc.remove_final_measurements(inplace=False)).data
            mag_exact = magnetization(exact, n)
            ir = from_qiskit(qc)
            for cap in CAPS:
                t = time.perf_counter()
                state = engine.simulate(ir, max_bond_dimension=cap)
                elapsed = 1000 * (time.perf_counter() - t)
                psi = np.exp(1j * ir.global_phase) * state.to_statevector()
                fid = abs(np.vdot(exact, psi)) ** 2
                mag_err = abs(magnetization(psi, n) - mag_exact)
                s = state.stats
                print(f"{n:2d} {steps:5d}  {str(cap):5s} | {s.max_bond_dimension:4d}  {fid:14.6f}  "
                      f"{s.discarded_weight:12.2e}  {mag_err:11.2e}  {elapsed:8.1f}", flush=True)


def part_large(n=40, shots=4096):
    print(f"\nn={n}: no exact reference. Magnetization from {shots} samples; "
          "reference = uncapped MPS.", flush=True)
    print("steps  cap   | bond  discarded-wt  magnetization  |diff vs uncapped|  time ms", flush=True)
    for steps in range(1, 7):
        ir = from_qiskit(tfim(n, steps))
        ref = None
        for cap in CAPS:
            t = time.perf_counter()
            counts, state = engine.run(ir, shots, seed=1, max_bond_dimension=cap)
            elapsed = 1000 * (time.perf_counter() - t)
            mag = sampled_magnetization(counts)
            if cap is None:
                ref = mag
            s = state.stats
            print(f"{steps:5d}  {str(cap):5s} | {s.max_bond_dimension:4d}  {s.discarded_weight:12.2e}  "
                  f"{mag:13.4f}  {abs(mag - ref):17.4f}  {elapsed:8.1f}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("exact", "all"):
        part_exact()
    if which in ("large", "all"):
        part_large()
