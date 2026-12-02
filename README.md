# sparse-quantum-simulator

A gate-based quantum circuit simulator for Python that improves compute and memory efficiency by exploiting circuit structure. It is designed as a drop-in replacement for Qiskit's built-in simulators.

This is a course project for CSC 569 (Quantum Computing), a graduate class at North Carolina State University.

> **Status:** Early development. The Qiskit front end, the `Simulator.run()` API,
> a dense state-vector baseline engine, and a matrix product state (MPS) engine
> work and are tested against Qiskit Aer. A tree tensor network (TTN) engine is
> in progress; structured (sparse) gate application and GPU support are planned.

## Development setup

Requires Python 3.11 or newer (tested on 3.14).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,bench]"
pytest
```

The `dev` extra installs `pytest` and `qiskit-aer`, which serves as the reference simulator. The `bench` extra installs `supermarq` for generating benchmark circuits. The package is imported as `sqsim`.

## Usage

```python
import sqsim

# Dense state vector (default): exact, memory 16 * 2**n bytes.
counts = sqsim.Simulator().run(qc, shots=1024).result().get_counts()

# Matrix product state: exact by default, approximate if the bond dimension is capped.
sim = sqsim.Simulator(method="mps", max_bond_dimension=64)
counts = sim.run(qc, shots=1024, seed=7).result().get_counts()
```

Circuits may use any unitary gate Qiskit can give a matrix for, plus terminal
measurements. Mid-circuit measurement, reset, and classical control flow are not
supported yet.

### Engines

| `method` | Engine | Options |
| --- | --- | --- |
| `"dense"` | Full state vector; the correctness baseline | none |
| `"mps"` | Matrix product state on a chain of qubits; non-adjacent gates are made adjacent with SWAPs | `max_bond_dimension` (default unlimited), `cutoff` (relative discarded weight per SVD, default `1e-24`), `layout` (qubit placed on each chain site) |

Unknown methods and misspelled options raise `ValueError` when the
`Simulator` is constructed.

To add an engine (for example the TTN engine), create a module in
`src/sqsim/engines/` that defines
`sample_counts(circuit, shots, seed=None, *, <options>) -> dict[str, int]` and
register it with one line in `ENGINES` in `src/sqsim/engines/__init__.py`. It
is then available through `Simulator(method=...)` and is automatically covered
by the shared tests in `tests/test_engines.py`.

## Motivation

Access to quantum hardware is limited, and today's devices produce unreliable results because of decoherence and hardware fragility. Classical simulators give programmers a way to run quantum circuits without hardware, and their noiseless execution lets researchers separate algorithm bugs from hardware errors.

The cost is scale: a full state vector doubles in size with every added qubit, so memory use grows exponentially. Dense matrix simulation also stores and processes every matrix entry, even when most entries are zero or follow a predictable pattern. This project reduces that unnecessary storage and computation by using the algebraic structure of circuit operations.

## Approach

### Sparse representations

Most gates in realistic circuits are highly structured: phase gates are diagonal, CNOT and Toffoli are permutations, and controlled gates leave half the state untouched. The simulator will:

- Classify gates by their structure and store each in a correspondingly compact form
- Apply gates directly to the state rather than building large operators
- Combine sequences of structured gates into a single operation where possible

### Tensor networks

Treating a circuit as a network of connected tensors, rather than a fixed sequence of matrix multiplications, makes the contraction order a choice. The project will explore:

- Search strategies for finding good contraction paths
- When memory limits make it worthwhile to trade extra computation for a smaller footprint
- Matrix product states (MPS) for circuits with chain-like connectivity
- Qubit reordering, since keeping the declared qubit order can place interacting qubits far apart

### Specialized operations

- Carry gate structure into the tensor network, so diagonal and permutation gates cost far less than general gates
- Identify portions of a circuit that belong to classes with known efficient simulation methods and route them accordingly
- Parallelize within individual operations and across independent parts of a contraction, targeting the ARC cluster

## Planned implementation

The library will accept Qiskit `QuantumCircuit` objects. The simulator class will provide a `run` function that returns a result object containing a counts dictionary of measurement outcomes.

Internally, the simulator will:

1. Convert the `QuantumCircuit` into the engine's representation, accounting for Qiskit's qubit endianness
2. Simulate the circuit with an MPS-based engine, with possible extension to tree tensor networks (TTNs) if time permits
3. Run tensor calculations with GPU parallelism, likely using PyTorch

## Evaluation

Test circuits of varying size and type, such as GHZ and Mermin-Bell, will be generated with the [SupermarQ](https://arxiv.org/abs/2202.11045) benchmark library. Each circuit will run on both Qiskit's simulators and this one, and the results will be compared on:

| Metric | Method |
| --- | --- |
| Correctness | Hellinger fidelity |
| Time | Wrapping the simulator calls |
| Memory usage | Peak resident memory of a fresh process that runs a single simulation, so Aer's C++ allocations and ours are counted the same way. For our engines we also report the size of the simulated state (16·2ⁿ bytes for dense, the peak total of the site tensors for MPS). Measuring GPU memory is still to be decided. |

## References

- R. Orús, *A Practical Introduction to Tensor Networks: Matrix Product States and Projected Entangled Pair States*, [arXiv:1306.2164](https://arxiv.org/abs/1306.2164)
- U. Schollwöck, *The density-matrix renormalization group in the age of matrix product states*, [arXiv:1008.3477](https://arxiv.org/abs/1008.3477)
- G. Vidal, *Efficient classical simulation of slightly entangled quantum computations*, [arXiv:quant-ph/0301063](https://arxiv.org/abs/quant-ph/0301063)
- T. Tomesh et al., *SupermarQ: A Scalable Quantum Benchmark Suite*, [arXiv:2202.11045](https://arxiv.org/abs/2202.11045)
