# sparse-quantum-simulator

A gate-based quantum circuit simulator for Python that improves compute and memory efficiency by exploiting circuit structure. It is designed as a drop-in replacement for Qiskit's built-in simulators.

This is a course project for CSC 569 (Quantum Computing), a graduate class at North Carolina State University.

The CPU simulator provides dense state-vector, matrix product state (MPS), and
balanced tree tensor network (TTN) engines through the same counts API.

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

result = sqsim.Simulator(method="mps", layout="interaction").run(qc, seed=42).result()
counts = result.get_counts()
stats = result.get_stats()

counts = sqsim.Simulator(method="ttn", max_bond_dimension=16).run(qc).result().get_counts()
```

`dense` is the default. The tensor-network engines accept an optional maximum
bond dimension and a relative discarded-weight `cutoff` per split (default
`1e-24`). Setting `cutoff=0` and leaving the bond dimension uncapped keeps all
nonzero singular values. MPS accepts the declared qubit order, an explicit
permutation, or the `"interaction"` heuristic. TTN uses a balanced tree in
declared qubit order and synthesizes gates wider than two qubits into one- and
two-qubit gates. Both tensor-network engines sample counts directly from their
tensors. The frontend supports unitary gates and terminal measurements.

Unknown methods and unsupported or misspelled options raise `ValueError`
when constructing `Simulator`. Pass `shots` and `seed` to `run()`.

To add an engine, define `sample_counts(circuit, shots, seed=None, *, ...)`
with explicit engine options and register the module in
`src/sqsim/engines/__init__.py`. The simulator loads the selected engine on
demand, and the shared tests in `tests/test_engines.py` cover each registered engine.

## Demo notebook

[notebooks/demo.ipynb](notebooks/demo.ipynb) walks through the library with
code and explanations: running circuits on every engine against Qiskit Aer,
gate classification, exact-state checks, a 60-qubit GHZ state, speed against
Aer MPS on an Ising chain, the bond-cap speed/accuracy trade-off, qubit
reordering, and the unsupported mid-circuit cases. It runs in under a minute.

```bash
pip install -e ".[dev,notebook]"
jupyter lab notebooks/demo.ipynb
```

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

## CPU implementation

The dense baseline contracts each gate into the full state vector. MPS uses
adjacent SWAPs to route nonlocal gates. TTN factors a two-qubit gate into a
short sum of local operators, applies it along the tree path, and compresses
the resulting bonds. Diagonal two-qubit gates have a direct factorization.
General circuit contraction-path search is future work.

## Evaluation

The local CPU benchmark compares all three engines, MPS with reordering, and
Aer state-vector and MPS. It uses SupermarQ GHZ, Mermin–Bell, and Hamiltonian
Simulation circuits plus seeded random circuits with chain, shuffled-chain,
and all-to-all connectivity. See the [evaluation](EVALUATION.md) for results.

```bash
python benchmarks/benchmark.py --sizes 4 8 --random-depths 4 8 --repeats 3 --bond-caps 4
```

The runner writes raw JSON Lines records and a Markdown summary under
`results/`. It times simulator setup through counts after preparing a common
gate sequence. A fresh worker measures peak process RSS. Tensor storage
statistics, dense state size, and Hellinger fidelity against independent Aer
samples are also recorded. Use `--max-dense-qubits` to set the dense cutoff and `--timeout`
to limit each worker. For a quick smoke run, use `--sizes 4 --random-depths 2
--repeats 1 --shots 256`.

## References

- R. Orús, *A Practical Introduction to Tensor Networks: Matrix Product States and Projected Entangled Pair States*, [arXiv:1306.2164](https://arxiv.org/abs/1306.2164)
- U. Schollwöck, *The density-matrix renormalization group in the age of matrix product states*, [arXiv:1008.3477](https://arxiv.org/abs/1008.3477)
- G. Vidal, *Efficient classical simulation of slightly entangled quantum computations*, [arXiv:quant-ph/0301063](https://arxiv.org/abs/quant-ph/0301063)
- T. Tomesh et al., *SupermarQ: A Scalable Quantum Benchmark Suite*, [arXiv:2202.11045](https://arxiv.org/abs/2202.11045)
