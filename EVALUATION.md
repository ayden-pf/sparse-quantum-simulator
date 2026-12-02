# Sparse quantum simulator evaluation

The simulator exposes three CPU methods for Qiskit circuits with terminal
measurements. The dense engine is the reference for small circuits. MPS trades
full state-vector storage for a chain of tensors, with optional qubit
reordering to reduce routing. TTN uses a balanced binary tree and performs
two-qubit updates along the unique path between the target leaves. Both
tensor-network engines sample directly from their stored states.

## Methods

The benchmark compares `sqsim` dense, MPS, reordered MPS, and TTN with Qiskit
Aer state-vector and MPS. Each engine receives the same circuit expressed in
a shared gate basis. Times cover simulator setup through counts, including
Aer-specific compilation. Peak RSS is measured in a fresh worker process and
includes imports and backend memory. Engine-reported tensor bytes describe
stored tensors at update points. They exclude SVD workspace and sampling
buffers.

Runs used one CPU thread on arm64 macOS with Python 3.12, Qiskit 2.6.2, and
Aer 0.18.4. Reported times are medians of three independently seeded trials.
Random-circuit trials used 512 shots. SupermarQ trials used 1,024 shots.
Hellinger fidelity compares independent samples against Aer. The Aer-to-Aer
comparison provides a sampling baseline when the outcome space is large.
For GHZ beyond Aer's supported width, fidelity uses the exact distribution
with half the probability on each of the two bitstrings.

## SupermarQ circuits

All 270 SupermarQ reference and comparison runs completed for GHZ,
Mermin–Bell, and Hamiltonian Simulation at 4, 8, and 12 qubits.

| 12-qubit circuit | Dense ms | MPS ms | TTN ms | TTN fidelity | Aer state-vector fidelity baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| GHZ | 0.67 | 1.06 | 3.06 | 0.9999 | 0.9999 |
| Mermin–Bell | 5.46 | 13.69 | 30.00 | 1.0000 | 1.0000 |
| Hamiltonian Simulation | 1.90 | 1.98 | 41.27 | 0.6897 | 0.6708 |

The compact GHZ and Mermin–Bell outcome distributions yield near-unit
sampled fidelity. Hamiltonian Simulation has a broader distribution, and
independent samples from Aer show a similar drop in fidelity at this shot
count.

## Low-entanglement scaling

GHZ had maximum retained bond dimension 2 for both tensor-network engines.
At 22 qubits, MPS and TTN each used about 93 MiB peak process RSS, compared
with 381 MiB for `sqsim` dense and 148 MiB for Aer state-vector. Aer MPS used
84 MiB. The small tensor payloads help explain why peak process RSS remained
close to the interpreter and library footprint as qubit count rose.

| GHZ qubits | Dense ms | MPS ms | TTN ms | MPS peak tensor KiB | TTN peak tensor KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 | 36.96 | 1.48 | 5.65 | 2.38 | 4.41 |
| 22 | 903.63 | 1.60 | 5.99 | 2.62 | 4.64 |
| 32 | — | 2.07 | 8.96 | 3.88 | 6.42 |
| 65 | — | 3.72 | 20.56 | 8.00 | 12.47 |

The sweep limited dense methods to 22 qubits. At 65 qubits this Aer build
reported a 63-qubit MPS target limit. Both `sqsim` tensor-network methods
returned the two expected bitstrings in all three trials and reached
median Hellinger fidelity of 0.99986 against the exact GHZ distribution.

## Routing and sampling

All 540 random-circuit reference and comparison runs completed. The sweep
covered 4, 8, and 12 qubits, 3 and 6 random layers, and chain, shuffled-chain,
and all-to-all interactions.

| 12 qubits, 6 layers | Dense ms | MPS ms | Reordered MPS ms | TTN ms | MPS SWAPs before and after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chain | 2.81 | 3.40 | 3.50 | 103.41 | 0 to 0 |
| Shuffled chain | 2.81 | 4.86 | 3.51 | 233.55 | 45 to 0 |
| All-to-all | 2.95 | 13.94 | 13.90 | 256.23 | 67 to 63 |

The interaction layout recovered a contiguous chain in the shuffled-chain
case. A small SWAP reduction on the all-to-all case produced little runtime
change. Dense was the fastest `sqsim` method on these circuit sizes. TTN's
sampler must contract tree environments for each surviving prefix, which
makes a broad distribution more expensive to sample than a distribution
with a few supported outcomes.

The 12-qubit all-to-all case had a median sampled Hellinger fidelity of 0.063
for Aer against an independent Aer reference. Uncapped TTN and MPS measured
0.062 and 0.069 respectively. Exact state-vector comparisons for that circuit
showed maximum amplitude errors below `1e-15` for TTN and both MPS layouts.

## Truncation

A maximum bond dimension of 4 cut the peak tensor payload on the same
12-qubit all-to-all circuit. The exact squared overlap with the dense state
fell to 0.091 for MPS and 0.054 for TTN. Both uncapped runs reached bond
dimension 64 and agreed with dense to numerical precision.

| Engine | Uncapped peak tensor KiB | Bond cap 4 peak tensor KiB | Bond cap 4 squared overlap |
| --- | ---: | ---: | ---: |
| MPS | 170.6 | 4.6 | 0.091 |
| TTN | 781.4 | 17.4 | 0.054 |

The cap exposes a practical memory and accuracy trade-off. On this circuit,
a cap of 4 discards substantial entanglement.

## Structured two-qubit gates

For diagonal two-qubit gates, TTN builds the two local factors directly
from the four phases. A state-evolution experiment used eight qubits,
initialized with Hadamards, and 20 layers of four controlled-phase gates
across the root. In each zero-indexed layer `l`, qubit `q` from 0 through 3
controlled qubit `4 + (q + l) % 4` with angle `(l + 1) / 13` radians.
The resulting state vectors agreed within `1e-10`. Across 18 alternating
trials per implementation, median evolution time was 29.57 ms for direct
factors and 30.74 ms for a generic operator SVD. The rest of the tree
update was identical in both runs.

## Reproduction

```bash
python benchmarks/benchmark.py \
  --families random-chain random-shuffled random-global \
  --sizes 4 8 12 --random-depths 3 6 --repeats 3 --shots 512 \
  --bond-caps 4 --timeout 35 \
  --output results/local-random.jsonl --summary results/local-random.md

python benchmarks/benchmark.py \
  --families ghz mermin-bell hamiltonian --sizes 4 8 12 \
  --repeats 3 --shots 1024 --bond-caps 4 --timeout 45 \
  --output results/local-supermarq.jsonl --summary results/local-supermarq.md

python benchmarks/benchmark.py \
  --families ghz --sizes 20 22 32 65 --repeats 3 --shots 1024 --timeout 60 \
  --output results/local-ghz-scaling.jsonl --summary results/local-ghz-scaling.md
```

The raw run records include simulator and circuit seeds, software versions,
shots, gate counts, timings, memory, counts, and engine statistics. For the
exact truncation comparison, generate the 12-qubit, six-layer all-to-all
circuit with the `circuit_seed` in the raw records and compare each engine's
state vector to the dense vector using the squared absolute inner product.
