# Sparse quantum simulator evaluation

`sqsim` provides three CPU engines for Qiskit circuits with terminal
measurements: a dense state vector (the exact reference), a matrix product
state (MPS) with optional qubit reordering, and a balanced tree tensor network
(TTN). This document compares them with each other and with Qiskit Aer's
state-vector and MPS simulators.

**Summary**

- All engines are correct. Up to 22 qubits, every engine's sampled counts are
  as close to the exact distribution as an ideal sampler's at the same shot
  count. Uncapped MPS and TTN reproduce the exact state to fidelity 1.000000 on
  the Ising-chain study.
- On a 1D Ising chain (SupermarQ Hamiltonian Simulation with several time
  steps), `sqsim` MPS is about 7–17× faster than Aer MPS from 20 to 40 qubits, while
  giving the same distribution.
- Capping the MPS bond dimension trades accuracy for speed predictably. At 40
  qubits and 8 steps, a cap of 32 is 12× faster than uncapped, with an estimated
  fidelity of 0.998. The engine's own fidelity estimate matches the true
  fidelity to within 0.007 for caps of 8 and above.
- Below about 20 qubits, the dense engine is usually the fastest `sqsim`
  engine. It is about 1.5–6× slower than Aer state-vector at 20–22 qubits.
- TTN is correct but slower than MPS on every circuit tested here, and less
  accurate at the same bond cap on chain-like circuits.

## Method

`benchmarks/benchmark.py` runs every engine on the same circuit, transpiled to
a shared gate basis, each in a fresh worker process.

- **Engines:** `sqsim` dense, MPS, MPS with the `"interaction"` qubit layout
  (`mps-reordered`) and TTN, plus Aer state-vector (`aer-statevector`) and Aer
  MPS (`aer-mps`).
- **Time:** from simulator construction to counts. Each worker runs the
  simulation once untimed (so imports and first-call setup are excluded) and
  then times a second run. Aer's time includes its own `transpile` and backend
  construction, which costs roughly 50–300 ms per call. Users pay that cost
  too, but it dominates Aer's time on small circuits.
- **Peak RSS:** the whole worker process, including Python and the libraries
  (about 70–80 MiB at baseline).
- **Tensor MiB:** the largest stored state reported by the engine.
- **Fidelity:** Hellinger fidelity of the sampled counts against the exact
  distribution from Qiskit `Statevector`, up to 22 qubits. The
  `exact-sampler` row draws the same number of shots from that exact
  distribution, so it is the best fidelity any correct simulator can reach. A
  low value means the distribution is broad for the shot count, not that the
  result is wrong. Beyond 22 qubits, the reference is sampled Aer MPS (or the
  exact GHZ distribution beyond Aer's width), and sampled fidelity is not
  meaningful for broad distributions.
- **Fidelity estimate:** the MPS and TTN engines' own estimate of their state
  fidelity, the product of (1 − discarded weight) over all truncations. It
  needs no reference, so it is the accuracy measure used beyond 22 qubits.

Runs used one CPU thread on arm64 macOS 14.2, Python 3.12.16, NumPy 2.5.4,
SciPy 1.18.1, Qiskit 2.6.2, Qiskit Aer 0.18.2 and SupermarQ 0.5.70. Times are
medians of three seeded trials. Raw records and summaries are in `results/`,
which is git-ignored, so they exist only on the machine that ran them.

## SupermarQ circuits, 12 qubits

All runs completed for GHZ, Mermin–Bell and Hamiltonian Simulation (one time
step) at 4, 8 and 12 qubits, with 1,024 shots.

| 12 qubits | Dense | MPS | TTN | Aer state-vector | Aer MPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| GHZ | 2.0 ms | 2.3 ms | 6.3 ms | 51.1 ms | 114.9 ms |
| Mermin–Bell | 17.7 ms | 42.7 ms | 94.0 ms | 58.2 ms | 53.4 ms |
| Hamiltonian Simulation | 5.5 ms | 5.3 ms | 15.0 ms | 59.4 ms | 120.3 ms |

Every simulator reached the ideal-sampler fidelity: 0.9999 for GHZ and 1.0000
for Mermin–Bell. For Hamiltonian Simulation, which has a broader distribution,
the ideal is 0.7797 and the simulators range from 0.7744 to 0.7802.

Mermin–Bell has many long-range two-qubit gates, so MPS inserted 435 SWAPs. At a
bond cap of 4 MPS stayed exact (fidelity estimate 1.0000), while TTN dropped
to a sampled fidelity of 0.31 (estimate 0.24).

## GHZ scaling

GHZ needs bond dimension 2 at any size, so it shows how each engine scales
when entanglement is minimal.

| GHZ qubits | Dense | MPS | TTN | Aer state-vector | Aer MPS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 268 ms | 3.6 ms | 11.0 ms | 187 ms | 177 ms |
| 22 | 1,651 ms | 4.6 ms | 14.1 ms | 771 ms | 185 ms |
| 32 | — | 5.6 ms | 18.3 ms | — | 254 ms |
| 65 | — | 11.0 ms | 40.7 ms | — | not supported |

Dense methods were limited to 22 qubits. At 22 qubits dense used 486 MiB peak
RSS and Aer state-vector 140 MiB, while both MPS engines stayed near the
interpreter baseline (83 MiB for `sqsim` MPS, 78 MiB for Aer MPS). At 65
qubits Aer reported a 63-qubit limit from its `transpile` target, not from its
MPS method. Both `sqsim` tensor-network engines returned only the two GHZ
bitstrings, with fidelity 0.9999 against the exact distribution.

On GHZ, Aer's per-call overhead is most of its time, so these numbers show
that the `sqsim` engines scale well, not that they compute faster than Aer.
The Ising-chain study below compares the two where the simulation itself
dominates.

## Random circuits and qubit reordering

Random circuits used 4, 8 and 12 qubits, 3 and 6 layers and 512 shots, in
three connectivity patterns: neighbours on a chain, a chain with shuffled
qubit labels, and random pairs across the whole register (all-to-all). All
runs completed.

| 12 qubits, 6 layers | Dense | MPS | Reordered MPS | TTN | Aer state-vector | Aer MPS | MPS SWAPs (declared → reordered) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chain | 8.4 ms | 10.6 ms | 9.7 ms | 30.4 ms | 61.7 ms | 90.8 ms | 0 → 0 |
| Shuffled chain | 8.5 ms | 13.0 ms | 9.4 ms | 105.3 ms | 52.6 ms | 97.2 ms | 45 → 0 |
| All-to-all | 8.8 ms | 33.0 ms | 32.6 ms | 112.7 ms | 52.1 ms | 205.3 ms | 67 → 63 |

- **Reordering:** the `"interaction"` layout recovered the hidden chain in the
  shuffled case, removing all 45 SWAPs and cutting MPS time from 13.0 to 9.4 ms.
  It barely helps all-to-all circuits, which have no good linear order.
- **Correctness:** sampled fidelities are low only because 512 shots cannot
  cover a broad distribution over 4,096 outcomes. For example, on the
  all-to-all circuit the ideal sampler reaches 0.2251 and the simulators
  0.2198–0.2271. Every engine is within sampling noise of the ideal.
- **Truncation at bond cap 4** (fidelity estimate):

  | Circuit | MPS | Reordered MPS | TTN |
  | --- | ---: | ---: | ---: |
  | Chain | 0.724 | 0.724 | 0.308 |
  | Shuffled chain | 0.504 | 0.800 | 0.060 |
  | All-to-all | 0.076 | 0.075 | 0.048 |

  A cap of 4 is too small for these circuits. Reordering keeps more accuracy
  on the shuffled chain because it removes long-range entanglement.

## Ising chain (SupermarQ Hamiltonian Simulation with multiple steps)

SupermarQ's Hamiltonian Simulation benchmark simulates a 1D transverse-field
Ising model. Every two-qubit gate is between neighbours, so MPS needs no
SWAPs, and each extra time step doubles the entanglement: the exact MPS bond
dimension is about 2^steps. Varying the number of steps
(`--hamiltonian-steps`) therefore turns one benchmark into a range from
trivial to demanding, up to sizes the dense engines cannot reach.

### Speed against Aer

Uncapped, 1,024 shots:

| Qubits | Steps | `sqsim` MPS | Aer MPS | MPS speedup |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 4 | 35 ms | 302 ms | 8.6× |
| 20 | 8 | 1,295 ms | 10,002 ms | 7.7× |
| 24 | 8 | 2,175 ms | 16,570 ms | 7.6× |
| 32 | 6 | 273 ms | 3,090 ms | 11.3× |
| 32 | 8 | 3,944 ms | 30,013 ms | 7.6× |
| 40 | 1 | 22 ms | 313 ms | 14.2× |
| 40 | 6 | 376 ms | 4,262 ms | 11.3× |
| 40 | 8 | 5,771 ms | 43,375 ms | 7.5× |

At 1–2 steps the gap is mostly Aer's fixed per-call cost. At 6–8 steps
simulation dominates, and `sqsim` MPS stays about 7.5–11× faster.
Sampled distributions agree: at 20 qubits and 8 steps the ideal sampler
reaches 0.3048, `sqsim` MPS 0.3073 and Aer MPS 0.3103.

`sqsim` MPS used more memory than Aer MPS at the largest size (443 MiB peak
RSS against 246 MiB at 40 qubits and 8 steps). Its stored tensors account for
only 48.8 MiB, so most of the difference is working memory during gate
updates, which the benchmark does not measure separately.

At 20 qubits, the dense engines took 1.1–8.3 s (`sqsim` dense) and
0.19–1.3 s (Aer state-vector) across 1–8 steps. Aer state-vector is about
6× faster than `sqsim` dense at this size.

### Accuracy against the exact state

`results/tfim-accuracy-mps.txt` compares the MPS state with Qiskit's exact
`Statevector` for 12, 16 and 20 qubits, 1–8 steps, and bond caps of 2, 4, 8,
16 and 32 (uncapped is included as well). Uncapped MPS had state fidelity
1.000000 and a magnetization error at most 2.5e-14 in every case, up to bond
dimension 253.

State fidelity with a cap, at 20 qubits:

| Steps | Cap 4 | Cap 8 | Cap 16 | Cap 32 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.942 | 0.9987 | 1.0000 | 1.0000 |
| 6 | 0.687 | 0.941 | 0.9998 | 1.0000 |
| 8 | 0.535 | 0.853 | 0.983 | 0.9995 |

- A cap costs nothing until 2^steps exceeds it, and accuracy then falls off
  gradually.
- At the same cap, more qubits means lower fidelity. At 8 steps with cap 8,
  fidelity is 0.92 at 12 qubits and 0.85 at 20 qubits.
- The engine's fidelity estimate was within 0.007 of the true fidelity in
  every case with a cap of 8 or more (72 cases). At caps of 2–4 it can be off
  by up to 0.13.

### Speed against accuracy at 40 qubits

Beyond the exact reference, the fidelity estimate measures accuracy. MPS times
from the benchmark sweep (1,024 shots):

| 40 qubits | Uncapped | Cap 32 | Cap 16 | Cap 8 |
| --- | ---: | ---: | ---: | ---: |
| 6 steps: time | 376 ms | 248 ms | 152 ms | 110 ms |
| 6 steps: fidelity estimate | 1.0000 | 1.0000 | 0.9995 | 0.868 |
| 8 steps: time | 5,771 ms | 473 ms | 225 ms | 149 ms |
| 8 steps: fidelity estimate | 1.0000 | 0.9984 | 0.958 | 0.684 |

At 40 qubits and 8 steps, a cap of 32 is 12× faster than uncapped for an
estimated 0.16% loss of fidelity. At 20 qubits, where the true fidelity is
known, the sweep's estimates for 8 steps (0.8547, 0.9842 and 0.9995 for caps 8,
16 and 32) match the exact values in the table above (0.853, 0.983 and 0.9995).

### TTN on the Ising chain

`results/tfim-accuracy-ttn.txt` repeats the exact study for TTN. Uncapped TTN
is also exact (fidelity 1.000000), but a balanced tree is a poor fit for a
chain:

- **More entanglement per bond at few steps.** Cutting a branch off the tree
  breaks the chain in two places. At 20 qubits, TTN needed bond dimension 16
  at 2 steps and 32 at 3 steps, against 4 and 8 for MPS. Both reached the same
  maximum (253) by 8 steps.
- **Lower accuracy at the same cap.** At 20 qubits and 6 steps, TTN reached
  0.827 at cap 8 and 0.965 at cap 16, against 0.941 and 0.9998 for MPS.
- **Slower simulation.** Gate application took 2–7× longer than MPS: 81 ms
  against 10 ms at 20 qubits and 3 steps, and 2.7 s against 1.2 s at 8 steps.

TTN now reports the same `fidelity_estimate` as MPS. On the 20-qubit chain it
was within 0.044 of the true fidelity at cap 4, 0.026 at cap 8 and 0.009 at
cap 16 (`results/ttn-extra.txt`).

## TTN sampling

The original TTN sampler processed one sampled branch at a time and
re-contracted the tree for every qubit. It took about 5.5 s to draw 1,024
shots from a 40-qubit state of bond dimension 4. The current sampler moves the
tree to canonical form at the root, collapses finished subtrees to one vector
per branch, and processes all branches in batched array operations
(`results/ttn-extra.txt`):

| TTN sampling, bond dimension 4 | Old | Current | Speedup |
| --- | ---: | ---: | ---: |
| 24 qubits, 1,024 shots | 1,570 ms | 25 ms | 62× |
| 24 qubits, 4,096 shots | 4,305 ms | 56 ms | 77× |
| 40 qubits, 1,024 shots | 5,488 ms | 100 ms | 55× |

Samples from the current sampler match the exact distribution within sampling
noise. At bond dimension 64 or more, TTN sampling is still slow (several
seconds at 40 qubits), because each qubit costs about χ⁴ per branch per tree
level, against about χ² for MPS.

## Limitations

- **Memory measure:** peak RSS includes about 70–80 MiB of Python and library
  overhead, so it separates the engines only for large states.
- **Sampled fidelity:** it cannot verify correctness for broad distributions
  at feasible shot counts, so we rely on the exact distribution up to 22
  qubits, and on the fidelity estimate beyond.
- **Threads:** all runs used one CPU thread. Aer is normally multithreaded, so
  these runs handicap it.
- **TTN:** we did not find a benchmark circuit where TTN beats MPS in runtime.
- **Diagonal-gate shortcut:** the dedicated path for diagonal two-qubit gates
  in TTN showed no measurable speedup and is not evaluated here.

## Reproduction

Run from the repository root with the development environment active:

```bash
python benchmarks/benchmark.py \
  --families ghz mermin-bell hamiltonian --sizes 4 8 12 \
  --repeats 3 --shots 1024 --bond-caps 4 --timeout 45 \
  --output results/supermarq.jsonl --summary results/supermarq.md

python benchmarks/benchmark.py \
  --families ghz --sizes 20 22 32 65 --repeats 3 --shots 1024 --timeout 60 \
  --output results/ghz-scaling.jsonl --summary results/ghz-scaling.md

python benchmarks/benchmark.py \
  --families random-chain random-shuffled random-global \
  --sizes 4 8 12 --random-depths 3 6 --repeats 3 --shots 512 \
  --bond-caps 4 --timeout 35 \
  --output results/random.jsonl --summary results/random.md

python benchmarks/benchmark.py \
  --families hamiltonian --sizes 12 20 24 32 40 --hamiltonian-steps 1 2 4 6 8 \
  --methods dense mps aer-statevector aer-mps \
  --bond-caps 8 16 32 --repeats 3 --shots 1024 --timeout 120 \
  --output results/tfim.jsonl --summary results/tfim.md
```

On the machine above, the sweeps took about 2, 1, 3 and 30 minutes respectively. The raw records
include the circuit and simulator seeds, software versions, gate counts,
timings, memory, counts and engine statistics. The exact-state accuracy
studies were produced by `benchmarks/tfim_accuracy.py` (MPS) and
`benchmarks/tfim_accuracy_ttn.py` (TTN), run with the `exact` option. The TTN
sampling comparison used the sampler from commit `c926da1` as the baseline.
