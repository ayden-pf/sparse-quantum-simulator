"""Compare sqsim and Qiskit Aer on identical circuits using isolated workers."""

from __future__ import annotations

import argparse
from collections import defaultdict
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

FAMILIES = ("ghz", "mermin-bell", "hamiltonian", "random-chain", "random-shuffled", "random-global")


def make_circuit(family, size, depth, seed):
    import numpy as np
    from qiskit import QuantumCircuit, transpile

    if family.startswith("random-"):
        rng = np.random.default_rng(seed)
        circuit = QuantumCircuit(size)
        order = rng.permutation(size).tolist() if family == "random-shuffled" else list(range(size))
        for layer in range(depth):
            for qubit in range(size):
                circuit.u(*rng.uniform(-np.pi, np.pi, 3), qubit)
            pair_order = rng.permutation(size).tolist() if family == "random-global" else order[layer % 2 :]
            for a, b in zip(pair_order[::2], pair_order[1::2]):
                circuit.cx(a, b)
        circuit.measure_all()
    else:
        from supermarq import benchmarks

        classes = {
            "ghz": benchmarks.GHZ,
            "mermin-bell": benchmarks.MerminBell,
            "hamiltonian": benchmarks.HamiltonianSimulation,
        }
        if family == "hamiltonian":
            # depth = number of Trotter steps of the 1D TFIM; entanglement grows with it.
            circuit = benchmarks.HamiltonianSimulation(size, time_step=1, total_time=depth).qiskit_circuit()
        else:
            circuit = classes[family](size).qiskit_circuit()

    return transpile(circuit, basis_gates=["u", "cx", "cp"], optimization_level=0, seed_transpiler=seed)


def worker(request):
    import resource

    from qiskit import qpy, transpile
    from qiskit.transpiler.exceptions import CircuitTooWideForTarget

    with open(request["circuit"], "rb") as stream:
        (circuit,) = qpy.load(stream)
    method = request["method"]
    shots = request["shots"]
    seed = request["seed"]
    if method.startswith("aer-"):
        from qiskit_aer import AerSimulator

        aer_method = "statevector" if method == "aer-statevector" else "matrix_product_state"

        def execute():
            backend = AerSimulator(
                method=aer_method,
                device="CPU",
                max_parallel_threads=request["threads"],
                seed_simulator=seed,
            )
            compiled = transpile(circuit, backend, optimization_level=0, seed_transpiler=seed)
            result = backend.run(compiled, shots=shots).result()
            if not result.success:
                raise RuntimeError(result.status)
            return result.get_counts(), {}
    else:
        from sqsim import Simulator

        options = {}
        if method == "mps-reordered":
            options["layout"] = "interaction"
        if request["bond_cap"] is not None:
            options["max_bond_dimension"] = request["bond_cap"]
        engine = "mps" if method == "mps-reordered" else method

        def execute():
            result = Simulator(method=engine, **options).run(circuit, shots=shots, seed=seed).result()
            return result.get_counts(), result.get_stats()

    # Untimed warm-up: keeps lazy imports (e.g. scipy for the tensor-network
    # engines) and other first-call setup out of the measured time.
    try:
        execute()
    except CircuitTooWideForTarget as exc:
        return {"status": "unsupported", "message": str(exc)}
    started = perf_counter()
    counts, stats = execute()
    elapsed = perf_counter() - started
    if method == "dense":
        stats["peak_state_bytes"] = 16 << circuit.num_qubits
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak_rss *= 1024
    return {
        "status": "ok",
        "seconds": elapsed,
        "peak_rss_bytes": peak_rss,
        "counts": counts,
        "stats": stats,
    }


def exact_distribution(circuit):
    """Exact probabilities of the circuit's terminal measurements.

    Keys are bitstrings of length num_clbits (clbit 0 rightmost) without
    register spaces, like counts after strip_spaces().
    """
    import numpy as np
    from qiskit.quantum_info import Statevector

    measured = [
        (circuit.find_bit(inst.qubits[0]).index, circuit.find_bit(inst.clbits[0]).index)
        for inst in circuit.data
        if inst.operation.name == "measure"
    ]
    state = Statevector(circuit.remove_final_measurements(inplace=False))
    probs = state.probabilities([qubit for qubit, _ in measured])  # bit j <-> measured[j]
    width = circuit.num_clbits
    distribution = {}
    for outcome in np.flatnonzero(probs):
        key = ["0"] * width
        for j, (_, clbit) in enumerate(measured):
            key[width - 1 - clbit] = str((int(outcome) >> j) & 1)
        key = "".join(key)
        distribution[key] = distribution.get(key, 0.0) + float(probs[outcome])
    return distribution


def sample_distribution(distribution, shots, seed):
    """Draw shots samples from an exact distribution (the best any correct simulator can do)."""
    import numpy as np

    keys = list(distribution)
    probs = np.array([distribution[key] for key in keys])
    hits = np.random.default_rng(seed).multinomial(shots, probs / probs.sum())
    return {key: int(hit) for key, hit in zip(keys, hits) if hit}


def strip_spaces(counts):
    """Drop classical-register separators so keys match exact_distribution()."""
    return {key.replace(" ", ""): value for key, value in counts.items()}


def isolated_run(request, timeout):
    env = os.environ.copy()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
        env[variable] = str(request["threads"])
    command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    try:
        run = subprocess.run(
            command, input=json.dumps(request), capture_output=True, text=True, env=env, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "timeout_seconds": timeout}
    if run.returncode:
        status = "terminated" if run.returncode < 0 else "error"
        if "MemoryError" in run.stderr or "bad_alloc" in run.stderr:
            status = "memory_error"
        return {"status": status, "exit_code": run.returncode, "message": run.stderr.strip()[-2000:]}
    return json.loads(run.stdout)


def run_benchmarks(args):
    from numpy.random import SeedSequence
    from qiskit import qpy
    from qiskit.quantum_info import hellinger_fidelity

    settings = [(method, None) for method in args.methods]
    settings.extend(
        (method, cap)
        for method, cap in product(args.methods, args.bond_caps)
        if method in {"mps", "mps-reordered", "ttn"}
    )
    packages = ["numpy", "scipy", "qiskit", "qiskit-aer"]
    if any(not family.startswith("random-") for family in args.families):
        packages.append("supermarq")
    environment = {
        "type": "environment",
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": {package: version(package) for package in packages},
        "threads": args.threads,
        "max_dense_qubits": args.max_dense_qubits,
        "timeout_seconds": args.timeout,
        "base_seed": args.seed,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sqsim-bench-") as temporary, args.output.open("w") as output:
        def write(record):
            output.write(json.dumps(record) + "\n")
            output.flush()

        write(environment)
        circuit_path = Path(temporary) / "circuit.qpy"
        def depths(family):
            if family.startswith("random-"):
                return args.random_depths
            return args.hamiltonian_steps if family == "hamiltonian" else [None]

        cases = (
            (family, size, depth)
            for family, size in product(args.families, args.sizes)
            for depth in depths(family)
        )
        for family, size, depth in cases:
            circuit_seed = int(SeedSequence(
                [args.seed, FAMILIES.index(family), size, depth or 0]
            ).generate_state(1)[0])
            base = {
                "type": "run",
                "family": family,
                "qubits": size,
                "random_depth": depth if family.startswith("random-") else None,
                "hamiltonian_steps": depth if family == "hamiltonian" else None,
                "circuit_seed": circuit_seed,
                "shots": args.shots,
            }
            try:
                circuit = make_circuit(family, size, depth, circuit_seed)
            except Exception as exc:
                write({**base, "status": "circuit_error", "message": str(exc)})
                print(f"{family} n={size}: circuit generation failed ({exc})", file=sys.stderr)
                continue

            base.update({"gate_depth": circuit.depth(), "gate_counts": dict(circuit.count_ops())})
            with circuit_path.open("wb") as stream:
                qpy.dump(circuit, stream)

            # Small circuits: compare against the exact distribution (Qiskit Statevector).
            # Larger ones: fall back to sampled Aer MPS, or the exact GHZ distribution.
            exact = exact_distribution(circuit) if size <= args.max_dense_qubits else None
            reference = "exact-statevector" if exact is not None else "aer-mps"
            print(f"{family} n={size} depth={depth} reference={reference}", file=sys.stderr, flush=True)
            for repeat in range(args.repeats):
                seed = args.seed + 2 * repeat
                trial = {**base, "repeat": repeat}
                request = {"circuit": str(circuit_path), "threads": args.threads, "shots": args.shots}
                reference_method = reference
                if exact is not None:
                    ref = {"status": "ok", "counts": exact}
                    if repeat == 0:
                        write({**trial, "method": reference, "role": "reference",
                               "seed": None, "bond_cap": None, **ref})
                    ideal = sample_distribution(exact, args.shots, seed)
                    write({**trial, "method": "exact-sampler", "role": "comparison", "seed": seed,
                           "bond_cap": None, "reference_method": reference, "status": "ok",
                           "counts": ideal, "stats": {},
                           "hellinger_fidelity": hellinger_fidelity(ideal, exact)})
                else:
                    ref = isolated_run(
                        {**request, "method": reference, "seed": seed + 1, "bond_cap": None}, args.timeout
                    )
                    write({**trial, "method": reference, "role": "reference", "seed": seed + 1,
                           "bond_cap": None, **ref})
                    if family == "ghz" and ref["status"] == "unsupported":
                        reference_method = "exact-ghz"
                        ref = {"status": "ok", "counts": {"0" * size: 0.5, "1" * size: 0.5}}
                        write({**trial, "method": reference_method, "role": "reference",
                               "seed": None, "bond_cap": None, **ref})
                for method, cap in settings:
                    if size > args.max_dense_qubits and method in {"dense", "aer-statevector"}:
                        result = {"status": "skipped", "message": "exceeds configured dense qubit limit"}
                    else:
                        result = isolated_run(
                            {**request, "method": method, "bond_cap": cap, "seed": seed}, args.timeout
                        )
                        if result["status"] == ref["status"] == "ok":
                            result["hellinger_fidelity"] = hellinger_fidelity(
                                strip_spaces(result["counts"]), strip_spaces(ref["counts"])
                            )
                    write({**trial, "method": method, "role": "comparison", "seed": seed,
                           "bond_cap": cap, "reference_method": reference_method, **result})


def write_summary(raw_path, summary_path):
    grouped = defaultdict(list)
    failures = []
    with raw_path.open() as stream:
        environment = json.loads(next(stream))
        for line in stream:
            row = json.loads(line)
            if row["status"] != "ok":
                failures.append(row)
            if row.get("role") == "comparison":
                depth = row["random_depth"] if row["random_depth"] is not None else row.get("hamiltonian_steps")
                key = (row["family"], row["qubits"], depth, row["method"], row["bond_cap"])
                grouped[key].append(row)

    def median(rows, field, scale=1, digits=3):
        values = [row[field] for row in rows if field in row]
        return f"{statistics.median(values) * scale:.{digits}f}" if values else "—"

    lines = [
        "# Sparse quantum simulation benchmark",
        "",
        f"Ran on {environment['hostname']} ({environment['machine']}, {environment['platform']}) "
        f"with Python {environment['python']} and {environment['threads']} thread(s) per engine.",
        "",
        "Times cover simulator setup through counts after the common gate sequence is prepared, "
        "measured on a second run after an untimed warm-up, so imports and first-call setup are "
        "excluded. Peak RSS is the whole worker process. Tensor MiB is the engine's peak stored "
        "state size and excludes decomposition workspace and sampling buffers. Fidelity is the "
        "Hellinger fidelity of the sampled counts against the exact distribution (Qiskit "
        "Statevector) up to the dense qubit limit. The exact-sampler row draws the same number "
        "of shots from that exact distribution, so it is the best fidelity any correct simulator "
        "can reach at that shot count. Beyond the limit the reference is sampled Aer MPS, or the "
        "exact GHZ distribution where Aer does not support the width. Fidelity est. is the "
        "tensor-network engine's own estimate of the state fidelity (product of 1 - discarded "
        "weight over all truncations); it needs no reference, so it also applies beyond the limit. "
        "Layers / steps is the number of random layers, or Trotter steps for hamiltonian.",
        "",
        "| Circuit | Qubits | Layers / steps | Engine | Bond cap | OK / Runs | Median ms | Peak RSS MiB* | Tensor MiB* | Fidelity* | Fidelity est.* | SWAPs* |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (family, size, depth, method, cap), rows in grouped.items():
        good = [row for row in rows if row["status"] == "ok"]
        stats = [row["stats"] for row in good]
        lines.append(
            f"| {family} | {size} | {depth if depth is not None else '—'} | {method} | "
            f"{cap if cap is not None else '—'} | {len(good)} / {len(rows)} | "
            f"{median(good, 'seconds', 1000)} | {median(good, 'peak_rss_bytes', 2**-20)} | "
            f"{median(stats, 'peak_state_bytes', 2**-20)} | {median(good, 'hellinger_fidelity', digits=4)} | "
            f"{median(stats, 'fidelity_estimate', digits=4)} | {median(stats, 'num_swaps', digits=0)} |"
        )
    lines.extend(["", "*Median across successful runs.", "", "## Incomplete runs", ""])
    if failures:
        for row in failures:
            message = row.get("message", "").splitlines()[-1:] or [""]
            lines.append(f"- {row['family']} n={row['qubits']} {row.get('method', '')} "
                         f"({row.get('role', 'setup')}) — {row['status']} {message[0]}".rstrip())
    else:
        lines.append("All runs completed.")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n")


def main():
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(worker(json.load(sys.stdin))))
        return

    from sqsim.engines import ENGINES

    methods = (*ENGINES, "mps-reordered", "aer-statevector", "aer-mps")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--methods", nargs="+", choices=methods, default=methods)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--random-depths", type=int, nargs="+", default=[4, 8])
    parser.add_argument(
        "--hamiltonian-steps", type=int, nargs="+", default=[1],
        help="Trotter steps for the hamiltonian family (1D TFIM); MPS bond dimension grows as 2**steps",
    )
    parser.add_argument("--bond-caps", type=int, nargs="+", default=[])
    parser.add_argument("--max-dense-qubits", type=int, default=22)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("results/benchmark.md"))
    args = parser.parse_args()
    if min(args.sizes) < 2:
        parser.error("--sizes must be at least 2")
    if min(*args.random_depths, *args.hamiltonian_steps, *args.bond_caps,
           args.shots, args.repeats, args.threads, args.timeout) <= 0:
        parser.error("depths, steps, bond caps, shots, repeats, threads, and timeout must be positive")
    if args.seed < 0 or args.max_dense_qubits < 0:
        parser.error("seed and dense qubit limit must be non-negative")
    if args.output.resolve() == args.summary.resolve():
        parser.error("output and summary paths must differ")

    run_benchmarks(args)
    write_summary(args.output, args.summary)


if __name__ == "__main__":
    main()
