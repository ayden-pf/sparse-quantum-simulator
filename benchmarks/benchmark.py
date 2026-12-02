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
        circuit = classes[family](size).qiskit_circuit()

    return transpile(circuit, basis_gates=["u", "cx", "cp"], optimization_level=0, seed_transpiler=seed)


def worker(request):
    import resource

    from qiskit import qpy, transpile

    with open(request["circuit"], "rb") as stream:
        (circuit,) = qpy.load(stream)
    method = request["method"]
    shots = request["shots"]
    seed = request["seed"]
    stats = {}
    if method.startswith("aer-"):
        from qiskit_aer import AerSimulator
        from qiskit.transpiler.exceptions import CircuitTooWideForTarget

        started = perf_counter()
        aer_method = "statevector" if method == "aer-statevector" else "matrix_product_state"
        backend = AerSimulator(
            method=aer_method,
            device="CPU",
            max_parallel_threads=request["threads"],
            seed_simulator=seed,
        )
        try:
            compiled = transpile(circuit, backend, optimization_level=0, seed_transpiler=seed)
        except CircuitTooWideForTarget as exc:
            return {"status": "unsupported", "message": str(exc)}
        result = backend.run(compiled, shots=shots).result()
        if not result.success:
            raise RuntimeError(result.status)
        counts = result.get_counts()
    else:
        from sqsim import Simulator

        started = perf_counter()
        options = {}
        if method == "mps-reordered":
            options["layout"] = "interaction"
        if request["bond_cap"] is not None:
            options["max_bond_dimension"] = request["bond_cap"]
        engine = "mps" if method == "mps-reordered" else method
        result = Simulator(method=engine, **options).run(circuit, shots=shots, seed=seed).result()
        counts = result.get_counts()
        stats = result.get_stats()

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
        cases = (
            (family, size, depth)
            for family, size in product(args.families, args.sizes)
            for depth in (args.random_depths if family.startswith("random-") else [None])
        )
        for family, size, depth in cases:
            circuit_seed = int(SeedSequence(
                [args.seed, FAMILIES.index(family), size, depth or 0]
            ).generate_state(1)[0])
            base = {
                "type": "run",
                "family": family,
                "qubits": size,
                "random_depth": depth,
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

            reference = "aer-statevector" if size <= args.max_dense_qubits else "aer-mps"
            print(f"{family} n={size} depth={depth} reference={reference}", file=sys.stderr, flush=True)
            for repeat in range(args.repeats):
                seed = args.seed + 2 * repeat
                trial = {**base, "repeat": repeat}
                request = {"circuit": str(circuit_path), "threads": args.threads, "shots": args.shots}
                ref = isolated_run(
                    {**request, "method": reference, "seed": seed + 1, "bond_cap": None}, args.timeout
                )
                write({**trial, "method": reference, "role": "reference", "seed": seed + 1,
                       "bond_cap": None, **ref})
                reference_method = reference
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
                            result["hellinger_fidelity"] = hellinger_fidelity(result["counts"], ref["counts"])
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
                key = (row["family"], row["qubits"], row["random_depth"], row["method"], row["bond_cap"])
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
        "Times include simulator setup through counts after the common gate sequence is prepared. "
        "Peak RSS is the whole worker process. Tensor MiB is the engine's peak stored state size "
        "and excludes decomposition workspace and sampling buffers. Fidelity compares independent "
        "samples against Aer, so Aer compared with itself indicates the effect of finite shots. "
        "GHZ runs beyond Aer's supported width use the exact GHZ distribution as the reference.",
        "",
        "| Circuit | Qubits | Random layers | Engine | Bond cap | OK / Runs | Median ms | Peak RSS MiB* | Tensor MiB* | Fidelity* | SWAPs* |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (family, size, depth, method, cap), rows in grouped.items():
        good = [row for row in rows if row["status"] == "ok"]
        stats = [row["stats"] for row in good]
        lines.append(
            f"| {family} | {size} | {depth if depth is not None else '—'} | {method} | "
            f"{cap if cap is not None else '—'} | {len(good)} / {len(rows)} | "
            f"{median(good, 'seconds', 1000)} | {median(good, 'peak_rss_bytes', 2**-20)} | "
            f"{median(stats, 'peak_state_bytes', 2**-20)} | {median(good, 'hellinger_fidelity', digits=4)} | "
            f"{median(stats, 'num_swaps', digits=0)} |"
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
    if min(*args.random_depths, *args.bond_caps, args.shots, args.repeats, args.threads, args.timeout) <= 0:
        parser.error("depths, bond caps, shots, repeats, threads, and timeout must be positive")
    if args.seed < 0 or args.max_dense_qubits < 0:
        parser.error("seed and dense qubit limit must be non-negative")
    if args.output.resolve() == args.summary.resolve():
        parser.error("output and summary paths must differ")

    run_benchmarks(args)
    write_summary(args.output, args.summary)


if __name__ == "__main__":
    main()
