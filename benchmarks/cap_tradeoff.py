"""Speed, memory and accuracy of sqsim MPS and Aer MPS under the same bond cap.

Usage (from the repo root):

    python benchmarks/cap_tradeoff.py [--qubits 20] [--steps 8] [--caps 8 16 32] [--shots 1024]

For each circuit (Ising chain with --steps Trotter steps, and GHZ), engine and
cap, a fresh worker process measures:

- time: median of --repeats runs, 1 shot and --shots shots. The circuit is
  already in Aer's basis and the Aer backend is built outside the timed
  region, so both times cover simulation and sampling only.
- memory: peak RSS increase over the worker's baseline after imports and a
  small warm-up circuit, so the ~80 MiB of Python and library overhead is
  excluded. sqsim also reports its largest stored state.
- fidelity: |<exact|engine>|^2 of the engine's final state against Qiskit
  Statevector, plus sqsim's own fidelity estimate.

All workers use one thread.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def build(kind, n, steps):
    from qiskit import transpile
    from supermarq.benchmarks import GHZ, HamiltonianSimulation

    bench = GHZ(n) if kind == "ghz" else HamiltonianSimulation(n, time_step=1, total_time=steps)
    return transpile(bench.qiskit_circuit(), basis_gates=["u", "cx", "cp"], optimization_level=0, seed_transpiler=1)


def peak_rss_mib():
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KiB on Linux


def worker(req):
    import time

    import numpy as np
    from qiskit.quantum_info import Statevector

    qc = build(req["circuit"], req["n"], req["steps"])
    cap, engine, shots, repeats = req["cap"], req["engine"], req["shots"], req["repeats"]
    bare = qc.remove_final_measurements(inplace=False)

    if engine == "aer-mps":
        from qiskit_aer import AerSimulator

        opts = {"method": "matrix_product_state", "max_parallel_threads": 1, "seed_simulator": 1}
        if cap is not None:
            opts["matrix_product_state_max_bond_dimension"] = cap
        backend = AerSimulator(**opts)

        def run(circuit, k):
            return backend.run(circuit, shots=k).result()

        def state():
            c = bare.copy()
            c.save_statevector()
            return np.asarray(backend.run(c, shots=1).result().get_statevector())

        stats = lambda: {}  # noqa: E731
    else:
        from sqsim import Simulator
        from sqsim.convert import from_qiskit
        from sqsim.engines import mps

        sim = Simulator(method="mps", **({} if cap is None else {"max_bond_dimension": cap}))
        last = {}

        def run(circuit, k):
            result = sim.run(circuit, shots=k, seed=1).result()
            last.update(result.get_stats())
            return result

        def state():
            return mps.statevector(from_qiskit(bare), **({} if cap is None else {"max_bond_dimension": cap}))

        def stats():
            return {"fidelity_estimate": last.get("fidelity_estimate"),
                    "stored_mib": last.get("peak_state_bytes", 0) / 2**20,
                    "max_bond": last.get("max_bond_dimension")}

    # Warm up imports and first-call paths on a tiny circuit, then take the memory baseline.
    run(build("ghz", 3, 1), 8)
    base = peak_rss_mib()
    run(qc, shots)  # first full run: measures peak memory
    mem = peak_rss_mib() - base
    info = stats()

    def timed(k):
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            run(qc, k)
            times.append(time.perf_counter() - t)
        return statistics.median(times)

    t1, tn = timed(1), timed(shots)

    exact = Statevector(bare).data
    psi = state()
    fid = abs(np.vdot(exact, psi)) ** 2 / (np.vdot(psi, psi).real * np.vdot(exact, exact).real)
    print(json.dumps({**req, "t1": t1, "tn": tn, "mem": mem, "fid": float(fid), **info}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--qubits", type=int, default=20)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--caps", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--shots", type=int, default=1024)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--engines", nargs="+", default=["sqsim-mps", "aer-mps"], choices=["sqsim-mps", "aer-mps"])
    p.add_argument("--uncapped", action=argparse.BooleanOptionalAction, default=True,
                   help="include the uncapped run (default: yes)")
    p.add_argument("--ghz", action=argparse.BooleanOptionalAction, default=True, help="include GHZ (default: yes)")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return worker(json.loads(args.worker))

    env = {**os.environ, **{v: "1" for v in THREAD_VARS}}
    caps = [*args.caps, None] if args.uncapped else list(args.caps)
    cases = [("ising", cap) for cap in caps] + ([("ghz", cap) for cap in (8, None)] if args.ghz else [])
    print(f"{args.qubits} qubits, {args.steps} Trotter steps (Ising), {args.shots} shots, one thread\n")
    header = (f"{'circuit':<7} {'engine':<9} {'cap':>5} | {'1 shot':>9} {f'{args.shots} shots':>11} | "
              f"{'peak RSS +':>10} {'stored':>9} | {'fidelity':>9} {'estimate':>9} {'bond':>5}")
    print(header)
    print("-" * len(header))
    for circuit, cap in cases:
        for engine in args.engines:
            req = {"circuit": circuit, "n": args.qubits, "steps": args.steps, "cap": cap, "engine": engine,
                   "shots": args.shots, "repeats": args.repeats}
            out = subprocess.run([sys.executable, __file__, "--worker", json.dumps(req)], env=env,
                                 capture_output=True, text=True, check=True)
            r = json.loads(out.stdout.strip().splitlines()[-1])
            est = "—" if r.get("fidelity_estimate") is None else f"{r['fidelity_estimate']:.4f}"
            stored = "—" if "stored_mib" not in r else f"{r['stored_mib']:.2f} MiB"
            bond = r.get("max_bond") or "—"
            print(f"{circuit:<7} {engine:<9} {cap or '—':>5} | {r['t1'] * 1e3:7.0f} ms {r['tn'] * 1e3:8.0f} ms | "
                  f"{r['mem']:6.1f} MiB {stored:>9} | {r['fid']:9.6f} {est:>9} {bond:>5}", flush=True)


if __name__ == "__main__":
    main()
