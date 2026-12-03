"""Make the report figures from the benchmark outputs in results/.

Usage (from the repo root, after running the sweeps in EVALUATION.md):

    python benchmarks/plot_results.py [--results results] [--out docs/figures]

Reads results/{ghz-scaling,tfim}.md, results/tfim-accuracy-mps.txt and
results/ttn-extra.txt, and writes one PNG per figure. matplotlib is required
(`pip install matplotlib`).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

# Okabe-Ito colour-blind-safe palette, one fixed colour per engine.
COLORS = {
    "dense": "#7f7f7f",
    "mps": "#0072B2",
    "mps-reordered": "#56B4E9",
    "ttn": "#E69F00",
    "aer-statevector": "#009E73",
    "aer-mps": "#CC79A7",
}
LABELS = {
    "dense": "sqsim dense",
    "mps": "sqsim MPS",
    "mps-reordered": "sqsim MPS (reordered)",
    "ttn": "sqsim TTN",
    "aer-statevector": "Aer state-vector",
    "aer-mps": "Aer MPS",
}
COLUMNS = ["circuit", "n", "depth", "engine", "cap", "ok", "ms", "rss", "tensor", "fid", "est", "swaps"]

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10, "legend.frameon": False,
})


def num(text):
    try:
        return float(text)
    except ValueError:
        return None


def read_summary(path):
    """Rows of a benchmark summary table as dicts (numbers parsed, '—' -> None)."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.startswith("| ") or line.startswith("| Circuit") or line.startswith("| ---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        row = dict(zip(COLUMNS, cells))
        for key in ("n", "depth", "cap", "ms", "rss", "tensor", "fid", "est", "swaps"):
            row[key] = num(row[key])
        rows.append(row)
    return rows


def read_accuracy(path):
    """Rows of a tfim_accuracy*.py 'exact' table: n, steps, cap (None = uncapped), bond, fid, est."""
    rows = []
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^\s*(\d+)\s+(\d+)\s+(None|\d+)\s+\|\s+(\d+)\s+([\d.]+)\s+([\d.e+-]+)", line)
        if m:
            n, steps, cap, bond, fid, third = m.groups()
            rows.append({"n": int(n), "steps": int(steps), "cap": None if cap == "None" else int(cap),
                         "bond": int(bond), "fid": float(fid), "third": float(third)})
        elif line.startswith("n=40"):
            break  # the 40-qubit part has no exact reference
    return rows


def series(rows, engine, **where):
    pts = [r for r in rows if r["engine"] == engine and r["ms"] is not None
           and all(r[k] == v for k, v in where.items())]
    return sorted(pts, key=lambda r: (r["n"], r["depth"] or 0))


def plain_number(value, _pos=None):
    """Tick label without scientific notation: 1, 10, 1,000, 0.5."""
    return f"{value:,.0f}" if value >= 1 else f"{value:g}"


def save(fig, out, name):
    # Plain tick labels on log axes (no overlapping minor-tick labels).
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "log":
                axis.set_minor_formatter(NullFormatter())
                axis.set_major_formatter(FuncFormatter(plain_number))
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def fig_ghz_scaling(results, out):
    rows = read_summary(results / "ghz-scaling.md")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for engine in ("dense", "mps", "ttn", "aer-statevector", "aer-mps"):
        pts = series(rows, engine, cap=None)
        if pts:
            ax.plot([p["n"] for p in pts], [p["ms"] for p in pts], "o-", color=COLORS[engine],
                    label=LABELS[engine])
    ax.set(xlabel="qubits", ylabel="end-to-end time (ms, log scale)", yscale="log")
    ax.set_title("GHZ circuit (bond dimension 2): time vs qubits\n"
                 "dense engines run up to 22 qubits; Aer MPS does not support 65", fontsize=9.5)
    ax.legend(fontsize=8)
    save(fig, out, "fig1_ghz_scaling.png")


def fig_ising_vs_aer(results, out):
    rows = read_summary(results / "tfim.md")
    sizes = (12, 20, 32, 40)
    fig, axes = plt.subplots(1, len(sizes), figsize=(13, 3.8), sharey=True)
    for ax, n in zip(axes, sizes):
        for engine in ("dense", "mps", "aer-statevector", "aer-mps"):
            pts = series(rows, engine, n=n, cap=None)
            if pts:
                ax.plot([p["depth"] for p in pts], [p["ms"] for p in pts], "o-", color=COLORS[engine],
                        label=LABELS[engine])
        ax.set(title=f"{n} qubits", xlabel="Trotter steps", yscale="log")
        ax.set_xticks([1, 2, 4, 6, 8])
    axes[0].set_ylabel("time (ms, log scale)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Ising chain (SupermarQ Hamiltonian Simulation): uncapped time vs steps", y=1.03)
    save(fig, out, "fig2_ising_vs_aer.png")


def fig_cap_accuracy(results, out):
    mps = read_accuracy(results / "tfim-accuracy-mps.txt")
    ttn = read_accuracy(results / "tfim-accuracy-ttn.txt")
    caps = [2, 4, 8, 16, 32]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, steps in zip(axes, (4, 6, 8)):
        for rows, style, name, color in ((mps, "o-", "MPS", COLORS["mps"]), (ttn, "s--", "TTN", COLORS["ttn"])):
            pts = {r["cap"]: r["fid"] for r in rows if r["n"] == 20 and r["steps"] == steps}
            ax.plot(caps, [pts[c] for c in caps], style, color=color, label=name)
        ax.set(title=f"{steps} steps", xlabel="bond-dimension cap", xscale="log", xticks=caps)
        ax.minorticks_off()
        ax.set_xticklabels(caps)
        ax.set_ylim(0.3, 1.02)
    axes[0].set_ylabel("state fidelity vs exact")
    axes[0].legend(fontsize=8)
    fig.suptitle("20-qubit Ising chain: accuracy under a bond-dimension cap", y=1.03)
    save(fig, out, "fig3_cap_accuracy.png")


def fig_speed_vs_accuracy(results, out):
    rows = read_summary(results / "tfim.md")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, steps in zip(axes, (6, 8)):
        pts = [r for r in rows if r["engine"] == "mps" and r["n"] == 40 and r["depth"] == steps
               and r["ms"] is not None and r["est"] is not None]
        pts.sort(key=lambda r: r["ms"])
        ax.plot([r["ms"] for r in pts], [r["est"] for r in pts], "o-", color=COLORS["mps"])
        for r in pts:
            ax.annotate("uncapped" if r["cap"] is None else f"cap {int(r['cap'])}", (r["ms"], r["est"]),
                        textcoords="offset points", xytext=(5, -12), fontsize=8)
        ax.set(title=f"{steps} steps", xlabel="time (ms, log scale)", xscale="log")
        ax.set_xlim(min(r["ms"] for r in pts) * 0.7, max(r["ms"] for r in pts) * 2.2)
        ax.set_ylim(min(r["est"] for r in pts) - 0.06, 1.02)
    axes[0].set_ylabel("MPS fidelity estimate")
    fig.suptitle("40-qubit Ising chain: speed against accuracy", y=1.03)
    save(fig, out, "fig4_speed_vs_accuracy_40q.png")


def fig_estimate_vs_true(results, out):
    mps = [r for r in read_accuracy(results / "tfim-accuracy-mps.txt") if r["cap"] is not None]
    mps = [{"fid": r["fid"], "est": r["third"], "cap": r["cap"]} for r in mps]
    ttn = []
    for line in (results / "ttn-extra.txt").read_text().splitlines():
        m = re.match(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
        if m:
            ttn.append({"cap": int(m.group(2)), "fid": float(m.group(3)), "est": float(m.group(4))})
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, label="estimate = true")
    for rows, marker, color, name in ((mps, "o", COLORS["mps"], "MPS"), (ttn, "s", COLORS["ttn"], "TTN")):
        for large_cap in (True, False):
            pts = [r for r in rows if (r["cap"] >= 8) == large_cap]
            ax.scatter([r["fid"] for r in pts], [r["est"] for r in pts], s=26, marker=marker,
                       facecolors=color if large_cap else "none", edgecolors=color,
                       label=f"{name}, cap {'8–32' if large_cap else '2–4'}")
    ax.set(xlabel="true state fidelity (exact reference)", ylabel="engine's own fidelity estimate",
           xlim=(0.3, 1.01), ylim=(0.3, 1.01))
    ax.set_title("Fidelity estimate vs true fidelity (Ising chain, 12–20 qubits)\n"
                 "close to the line for caps of 8 or more; optimistic for caps of 2–4", fontsize=9.5)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, out, "fig5_estimate_vs_true.png")


def fig_ttn_sampler(results, out):
    cases = []
    for line in (results / "ttn-extra.txt").read_text().splitlines():
        m = re.match(r"^n=(\d+) shots=(\d+): old (\d+) ms, new (\d+) ms \((\d+)x\)", line)
        if m:
            cases.append((f"{m.group(1)} qubits\n{m.group(2)} shots", float(m.group(3)), float(m.group(4)),
                          int(m.group(5))))
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    xs = list(range(len(cases)))
    ax.bar([x - 0.18 for x in xs], [c[1] for c in cases], 0.36, color="#999999", label="per-branch sampler (before)")
    ax.bar([x + 0.18 for x in xs], [c[2] for c in cases], 0.36, color=COLORS["ttn"], label="batched sampler (after)")
    for x, (_, old, new, speedup) in zip(xs, cases):
        ax.annotate(f"{old:,.0f} ms", (x - 0.18, old), ha="center", va="bottom", fontsize=8,
                    xytext=(0, 2), textcoords="offset points")
        ax.annotate(f"{new:,.0f} ms\n{speedup}× faster", (x + 0.18, new), ha="center", va="bottom", fontsize=8,
                    xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(xs, [c[0] for c in cases])
    ax.set(yscale="log", ylabel="sampling time (ms, log scale)",
           title="TTN sampling time, bond dimension 4 (1 Ising step)")
    ax.set_ylim(10, max(c[1] for c in cases) * 5)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, out, "fig6_ttn_sampler.png")


def read_tradeoff(*paths):
    """Rows of cap_tradeoff.py output: {circuit, engine, cap, shots, t1, tn, mem, fid}.

    Duplicate (circuit, engine, cap, shots) runs are averaged.
    """
    groups = {}
    for path in paths:
        shots = None
        for line in Path(path).read_text().splitlines():
            head = re.match(r"^\d+ qubits, .* (\d+) shots", line)
            if head:
                shots = int(head.group(1))
                continue
            m = re.match(r"^(ising|ghz)\s+(\S+)\s+(\d+|—)\s+\|\s+([\d.]+) ms\s+([\d.]+) ms\s+\|\s+([\d.]+) MiB"
                         r".*\|\s+([\d.]+)", line)
            if m and shots:
                circuit, engine, cap, t1, tn, mem, fid = m.groups()
                key = (circuit, engine, None if cap == "—" else int(cap), shots)
                groups.setdefault(key, []).append((float(t1), float(tn), float(mem), float(fid)))
    rows = []
    for (circuit, engine, cap, shots), runs in groups.items():
        t1, tn, mem, fid = (sum(col) / len(col) for col in zip(*runs))
        rows.append({"circuit": circuit, "engine": engine, "cap": cap, "shots": shots,
                     "t1": t1, "tn": tn, "mem": mem, "fid": fid})
    return rows


TRADEOFF_ENGINES = {"sqsim-mps": ("mps", "o"), "aer-mps": ("aer-mps", "s")}


def fig_shots_time_memory(results, out):
    rows = read_tradeoff(results / "cap-tradeoff.txt", results / "cap-tradeoff-shots.txt")
    cases = (("ising", None, "-", "Ising, uncapped (χ 253)"),
             ("ising", 32, "--", "Ising, cap 32"),
             ("ghz", None, ":", "GHZ (χ 2)"))
    fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(10.5, 4))
    for circuit, cap, style, case_label in cases:
        for engine, (color_key, marker) in TRADEOFF_ENGINES.items():
            pts = sorted((r for r in rows if r["circuit"] == circuit and r["engine"] == engine and r["cap"] == cap),
                         key=lambda r: r["shots"])
            if not pts:
                continue
            label = f"{LABELS[color_key]}: {case_label}"
            # Time: the 1-shot point comes from the same runs (simulation only).
            xs = [1] + [p["shots"] for p in pts]
            ys = [min(p["t1"] for p in pts)] + [p["tn"] for p in pts]
            ax_t.plot(xs, ys, style, marker=marker, color=COLORS[color_key], label=label, lw=2, ms=6)
            ax_m.plot([p["shots"] for p in pts], [p["mem"] for p in pts], style, marker=marker,
                      color=COLORS[color_key], lw=2, ms=6)
    ax_t.text(0.97, 0.97, "Aer MPS uncapped at 65,536 shots\nnot run (would take ≈10 min)", transform=ax_t.transAxes,
              ha="right", va="top", fontsize=8, color="#555555")
    ax_t.set(xscale="log", yscale="log", xlabel="shots (log scale)", ylabel="time (ms, log scale)",
             title="Time: simulation + sampling")
    ax_t.set_xticks([1, 1024, 8192, 65536], ["1", "1,024", "8,192", "65,536"])
    ax_t.set_ylim(0.5, 2e6)
    ax_m.set(xscale="log", xlabel="shots (log scale)", ylabel="peak memory above baseline (MiB)",
             title="Memory: peak RSS increase")
    ax_m.set_xticks([1024, 8192, 65536], ["1,024", "8,192", "65,536"])
    ax_m.set_ylim(bottom=-5)
    handles, labels = ax_t.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("20 qubits, one thread: sqsim MPS samples all shots in one sweep, Aer MPS one shot at a time", y=1.02)
    save(fig, out, "fig7_shots_time_memory.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    for make in (fig_ghz_scaling, fig_ising_vs_aer, fig_cap_accuracy, fig_speed_vs_accuracy,
                 fig_estimate_vs_true, fig_ttn_sampler, fig_shots_time_memory):
        make(args.results, args.out)


if __name__ == "__main__":
    main()
