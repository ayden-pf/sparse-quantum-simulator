"""Balanced tree tensor network with one physical qubit per leaf."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sqsim.engines._linalg import DEFAULT_CUTOFF, num_to_keep, svd
from sqsim.engines.sampling import SeedLike, check_sampling_args, counts_from_samples
from sqsim.ir import Circuit, Gate, GateKind


@dataclass
class TTNStats:
    max_bond_dimension: int = 1
    num_svds: int = 0
    discarded_weight: float = 0.0  # Sum of relative discarded weights over all truncations.
    # Product of 1 - discarded over all truncations (1.0 means exact), as in MPSStats.
    fidelity_estimate: float = 1.0
    peak_state_bytes: int = 0


class TTN:
    def __init__(
        self,
        num_qubits: int,
        *,
        max_bond_dimension: int | None = None,
        cutoff: float = DEFAULT_CUTOFF,
    ) -> None:
        if num_qubits < 1:
            raise ValueError("a TTN needs at least one qubit")
        if max_bond_dimension is not None and max_bond_dimension < 1:
            raise ValueError("max_bond_dimension must be positive")
        if not np.isfinite(cutoff) or cutoff < 0:
            raise ValueError("cutoff must be finite and non-negative")

        self.tensors = [np.array([[1], [0]], dtype=complex) for _ in range(num_qubits)]
        self.children: list[tuple[int, ...]] = [()] * num_qubits
        self.parents: list[int | None] = [None] * num_qubits
        self.root = self._build_tree(0, num_qubits)
        self.center = self.root
        self.num_qubits = num_qubits
        self.max_bond_dimension = max_bond_dimension
        self.cutoff = cutoff
        self.stats = TTNStats(peak_state_bytes=self.state_bytes)

    def _build_tree(self, start: int, stop: int) -> int:
        if stop - start == 1:
            return start
        middle = (start + stop) // 2
        left = self._build_tree(start, middle)
        right = self._build_tree(middle, stop)
        node = len(self.tensors)
        self.tensors.append(np.ones((1, 1, 1), dtype=complex))
        self.children.append((left, right))
        self.parents.append(None)
        self.parents[left] = self.parents[right] = node
        return node

    @property
    def state_bytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.tensors)

    def _ancestors(self, node: int) -> list[int]:
        path = [node]
        while (parent := self.parents[path[-1]]) is not None:
            path.append(parent)
        return path

    def _path(self, start: int, end: int) -> list[int]:
        up = self._ancestors(start)
        down = self._ancestors(end)
        while len(up) > 1 and len(down) > 1 and up[-2] == down[-2]:
            up.pop()
            down.pop()
        return up + down[-2::-1] if len(down) > 1 else up

    def _axis(self, node: int, neighbor: int) -> int:
        if self.parents[node] == neighbor:
            return self.tensors[node].ndim - 1
        return self.children[node].index(neighbor)

    def _factor_toward(self, node: int, neighbor: int, *, truncate: bool = False) -> None:
        axis = self._axis(node, neighbor)
        tensor = np.moveaxis(self.tensors[node], axis, -1)
        matrix = tensor.reshape(-1, tensor.shape[-1])
        if truncate:
            basis, singular, right = svd(matrix)
            weights = singular**2
            total = float(weights.sum())
            keep = num_to_keep(weights, total, self.cutoff, self.max_bond_dimension)
            kept = float(weights[:keep].sum())
            if kept:
                discarded = float(weights[keep:].sum()) / total
                self.stats.discarded_weight += discarded
                self.stats.fidelity_estimate *= 1.0 - discarded
                singular = singular[:keep] * np.sqrt(total / kept)
            else:
                singular = singular[:keep]
            basis = basis[:, :keep]
            transfer = singular[:, None] * right[:keep]
            self.stats.num_svds += 1
            self.stats.max_bond_dimension = max(self.stats.max_bond_dimension, keep)
        else:
            basis, transfer = np.linalg.qr(matrix, mode="reduced")
        self.tensors[node] = np.moveaxis(basis.reshape(*tensor.shape[:-1], -1), -1, axis)

        axis = self._axis(neighbor, node)
        joined = np.tensordot(transfer, self.tensors[neighbor], axes=(1, axis))
        self.tensors[neighbor] = np.moveaxis(joined, 0, axis)
        self.stats.peak_state_bytes = max(self.stats.peak_state_bytes, self.state_bytes)

    def apply_gate(self, gate: Gate) -> None:
        if gate.num_qubits == 1:
            (qubit,) = gate.qubits
            self.tensors[qubit] = gate.matrix @ self.tensors[qubit]
        elif gate.num_qubits == 2:
            self._apply_pair(gate)
        else:
            from sqsim.convert import lower_gate

            factors, phase = lower_gate(gate)
            for factor in factors:
                self.apply_gate(factor)
            self.tensors[self.center] *= np.exp(1j * phase)

    def _apply_pair(self, gate: Gate) -> None:
        first, second = gate.qubits
        path = self._path(first, second)
        center_path = self._path(self.center, first)
        for node, neighbor in zip(center_path, center_path[1:]):
            self._factor_toward(node, neighbor)

        if gate.kind is GateKind.DIAGONAL:
            phases = gate.diagonal().reshape(2, 2).T
            left_ops = np.eye(2)[:, :, None] * np.eye(2)[:, None, :]
            right_ops = phases[:, :, None] * np.eye(2)
        else:
            operator = gate.matrix.reshape(2, 2, 2, 2).transpose(1, 3, 0, 2).reshape(4, 4)
            left, singular, right = np.linalg.svd(operator, full_matrices=False)
            rank = np.count_nonzero(singular)
            left_ops = left[:, :rank].T.reshape(rank, 2, 2)
            right_ops = (singular[:rank, None] * right[:rank]).reshape(rank, 2, 2)
        for qubit, factors in ((first, left_ops), (second, right_ops)):
            self.tensors[qubit] = np.einsum("aoi,ib->oba", factors, self.tensors[qubit]).reshape(2, -1)

        identity = np.eye(len(left_ops))
        for previous, node, following in zip(path, path[1:], path[2:]):
            axes = self._axis(node, previous), self._axis(node, following)
            tensor = np.moveaxis(self.tensors[node], axes, (-2, -1))
            expanded = np.einsum("...ij,ab->...iajb", tensor, identity)
            shape = (*tensor.shape[:-2], tensor.shape[-2] * len(identity), tensor.shape[-1] * len(identity))
            self.tensors[node] = np.moveaxis(expanded.reshape(shape), (-2, -1), axes)
        self.stats.peak_state_bytes = max(self.stats.peak_state_bytes, self.state_bytes)

        for node, neighbor in zip(path[:0:-1], path[-2::-1]):
            self._factor_toward(node, neighbor)
        for node, neighbor in zip(path, path[1:]):
            self._factor_toward(node, neighbor, truncate=True)
        self.center = second

    def to_statevector(self) -> np.ndarray:
        """Expand to a little-endian statevector for small correctness checks."""
        def contract(node: int) -> np.ndarray:
            tensor = self.tensors[node]
            if not self.children[node]:
                return tensor
            left, right = self.children[node]
            return np.einsum("ai,bj,ijp->abp", contract(left), contract(right), tensor, optimize=True).reshape(
                -1, tensor.shape[-1]
            )

        return contract(self.root).reshape((2,) * self.num_qubits).T.reshape(-1)

    def _message(self, node: int, messages: list[np.ndarray]) -> np.ndarray:
        left, right = self.children[node]
        tensor = self.tensors[node]
        with_left = np.tensordot(messages[left], tensor, axes=(0, 0))
        with_both = np.tensordot(messages[right], with_left, axes=(0, 1))
        return np.tensordot(with_both, tensor.conj().swapaxes(0, 1), axes=((0, 1), (0, 1)))

    def _project(
        self, messages: list[np.ndarray], path: list[int], bit: int
    ) -> tuple[float, list[np.ndarray]]:
        updated = messages.copy()
        leaf = self.tensors[path[0]][bit]
        updated[path[0]] = np.outer(leaf, leaf.conj())
        for node in path[1:]:
            updated[node] = self._message(node, updated)
        return max(0.0, float(updated[self.root][0, 0].real)), updated

    def sample(
        self, qubits: Sequence[int], shots: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw weighted measurement prefixes by contracting tree environments."""
        messages = []
        for node, tensor in enumerate(self.tensors):
            message = (
                self._message(node, messages)
                if self.children[node]
                else tensor.T @ tensor.conj()
            )
            messages.append(message)

        paths = [self._ancestors(qubit) for qubit in qubits]
        pending = [((), shots, messages)]
        outcomes = []
        weights = []
        while pending:
            prefix, weight, messages = pending.pop()
            if len(prefix) == len(paths):
                outcomes.append(prefix)
                weights.append(weight)
                continue

            path = paths[len(prefix)]
            p0, zero = self._project(messages, path, 0)
            p1, one = self._project(messages, path, 1)
            if p0 + p1 == 0:
                raise FloatingPointError("TTN measurement prefix has zero norm")
            ones = rng.binomial(weight, p1 / (p0 + p1))
            for bit, count, probability, child in ((0, weight - ones, p0, zero), (1, ones, p1, one)):
                if count:
                    for node in path:
                        child[node] = child[node] / probability
                    pending.append(((*prefix, bit), count, child))
        return np.asarray(outcomes, dtype=np.uint8), np.asarray(weights, dtype=np.int64)


def simulate(circuit: Circuit, **options) -> TTN:
    state = TTN(circuit.num_qubits, **options)
    for gate in circuit.gates:
        state.apply_gate(gate)
    return state


def statevector(circuit: Circuit, **options) -> np.ndarray:
    if not circuit.num_qubits:
        return np.array([np.exp(1j * circuit.global_phase)])
    return np.exp(1j * circuit.global_phase) * simulate(circuit, **options).to_statevector()


def run(
    circuit: Circuit,
    shots: int,
    seed: SeedLike = None,
    *,
    max_bond_dimension: int | None = None,
    cutoff: float = DEFAULT_CUTOFF,
) -> tuple[dict[str, int], TTN]:
    check_sampling_args(circuit, shots)
    state = simulate(circuit, max_bond_dimension=max_bond_dimension, cutoff=cutoff)
    qubits = [measurement.qubit for measurement in circuit.measurements]
    samples, weights = state.sample(qubits, shots, np.random.default_rng(seed))
    return counts_from_samples(samples, circuit, weights), state


def sample_counts(
    circuit: Circuit,
    shots: int,
    seed: SeedLike = None,
    *,
    max_bond_dimension: int | None = None,
    cutoff: float = DEFAULT_CUTOFF,
) -> dict[str, int]:
    return run(circuit, shots, seed, max_bond_dimension=max_bond_dimension, cutoff=cutoff)[0]
