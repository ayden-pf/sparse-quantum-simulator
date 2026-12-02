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

    def sample(
        self, qubits: Sequence[int], shots: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``shots`` samples of ``qubits`` as weighted branches.

        Returns ``(bits, weights)``: ``bits[i, j]`` is the outcome of
        ``qubits[j]`` in branch ``i``, and ``weights[i]`` is how many shots it
        stands for. Rows can repeat when only unmeasured qubits differ;
        ``counts_from_samples`` merges them.

        The tree is first made canonical toward the root, so every other tensor
        is an isometry pointing up and an unsampled subtree contracts to the
        identity. Leaves are then sampled in order (qubit 0 first). Once all
        leaves of a subtree are sampled, the subtree collapses to one vector per
        branch, so each step only contracts the path from the current leaf to
        the root. All live branches are processed together in batched array
        operations, and shots are split with binomial draws, so the work grows
        with the number of distinct prefixes rather than with shots.
        """
        path = self._ancestors(self.center)
        for node, parent in zip(path, path[1:]):
            self._factor_toward(node, parent)
        self.center = self.root

        weights = np.array([shots], dtype=np.int64)
        bits = np.zeros((1, 0), dtype=np.uint8)
        finished: dict[int, np.ndarray] = {}  # subtree root -> (branches, parent bond) vector
        max_bond = max(max(tensor.shape) for tensor in self.tensors)

        for leaf in range(self.num_qubits):
            # Amplitudes of both outcomes of this leaf: (bit, branch, bond).
            amps = np.repeat(self.tensors[leaf][:, None, :], len(weights), axis=1)
            # Close every subtree whose last leaf this is. Its left part is
            # already finished, so the result is still a single vector.
            node, absorbed = leaf, []
            while (parent := self.parents[node]) is not None and self.children[parent][1] == node:
                left = self.children[parent][0]
                absorbed.append(left)
                amps = _batched_apply(amps[:, :, None, :], finished[left], self.tensors[parent])[:, :, 0]
                node = parent
            top = node

            # Probability of each outcome, computed in chunks of branches so the
            # intermediate arrays (about bond**3 per branch) stay bounded.
            probs = np.empty((2, len(weights)))
            chunk = max(1, _CHUNK_BYTES // (32 * max_bond**3))
            for start in range(0, len(weights), chunk):
                rows = slice(start, start + chunk)
                probs[:, rows] = self._outcome_probabilities(
                    amps[:, rows], {k: v[rows] for k, v in finished.items()}, top
                )
            total = probs.sum(axis=0)
            if np.any(total <= 0):
                raise FloatingPointError("TTN measurement prefix has zero norm")
            ones = rng.binomial(weights, np.clip(probs[1] / total, 0.0, 1.0))

            kept = [k for k in finished if k not in absorbed]
            parts: dict[int, list[np.ndarray]] = {k: [] for k in (*kept, top)}
            next_weights, next_bits = [], []
            for bit, counts in ((0, weights - ones), (1, ones)):
                alive = counts > 0
                # Normalize so the conditioned state has unit norm.
                parts[top].append(amps[bit, alive] / np.sqrt(probs[bit, alive])[:, None])
                for k in kept:
                    parts[k].append(finished[k][alive])
                next_weights.append(counts[alive])
                next_bits.append(np.hstack([bits[alive], np.full((alive.sum(), 1), bit, np.uint8)]))
            finished = {k: np.concatenate(v) for k, v in parts.items()}
            weights = np.concatenate(next_weights)
            bits = np.concatenate(next_bits)

        return bits[:, list(qubits)], weights

    def _outcome_probabilities(
        self, amps: np.ndarray, finished: dict[int, np.ndarray], top: int
    ) -> np.ndarray:
        """Unnormalized probability of each outcome of the current leaf, per branch.

        ``amps`` is (bit, branch, bond) for the finished subtree rooted at
        ``top``. Contracts the rest of the path to the root. The reduced state
        is kept as factor^H @ factor, with factor of shape (bit, branch, k, bond)
        and k compressed to at most the bond dimension.
        """
        factor = amps[:, :, None, :]
        current = top
        while (parent := self.parents[current]) is not None:
            tensor = self.tensors[parent]
            left, _ = self.children[parent]
            if current == left:  # unsampled right subtree: identity
                s, x, k, a = factor.shape
                factor = (factor.reshape(-1, a) @ tensor.reshape(a, -1)).reshape(
                    s, x, k * tensor.shape[1], tensor.shape[2]
                )
                if factor.shape[2] > factor.shape[3]:
                    factor = np.linalg.qr(factor, mode="r")
            else:  # finished left subtree
                factor = _batched_apply(factor, finished[left], tensor)
            current = parent
        return np.einsum("sxkc,sxkc->sx", factor, factor.conj()).real


_CHUNK_BYTES = 1 << 28
"""Rough memory budget (256 MiB) for the per-chunk arrays in TTN.sample."""


def _batched_apply(factor: np.ndarray, left: np.ndarray, tensor: np.ndarray) -> np.ndarray:
    """Contract a parent node with a finished left child, per branch.

    ``factor`` is (bit, branch, k, b) on the right child's bond, ``left`` is
    (branch, a) for the finished left child, and ``tensor`` is the parent's
    (a, b, c). Returns (bit, branch, k, c), using batched matrix products.
    """
    s, x, k, b = factor.shape
    a, _, c = tensor.shape
    with_left = (left @ tensor.reshape(a, -1)).reshape(x, b, c)
    out = factor.transpose(1, 0, 2, 3).reshape(x, s * k, b) @ with_left
    return out.reshape(x, s, k, c).transpose(1, 0, 2, 3)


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
