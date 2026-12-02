"""SVD and truncation utilities shared by the tensor network engines."""

import numpy as np
import scipy.linalg

DEFAULT_CUTOFF = 1e-24


def svd(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        return np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError:
        return scipy.linalg.svd(matrix, full_matrices=False, lapack_driver="gesvd")


def num_to_keep(weights: np.ndarray, total: float, cutoff: float, max_bond: int | None) -> int:
    tail = np.cumsum(weights[::-1])
    droppable = int(np.searchsorted(tail, cutoff * total, side="right"))
    keep = max(1, weights.size - droppable)
    return keep if max_bond is None else min(keep, max_bond)
