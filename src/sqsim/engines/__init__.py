"""Simulation engines. Each engine consumes a :class:`sqsim.ir.Circuit`.

Engine contract
---------------
An engine is a module that defines::

    sample_counts(circuit: Circuit, shots: int, seed=None, **options) -> dict[str, int]

returning Qiskit-style counts (keys of length ``num_clbits``, clbit 0
rightmost, no register spaces); :mod:`sqsim.engines.sampling` builds those.
``options`` are the engine's own settings (e.g. ``max_bond_dimension``).
Declare them as explicit keyword arguments, not ``**options``:
``sqsim.Simulator`` checks user options against this signature, so a typo
fails at construction. An engine with no settings simply doesn't accept any.
Engines with statistics can also define `run` with the same parameters and
return `(counts, state)`, where `state.stats` is a dataclass.

Adding an engine
----------------
Put it in its own module and add one line to :data:`ENGINES`. It then works
with ``sqsim.Simulator(method=<name>)`` and the benchmarks with no other
changes. Modules are imported only when used, so one engine's dependencies
(or bugs) never affect the others.
"""

from __future__ import annotations

import importlib
from types import ModuleType

ENGINES: dict[str, str] = {
    "dense": "sqsim.engines.dense",
    "mps": "sqsim.engines.mps",
    "ttn": "sqsim.engines.ttn",
}
"""Engine name (the ``method`` users pass) -> module implementing it."""


def get_engine(name: str) -> ModuleType:
    """Import and return the engine module registered as ``name``."""
    try:
        module_name = ENGINES[name]
    except KeyError:
        known = ", ".join(repr(n) for n in ENGINES)
        raise ValueError(f"unknown method {name!r}; available: {known}") from None
    return importlib.import_module(module_name)
