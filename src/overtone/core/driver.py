"""Iterative refit driver: backfitting of components against each other's residuals."""
from __future__ import annotations

import pickle
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .component import Component
from .segment import Event


@dataclass
class PassRecord:
    index: int
    changes: dict[str, dict[str, float]]   # component -> ifo -> relative template change
    seconds: float


@dataclass
class Decomposition:
    event: Event
    components: list[Component]
    states: dict[str, dict[str, Any]]
    templates: dict[str, dict[str, np.ndarray]]
    history: list[PassRecord] = field(default_factory=list)
    converged: bool = False

    def _sum(self, ifo: str, kind: str | None) -> np.ndarray:
        total = np.zeros(self.event.segments[ifo].n)
        for c in self.components:
            if kind is None or c.kind == kind:
                total = total + self.templates[c.name][ifo]
        return total

    def residual(self, ifo: str) -> np.ndarray:
        return self.event.segments[ifo].data - self._sum(ifo, None)

    def known_noise(self, ifo: str) -> np.ndarray:
        return self._sum(ifo, "noise")

    def signal(self, ifo: str) -> np.ndarray:
        return self._sum(ifo, "signal")

    def save(self, path) -> None:
        versions = {c.name: c.version for c in self.components}
        with open(Path(path), "wb") as f:
            pickle.dump({"decomposition": self, "versions": versions}, f)

    @classmethod
    def load(cls, path) -> Decomposition:
        with open(Path(path), "rb") as f:
            blob = pickle.load(f)
        dec = blob["decomposition"]
        for c in dec.components:
            stored = blob["versions"].get(c.name)
            if stored != type(c).version:
                warnings.warn(f"component {c.name!r}: saved with version {stored}, "
                              f"installed version is {type(c).version}", UserWarning)
        return dec


def _validate(name: str, ifo: str, arr, n: int) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim != 1:
        raise ValueError(f"{name}/{ifo}: template must be 1-D, got shape {arr.shape}")
    if np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name}/{ifo}: template must be real, got dtype {arr.dtype}")
    if len(arr) != n:
        raise ValueError(f"{name}/{ifo}: template length {len(arr)} != segment length {n}")
    arr = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}/{ifo}: template has {int(np.sum(~np.isfinite(arr)))} non-finite samples")
    return arr


def refine(event: Event, components: list[Component], max_passes: int = 5, tol: float = 1e-3,
           callback: Callable[[PassRecord], None] | None = None) -> Decomposition:
    """Backfitting: each component refits to the data minus every other component's template."""
    names = [c.name for c in components]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise ValueError(f"component names must be unique; duplicated: {', '.join(dups)}")
    states: dict[str, dict[str, Any]] = {}
    templates = {c.name: {ifo: np.zeros(seg.n) for ifo, seg in event.segments.items()}
                 for c in components}
    dec = Decomposition(event, components, states, templates)  # shares the dicts above
    for p in range(max_passes):
        t_start = time.perf_counter()
        changes: dict[str, dict[str, float]] = {}
        for c in components:
            partial = {ifo: seg.data - sum(templates[o.name][ifo] for o in components if o is not c)
                       for ifo, seg in event.segments.items()}
            states[c.name] = c.fit_event(event.with_data(partial), previous=states.get(c.name))
            new = {ifo: _validate(c.name, ifo, c.template(states[c.name][ifo], seg), seg.n)
                   for ifo, seg in event.segments.items()}
            if p == 0:
                changes[c.name] = {ifo: 1.0 for ifo in new}
            else:
                changes[c.name] = {
                    ifo: float(np.linalg.norm(new[ifo] - templates[c.name][ifo])
                               / max(np.linalg.norm(new[ifo]), np.linalg.norm(templates[c.name][ifo]),
                                     1e-6 * np.linalg.norm(event.segments[ifo].data)))
                    for ifo in new}
            templates[c.name] = new
        record = PassRecord(p, changes, time.perf_counter() - t_start)
        dec.history.append(record)
        if callback is not None:
            callback(record)
        if p > 0 and all(v < tol for per in changes.values() for v in per.values()):
            dec.converged = True
            break
    return dec
