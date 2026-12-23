"""Iterative refit driver: backfitting of components against each other's residuals."""
from __future__ import annotations

import hashlib
import importlib
import pickle
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .component import Component
from .segment import Event

_FORMAT = 2


@dataclass
class PassRecord:
    index: int
    changes: dict[str, dict[str, float]]   # component -> ifo -> relative template change
    seconds: float                          # fitting time of the pass (diagnostics not included)
    diagnostics: dict | None = None         # result of refine(..., diagnostics=...) after this pass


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

    def save(self, path, include_data: bool = True) -> None:
        """Pickle the fitted states, the run history and how to rebuild each component (class path, version,
        settings). Templates are not stored; :meth:`load` recomputes them from the states.

        With ``include_data=False`` the strain is not stored either, only the :func:`overtone.data.load_event`
        arguments that reproduce it (plus a checksum per detector, checked on load). That needs an event
        loaded by ``load_event`` with a single protected interval.
        """
        blob = {
            "format": _FORMAT,
            "components": [{"name": c.name, "module": type(c).__module__, "qualname": type(c).__qualname__,
                            "version": type(c).version, "settings": c.settings} for c in self.components],
            "states": self.states,
            "history": self.history,
            "converged": self.converged,
            "event": self.event if include_data else None,
            "event_source": None if include_data else _event_source(self.event),
        }
        with open(Path(path), "wb") as f:
            pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path) -> Decomposition:
        """Rebuild a saved run: re-instantiate each component from its class path (falling back to the model
        registry), warn about version mismatches, then recompute the templates from the saved states.

        This unpickles the file: only load run files from a trusted source.
        """
        with open(Path(path), "rb") as f:
            blob = pickle.load(f)
        if not isinstance(blob, dict) or blob.get("format") != _FORMAT:
            raise ValueError(f"{path}: not a run file of format {_FORMAT} (older runs must be re-run)")
        components = []
        for spec in blob["components"]:
            comp_cls = _component_class(spec)
            if spec["version"] != comp_cls.version:
                warnings.warn(f"component {spec['name']!r}: saved with version {spec['version']}, "
                              f"installed version is {comp_cls.version}", UserWarning)
            components.append(comp_cls(spec["settings"]))
        if blob["event"] is not None:
            event = blob["event"]
        else:
            event = _event_from_source(blob["event_source"])
        states = blob["states"]
        templates = {c.name: {ifo: _validate(c.name, ifo, c.template(states[c.name][ifo], seg), seg.n)
                              for ifo, seg in event.segments.items()}
                     for c in components}
        return cls(event, components, states, templates, blob["history"], blob["converged"])


def _component_class(spec: dict) -> type[Component]:
    try:
        obj = importlib.import_module(spec["module"])
        for part in spec["qualname"].split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError):
        from .registry import get
        obj = get(spec["name"])
    if not (isinstance(obj, type) and issubclass(obj, Component)):
        raise TypeError(f"{spec['module']}.{spec['qualname']} is not a Component subclass")
    return obj


def _checksum(data: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(data, dtype=np.float64).tobytes()).hexdigest()


def _event_source(event: Event) -> dict:
    from overtone.data import EVENTS
    seg = next(iter(event.segments.values()))
    protected = [m for m in seg.masks if m.purpose == "protected"]
    if event.name not in EVENTS or len(protected) != 1 or any(m.purpose != "protected" for m in seg.masks):
        raise ValueError("include_data=False needs an event from overtone.data.load_event "
                         "(a known event with exactly one protected interval)")
    m = protected[0]
    return {"load_event": {"name": event.name, "t0": seg.t0, "duration": seg.duration,
                           "protect": (m.start - event.gps, m.end - event.gps)},
            "checksums": {ifo: _checksum(s.data) for ifo, s in event.segments.items()}}


def _event_from_source(source: dict) -> Event:
    from overtone.data import load_event
    event = load_event(**source["load_event"])
    for ifo, digest in source["checksums"].items():
        if ifo not in event.segments or _checksum(event.segments[ifo].data) != digest:
            raise ValueError(f"{ifo}: reloaded strain differs from the strain this run was fitted on")
    return event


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
           callback: Callable[[PassRecord], None] | None = None,
           diagnostics: Callable[[Decomposition], dict] | None = None) -> Decomposition:
    """Backfitting: each component refits to the data minus every other component's template.

    ``diagnostics``, if given, is called with the decomposition after every pass; its result is stored in
    that pass's :attr:`PassRecord.diagnostics` (before ``callback`` sees the record).
    """
    names = [c.name for c in components]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise ValueError(f"component names must be unique; duplicated: {', '.join(dups)}")
    for i, c in enumerate(components):
        for r in c.requires:
            if r not in names:
                problem = f"component {c.name!r} requires {r!r}, which is not in the component list"
            elif names.index(r) >= i:
                problem = (f"component {c.name!r} requires {r!r}, which is itself or a later component; "
                           f"it must come earlier in the component list")
            else:
                continue
            raise ValueError(f"{problem}. {c.requires_help}" if c.requires_help else problem)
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
            if c.requires:
                states[c.name] = c.fit_event(event.with_data(partial), previous=states.get(c.name),
                                             context={r: states[r] for r in c.requires})
            else:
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
        if diagnostics is not None:
            record.diagnostics = diagnostics(dec)
        dec.history.append(record)
        if callback is not None:
            callback(record)
        if p > 0 and all(v < tol for per in changes.values() for v in per.values()):
            dec.converged = True
            break
    return dec
