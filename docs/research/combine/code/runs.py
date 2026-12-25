"""Load a finished -lvk run as a light, Decomposition-like object (no strain download, no noise refit).

Two sources: the 34 batch events (<EVENT>-lvk_residual_full.npz + _states.pkl, pipeline.load_residual) and the
five earlier runs (<EVENT>-lvk_smart_filters.pkl, Decomposition.load). Both give the same LightRun: per ifo a
Segment whose data is the residual (with the protected mask), the signal component (as configured in the run) and
its states, residual()/signal()/clean() accessors; what pipeline._leftover_scan and overtone.combine need."""
from __future__ import annotations

import pickle
import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np

from overtone.core.segment import Event, Interval, Segment
from overtone.data import DATA_DIR

RUNS = DATA_DIR / "runs"


class LightRun:
    def __init__(self, name, gps, protect, ifo_data, comp, states, converged=None):
        self.name, self.gps, self.protect = name, gps, protect
        self._d = ifo_data
        segs = {}
        for ifo, d in ifo_data.items():
            segs[ifo] = Segment(np.asarray(d["residual"], dtype=np.float64), d["fs"], d["t0"], ifo, name,
                                masks=(Interval(gps + protect[0], gps + protect[1]),))
        self.event = Event(name, gps, segs)
        self.components = [comp]
        self.states = {comp.name: states}
        self.templates = {comp.name: {ifo: np.asarray(d["template"], dtype=np.float64) for ifo, d in ifo_data.items()}}
        self.converged = converged

    def residual(self, ifo):
        return self.event.segments[ifo].data

    def signal(self, ifo):
        return self.templates[self.components[0].name][ifo]

    def clean(self, ifo):
        return np.asarray(self._d[ifo]["clean"], dtype=np.float64)

    def psd(self, ifo):
        return self._d[ifo]["psd_f"], self._d[ifo]["psd"]


def batch_events():
    return sorted(p.name.split("-lvk")[0] for p in RUNS.glob("*-lvk_residual_full.npz"))


def original_events():
    return sorted(p.name.split("-lvk")[0] for p in RUNS.glob("*-lvk_smart_filters.pkl"))


def all_events():
    import json
    names = set(batch_events()) | set(original_events())
    return sorted(names, key=lambda n: json.loads((RUNS / f"{n}-lvk_summary.json").read_text())["gps"])


def load(name) -> LightRun:
    from overtone.core.driver import _component_class
    from overtone import pipeline
    full = RUNS / f"{name}-lvk_residual_full.npz"
    if full.exists():
        r = pipeline.load_residual(full)
        with open(RUNS / f"{name}-lvk_states.pkl", "rb") as f:
            blob = pickle.load(f)
        spec = next(s for s in blob["components"] if s["name"] == "external_signal")
        comp = _component_class(spec)(spec["settings"])
        protect = tuple(blob["event_source"]["load_event"]["protect"])
        return LightRun(name, r["gps"], protect, {i: r[i] for i in r["ifos"]}, comp, blob["states"][comp.name],
                        blob["converged"])
    from overtone.core.driver import Decomposition
    dec = Decomposition.load(RUNS / f"{name}-lvk_smart_filters.pkl")
    comp, states = pipeline.signal_of(dec)
    seg = next(iter(dec.event.segments.values()))
    m = next(m for m in seg.masks if m.purpose == "protected")
    protect = (m.start - dec.event.gps, m.end - dec.event.gps)
    d = {}
    for ifo, s in dec.event.segments.items():
        f, P = pipeline.residual_psd(dec, ifo)
        d[ifo] = {"t0": s.t0, "fs": s.fs, "residual": dec.residual(ifo), "clean": s.data - dec.known_noise(ifo),
                  "template": dec.signal(ifo), "fit_mask": s.fit_mask(), "psd_f": f, "psd": P}
    return LightRun(name, dec.event.gps, protect, d, comp, states, dec.converged)
