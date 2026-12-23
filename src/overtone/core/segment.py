"""Data containers: a single-detector Segment, a multi-detector Event, and protected Intervals."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Interval:
    """A GPS-time interval ``[start, end]``; ``purpose="protected"`` marks samples never used for fitting."""
    start: float
    end: float
    purpose: str = "protected"


@dataclass
class Segment:
    """Uniformly sampled strain from one detector. ``t0`` is GPS; ``times`` are seconds from ``t0``."""
    data: np.ndarray
    fs: float
    t0: float
    ifo: str
    event: str
    masks: tuple[Interval, ...] = ()

    def __post_init__(self):
        self.data = np.asarray(self.data)
        if not np.all(np.isfinite(self.data)):
            k = int(np.sum(~np.isfinite(self.data)))
            raise ValueError(f"{self.ifo}: {k} non-finite samples in segment")
        end = self.t0 + self.duration
        clipped = []
        for m in self.masks:
            s, e = max(m.start, self.t0), min(m.end, end)
            if e <= s:
                continue                      # entirely outside the segment
            clipped.append(replace(m, start=s, end=e))
        self.masks = tuple(clipped)
        if any(m.purpose == "protected" and m.start <= self.t0 and m.end >= end for m in self.masks):
            raise ValueError(f"{self.ifo}: protected interval covers the whole segment")

    @property
    def n(self) -> int:
        return len(self.data)

    @property
    def duration(self) -> float:
        return self.n / self.fs

    @property
    def times(self) -> np.ndarray:
        return np.arange(self.n, dtype=np.float64) / self.fs

    def fit_mask(self) -> np.ndarray:
        """Boolean array, True where the sample may be used for fitting (outside every protected interval)."""
        t = self.t0 + self.times
        ok = np.ones(self.n, dtype=bool)
        for m in self.masks:
            if m.purpose == "protected":
                ok &= ~((t >= m.start) & (t < m.end))
        return ok

    def with_data(self, data: np.ndarray) -> Segment:
        """Same metadata, new samples."""
        return replace(self, data=data)


@dataclass
class Event:
    name: str
    gps: float
    segments: dict[str, Segment] = field(default_factory=dict)

    def with_data(self, data: dict[str, np.ndarray]) -> Event:
        """New Event whose segments carry ``data[ifo]``; detectors not in ``data`` keep their samples."""
        return Event(self.name, self.gps,
                     {ifo: seg.with_data(data[ifo]) if ifo in data else seg
                      for ifo, seg in self.segments.items()})
