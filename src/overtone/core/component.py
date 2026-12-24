"""The Component base class: the shape every smart-filter model implements."""
from __future__ import annotations

import abc
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Literal

import numpy as np

from .segment import Event, Segment


class Stage(str, Enum):
    RESEARCH = "research"
    FIT = "fit"
    VALIDATED = "validated"


@dataclass(frozen=True)
class Footprint:
    """Where a component lives: frequency bands (Hz) and time ranges (s from segment start; None = all)."""
    bands: tuple[tuple[float, float], ...]
    times: tuple[tuple[float, float], ...] | None = None


class Component(abc.ABC):
    name: ClassVar[str]
    version: ClassVar[str]
    kind: ClassVar[Literal["noise", "signal"]]
    # Names of components whose fitted states this one needs; they must come earlier in the component list.
    # May be overridden as a property (e.g. depending on settings).
    requires: ClassVar[tuple[str, ...]] = ()
    # Optional hint appended to the driver's error when a required component is missing or misordered.
    requires_help: ClassVar[str] = ""

    def __init__(self, settings: dict | None = None):
        self.settings = {**self.default_settings(), **(settings or {})}

    @classmethod
    def default_settings(cls) -> dict:
        return {}

    def footprint(self, ifo: str) -> Footprint:
        raise NotImplementedError(f"{self.name} does not declare a footprint")

    def occupied(self, state, ifo: str) -> tuple[tuple[float, float], ...]:
        """Frequency bands (Hz) where the fitted ``state``'s template lives: what another component's line search
        (e.g. the resonance census) must leave alone. Default: the footprint (the maximum set); models whose
        template depends on the data override it with the bands the fit actually uses."""
        return tuple(self.footprint(ifo).bands)

    @abc.abstractmethod
    def fit(self, segment: Segment, previous=None, context=None) -> Any:
        """Fit this component to ``segment``; ``previous`` is its state from the last pass (or None).

        ``context`` is only passed when :attr:`requires` is non-empty: ``{required_name: state for this ifo}``.
        """

    @abc.abstractmethod
    def template(self, state, segment: Segment) -> np.ndarray:
        """Real float64 array of length ``segment.n``."""

    def fit_event(self, event: Event, previous: dict | None = None, context: dict | None = None) -> dict[str, Any]:
        """Fit every detector. ``context`` is ``{required_name: {ifo: state}}`` (None unless ``requires``)."""
        previous = previous or {}
        if context is None:
            return {ifo: self.fit(seg, previous.get(ifo)) for ifo, seg in event.segments.items()}
        return {ifo: self.fit(seg, previous.get(ifo), context={r: st[ifo] for r, st in context.items()})
                for ifo, seg in event.segments.items()}

    def calibrate(self, segments: list[Segment]) -> dict:
        return self.settings

    def loglik(self, state) -> float | None:
        return getattr(state, "loglik", None)
