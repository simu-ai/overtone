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

    def __init__(self, settings: dict | None = None):
        self.settings = {**self.default_settings(), **(settings or {})}

    @classmethod
    def default_settings(cls) -> dict:
        return {}

    def footprint(self, ifo: str) -> Footprint:
        raise NotImplementedError(f"{self.name} does not declare a footprint")

    @abc.abstractmethod
    def fit(self, segment: Segment, previous=None) -> Any:
        """Fit this component to ``segment``; ``previous`` is its state from the last pass (or None)."""

    @abc.abstractmethod
    def template(self, state, segment: Segment) -> np.ndarray:
        """Real float64 array of length ``segment.n``."""

    def fit_event(self, event: Event, previous: dict | None = None) -> dict[str, Any]:
        previous = previous or {}
        return {ifo: self.fit(seg, previous.get(ifo)) for ifo, seg in event.segments.items()}

    def calibrate(self, segments: list[Segment]) -> dict:
        return self.settings

    def loglik(self, state) -> float | None:
        return getattr(state, "loglik", None)
