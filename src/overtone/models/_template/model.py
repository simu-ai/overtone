"""Minimal example model: a constant offset fitted on unprotected samples. Copy this folder to start a model."""
from __future__ import annotations

import numpy as np

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment


class TemplateComponent(Component):
    name = "template"
    version = "0.1"
    kind = "noise"

    def footprint(self, ifo: str) -> Footprint:
        return Footprint(bands=((0.0, 0.0),))

    def fit(self, segment: Segment, previous=None) -> float:
        return float(np.mean(segment.data[segment.fit_mask()]))

    def template(self, state, segment: Segment) -> np.ndarray:
        return np.full(segment.n, state, dtype=np.float64)


COMPONENT = TemplateComponent
