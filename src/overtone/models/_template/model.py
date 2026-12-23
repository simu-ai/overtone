"""Minimal example model: a constant offset fitted on unprotected samples. Copy this folder to start a model."""
from __future__ import annotations

import numpy as np

from overtone.core.component import Component, Footprint
from overtone.core.segment import Segment


class TemplateComponent(Component):
    name = "template"
    version = "0.1"
    kind = "noise"
    # To use another component's fitted state (e.g. a gain wobble), declare it and accept ``context``:
    #     requires = ("response",)
    #     def fit(self, segment, previous=None, context=None): ...  # context == {"response": state_for_this_ifo}
    # The driver then checks the required component comes earlier in the list and passes its latest state.

    def footprint(self, ifo: str) -> Footprint:
        return Footprint(bands=((0.0, 0.0),))

    def fit(self, segment: Segment, previous=None) -> float:
        return float(np.mean(segment.data[segment.fit_mask()]))

    def template(self, state, segment: Segment) -> np.ndarray:
        return np.full(segment.n, state, dtype=np.float64)


COMPONENT = TemplateComponent
