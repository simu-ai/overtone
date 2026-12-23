import numpy as np

from overtone.core import Interval, Segment
from overtone.models._template.model import COMPONENT, TemplateComponent


def test_template_component_roundtrip():
    rng = np.random.default_rng(0)
    data = 3.0 + 0.1 * rng.standard_normal(1024)
    data[400:600] += 100.0                                # protected burst must be ignored
    seg = Segment(data, fs=256.0, t0=0.0, ifo="H1", event="x",
                  masks=(Interval(400 / 256, 600 / 256),))
    comp = COMPONENT()
    state = comp.fit(seg)
    assert COMPONENT is TemplateComponent
    assert abs(state - 3.0) < 0.05
    tpl = comp.template(state, seg)
    assert tpl.shape == (seg.n,) and tpl.dtype == np.float64
