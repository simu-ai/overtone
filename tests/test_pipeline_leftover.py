"""The leftover check (overtone.pipeline.leftover): signal left in the residual at the merger vs off-source."""
import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np
import pytest

from overtone.core import Decomposition
from overtone.models.signal.model import SignalComponent
from overtone.models.signal.tests.test_model import _event
from overtone.pipeline import leftover

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def decs():
    ev, _ = _event()
    comp = SignalComponent({"mass_grid": ((32, 40, 2.0), (32, 40, 2.0)), "spin_grid": None})
    states = comp.fit_event(ev)
    fitted = {i: comp.template(states[i], seg) for i, seg in ev.segments.items()}
    none = {i: np.zeros(seg.n) for i, seg in ev.segments.items()}
    return (Decomposition(ev, [comp], {"signal": states}, {"signal": fitted}),
            Decomposition(ev, [comp], {"signal": states}, {"signal": none}))


def test_leftover_after_fit_is_noise_like(decs):
    r = leftover(decs[0], family=((1.0,), (1.0, 0.6), (0.0, 0.3)))
    assert r["leftover_null_n"] > 100
    assert r["leftover_p"] > 0.01 and r["leftover_rho2"] < 40, r


def test_leftover_sees_an_unsubtracted_signal(decs):
    # nothing subtracted: the whole SNR 20 / 15 injection is "left over"
    r = leftover(decs[1], family=((1.0,), (1.0, 0.6), (0.0, 0.3)))
    assert r["leftover_rho2"] > 400 and r["leftover_p"] <= 2 / (1 + r["leftover_null_n"]), r
    assert r["leftover_z_H1"] > 15 and r["leftover_z_L1"] > 10
