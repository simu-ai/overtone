"""The leftover check (overtone.pipeline.leftover): signal left in the residual at the merger vs off-source."""
import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np
import pytest

from overtone.core import Decomposition
from overtone.models.signal.model import SignalComponent
from overtone.models.signal.tests.test_model import _event
from overtone.pipeline import combine_leftover, leftover, posterior_leftover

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


# --- posterior-marginalised leftover with the external (LVK-sample) signal --------------------------------------

@pytest.fixture(scope="module")
def ext_dec():
    from overtone.models.external_signal.model import ExternalSignalComponent
    from overtone.models.external_signal.tests.test_model import _event as ext_event, _samples
    s, meta = _samples()
    s = np.concatenate([s] * 2)                     # 6 draws: three masses, each twice
    comp = ExternalSignalComponent({"samples": (s, meta)})
    ev, _ = ext_event(comp, scale=1.0, sample=1)
    states = comp.fit_event(ev)
    tpl = {i: comp.template(states[i], seg) for i, seg in ev.segments.items()}
    return Decomposition(ev, [comp], {comp.name: states}, {comp.name: tpl})


def test_posterior_leftover_matches_full_leftover(ext_dec):
    fam = ((1.0,), (1.0, 0.75), (0.0,))
    pl = posterior_leftover(ext_dec, n=3, half=40.0, family=fam, arrays=True)
    comp = ext_dec.components[0]
    s, meta = comp._samples(ext_dec.event)
    assert pl["run_rho2"] == pytest.approx(leftover(ext_dec, half=40.0, family=fam)["leftover_rho2"])
    for r in pl["rows"]:
        res = {i: seg.data - comp.strain(s[r["sample"]], meta, seg)[0] for i, seg in ext_dec.event.segments.items()}
        full = leftover(ext_dec, half=40.0, family=fam, residuals=res)
        assert r["rho2"] == pytest.approx(full["leftover_rho2"], rel=0.02, abs=0.5)
        assert r["z_H1"] == pytest.approx(full["leftover_z_H1"], rel=0.02, abs=0.05)
    assert 0 <= pl["p_frac_below_0.05_net"] <= 1 and pl["null_n"] > 100


def test_combine_leftover():
    rng = np.random.default_rng(0)
    null = rng.chisquare(4, 5000)
    ev = {"a": {"rho2_mean": float(np.median(null)), "null_rho2": null},
          "b": {"rho2_mean": float(np.median(null)), "null_rho2": null}}
    c = combine_leftover(ev)
    assert 0.3 < c["stacked_p"] < 0.7 and c["n_events"] == 2
    ev["a"]["rho2_mean"] = ev["b"]["rho2_mean"] = 40.0
    c = combine_leftover(ev)
    assert c["stacked_p"] < 0.01 and c["fisher_p"] < 0.01
