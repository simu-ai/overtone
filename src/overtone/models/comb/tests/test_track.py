"""Phase-tracked comb (``track_phase``) on simulated white noise (sigma = 1 per sample).

The simulated comb has a periodic delay over a 16 s modulation cycle (a ~2 s wide dip to -8 ms, like the reset of
the L1 1.9464 Hz comb's 37.7 s cycle) plus a slow delay wander (2 ms, 200 s period). Teeth k = 9..34 of 1.7 Hz
(15.3-57.8 Hz; 59.5 Hz would be left to the mains model), amplitude 0.05.

Derived scales used by the thresholds (N = 2^20 samples, 26 teeth):
- whitened truth power |truth|^2 = 26 * 0.05^2 / 2 * N ~ 3.4e4;
- the fit has ~210 parameters (26 complex amplitudes, 32 periodic delays, 32 complex gains, 65 slow-delay knots),
  so noise alone leaves a template error of ~210 / 3.4e4 ~ 0.6 % of |truth|^2: thresholds are 3x that (2 %);
- Cramer-Rao for one delay knot: Fisher ~ w_rms^2 |truth|^2 * (share of the data per knot), w_rms ~ 2 pi 37 Hz,
  share 1/64 (slow knots) -> sd ~ 0.2 ms per knot; the rms delay error threshold is 1 ms (~3x the combined
  periodic + slow error);
- a fixed comb loses 1 - |<exp(-i w_k tau(t))>_t|^2 of each tooth's power: computed from the truth below.
"""
import dataclasses

import numpy as np
import pytest

from overtone.core import Decomposition, Event, Interval, Segment, refine
from overtone.models.comb import track as _track
from overtone.models.comb.model import COMPONENT, CombComponent, CombState

FS, T = 4096, 256
SP, FMOD = 1.7, 1 / 16.0
K = np.arange(9, 35)
AMP = 0.05


def _tau(t):
    ph = np.mod(t * FMOD, 1.0)
    dip = -0.008 * np.exp(-0.5 * ((ph - 0.6) / 0.06) ** 2)              # ~2 s wide dip once per cycle
    return dip + 0.002 * np.sin(2 * np.pi * t / 200.0)


def _synthetic(seed=0, masks=(), burst=False):
    rng = np.random.default_rng(seed)
    t = np.arange(FS * T) / FS
    tt = t - _tau(t)
    truth = sum(AMP * np.cos(2 * np.pi * k * SP * tt + 0.3 * k) for k in K)
    x = rng.standard_normal(t.size) + truth
    if burst:
        w = (t >= 100) & (t < 105)                                           # exactly the protected window
        x[w] += 1e3 * rng.standard_normal(w.sum())                            # hard edges
    return Segment(x, FS, 1e9, "H1", "synthetic", masks=masks), truth


def _settings(track=True, **kw):
    comb = dict(name="c", spacing=SP, offset=0.0, fmin=15.0, fmax=60.0, sideband_spacing=FMOD)
    if track:
        comb["track_phase"] = {**dict(n_phase=32, q=1e-7, knot=4.0), **kw}
    absent = dict(name="absent", spacing=2.3, offset=0.0, fmin=15.0, fmax=60.0, sideband_spacing=0.1,
                  track_phase=True)
    return {"combs": {"H1": (comb, absent)}, "exclude": {"H1": ()}}


def _err(m, truth, sel=slice(None)):
    return np.sum((m[sel] - truth[sel]) ** 2) / np.sum(truth[sel] ** 2)


def _fixed_loss():
    t = np.arange(0, T, 1 / 64)
    w = 2 * np.pi * K * SP
    return 1 - np.mean(np.abs(np.mean(np.exp(-1j * np.outer(_tau(t), w)), 0)) ** 2)


def _assert_states_identical(s0: CombState, s1: CombState):
    assert len(s0.combs) == len(s1.combs)
    for a, b in zip(s0.combs, s1.combs):
        for f in dataclasses.fields(a):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if isinstance(x, dict) or isinstance(y, dict):
                assert x.keys() == y.keys(), f"{a.name}.{f.name}"
                for key in x:
                    np.testing.assert_array_equal(x[key], y[key], err_msg=f"{a.name}.track[{key}]")
            else:
                np.testing.assert_array_equal(x, y, err_msg=f"{a.name}.{f.name}")


@pytest.fixture(scope="module")
def clean():
    return _synthetic()


def test_tracking_recovers_the_delay_and_the_waveform(clean):
    seg, truth = clean
    fixed = COMPONENT(_settings(track=False))
    tracked = COMPONENT(_settings())
    s0, s1 = fixed.fit(seg), tracked.fit(seg)
    e0, e1 = _err(fixed.template(s0, seg), truth), _err(tracked.template(s1, seg), truth)
    # the fixed comb loses the decoherent part of each tooth (~30 % here), up to noise and shrinkage
    assert abs(e0 - _fixed_loss()) < 0.05
    assert e1 < 0.02
    c = s1.combs[0]
    assert c.present and c.track is not None and c.track["cost_tracked"] < c.track["cost_fixed"]
    assert set(c.k) == set(K)
    t = np.arange(0, T, 0.25)
    tau, _ = _track.evaluate(c.track, t)
    inner = (t > 8) & (t < T - 8)
    assert np.std((tau - _tau(t))[inner]) < 1e-3          # up to a constant (the teeth's common phase)


def test_absent_tracked_comb_has_no_teeth_and_no_track(clean):
    seg, _ = clean
    c = COMPONENT(_settings()).fit(seg).combs[1]
    assert not c.present and len(c.k) == 0 and c.track is None


def test_tracked_comb_is_predicted_inside_a_protected_window():
    # 5 s window away from the ends: the periodic part is predicted, the slow delay in-painted
    mask = (Interval(1e9 + 100, 1e9 + 105),)
    seg, truth = _synthetic(masks=mask)
    comp = COMPONENT(_settings())
    m = comp.template(comp.fit(seg), seg)
    win = (seg.times >= 100) & (seg.times < 105)
    assert _err(m, truth, win) < 0.02


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_protected_window_does_not_change_the_tracked_fit(seed):
    # a hard-edged x1000 burst filling exactly the protected window: every array of the state (the track
    # included) and the template identical to the bit
    mask = (Interval(1e9 + 100, 1e9 + 105),)
    comp = COMPONENT(_settings())
    clean_, _ = _synthetic(seed=seed, masks=mask)
    dirty, _ = _synthetic(seed=seed, masks=mask, burst=True)
    s0, s1 = comp.fit(clean_), comp.fit(dirty)
    assert s0.combs[0].track is not None                 # the tracked path is exercised
    _assert_states_identical(s0, s1)
    np.testing.assert_array_equal(comp.template(s0, clean_), comp.template(s1, dirty))


def test_each_part_alone_is_worse(clean):
    seg, truth = clean
    for kw in (dict(n_phase=0), dict(q=0.0)):
        comp = COMPONENT(_settings(**kw))
        c = comp.fit(seg).combs[0]
        assert len(c.track["tau_p"]) == (0 if kw.get("n_phase") == 0 else 32)
        assert len(c.track["tau_s"]) == (0 if kw.get("q") == 0.0 else int(np.ceil(T / 4.0)) + 1)
        # each part alone leaves well above the noise floor (2 %), but less than the fixed comb
        assert 0.05 < _err(comp.template(comp.fit(seg), seg), truth) < _fixed_loss()


def test_save_load_roundtrip_with_a_tracked_comb(tmp_path):
    mask = (Interval(1e9 + 100, 1e9 + 105),)
    seg, _ = _synthetic(masks=mask)
    event = Event("synthetic", 1e9 + 102, {"H1": seg})
    dec = refine(event, [COMPONENT(_settings())], max_passes=1)
    assert dec.states["comb"]["H1"].combs[0].track is not None
    p = tmp_path / "run.pkl"
    dec.save(p)
    back = Decomposition.load(p)
    assert type(back.components[0]) is CombComponent
    assert back.components[0].settings == dec.components[0].settings
    _assert_states_identical(dec.states["comb"]["H1"], back.states["comb"]["H1"])
    np.testing.assert_array_equal(back.templates["comb"]["H1"], dec.templates["comb"]["H1"])


def test_settings_and_footprint():
    with pytest.raises(ValueError):           # track_phase replaces the sidebands
        COMPONENT({"combs": {"H1": (dict(name="x", spacing=2.0, sideband_spacing=0.1, sideband_orders=(1,),
                                         track_phase=True),)}}).footprint("H1")
    with pytest.raises(ValueError):           # a periodic part needs a modulation frequency
        COMPONENT({"combs": {"H1": (dict(name="x", spacing=2.0, track_phase=True),)}}).footprint("H1")
    only = {**_settings(), "combs": {"H1": _settings()["combs"]["H1"][:1]}}
    bands = COMPONENT(only).footprint("H1").bands
    inside = lambda f: any(a <= f <= b for a, b in bands)  # noqa: E731
    assert inside(20 * SP + 0.45) and not inside(20 * SP + 0.6)      # +-0.5 Hz around a tracked tooth
    l1 = {c["name"]: c for c in CombComponent.default_settings()["combs"]["L1"]}
    assert l1["1.9464Hz"]["track_phase"] and not l1["1.9464Hz"].get("sideband_orders")
