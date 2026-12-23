import pickle
import warnings

import numpy as np
import pytest

from overtone.core import Component, Decomposition, Event, Interval, Segment, refine

F0 = 0.3


class Trend(Component):
    name = "trend"
    version = "1"
    kind = "noise"

    def fit(self, segment, previous=None):
        m = segment.fit_mask()
        t = segment.times
        A = np.stack([np.ones_like(t), t], axis=1)
        coef, *_ = np.linalg.lstsq(A[m], segment.data[m], rcond=None)
        return coef

    def template(self, state, segment):
        return state[0] + state[1] * segment.times


class Tone(Component):
    name = "tone"
    version = "1"
    kind = "signal"

    def fit(self, segment, previous=None):
        m = segment.fit_mask()
        t = segment.times
        A = np.stack([np.sin(2 * np.pi * F0 * t), np.cos(2 * np.pi * F0 * t)], axis=1)
        coef, *_ = np.linalg.lstsq(A[m], segment.data[m], rcond=None)
        return coef

    def template(self, state, segment):
        t = segment.times
        return state[0] * np.sin(2 * np.pi * F0 * t) + state[1] * np.cos(2 * np.pi * F0 * t)


class Bad(Component):
    name = "bad"
    version = "1"
    kind = "noise"

    def fit(self, segment, previous=None):
        return None

    def template(self, state, segment):
        return np.full(segment.n, np.nan)


def make_event(masks=(), noise_seed=0):
    fs = 10.0
    t = np.arange(int(20 * fs)) / fs
    rng = np.random.default_rng(noise_seed)
    x = 1.0 + 0.2 * t + 2 * np.sin(2 * np.pi * F0 * t + 0.5) + rng.normal(0, 0.01, t.size)
    return Event("toy", 0.0, {"H1": Segment(x, fs, 0.0, "H1", "toy", masks=masks)})


def slope(dec):
    return dec.states["trend"]["H1"][1]


def test_backfitting_converges_to_joint_fit():
    dec = refine(make_event(), [Trend(), Tone()], max_passes=50, tol=1e-6)
    assert dec.converged is True
    assert np.sqrt(np.mean(dec.residual("H1") ** 2)) < 0.02
    assert abs(slope(dec) - 0.2) < 1e-3
    assert np.allclose(dec.known_noise("H1") + dec.signal("H1") + dec.residual("H1"),
                       dec.event.segments["H1"].data)


def test_single_pass_is_worse():
    good = refine(make_event(), [Trend(), Tone()], max_passes=50, tol=1e-6)
    one = refine(make_event(), [Trend(), Tone()], max_passes=1)
    assert abs(slope(one) - 0.2) > 10 * abs(slope(good) - 0.2)


def test_nonconvergence_reported():
    calls = []
    dec = refine(make_event(), [Trend(), Tone()], max_passes=3, tol=1e-12, callback=calls.append)
    assert dec.converged is False
    assert len(dec.history) == 3
    assert len(calls) == 3


def test_bad_template_raises():
    with pytest.raises(ValueError, match="bad/H1"):
        refine(make_event(), [Bad()])


def test_save_load_roundtrip(tmp_path):
    dec = refine(make_event(), [Trend(), Tone()], max_passes=5)
    p = tmp_path / "dec.pkl"
    dec.save(p)
    with open(p, "rb") as f:
        blob = pickle.load(f)
    assert "templates" not in blob and not any(isinstance(c, Component) for c in blob["components"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = Decomposition.load(p)
    assert np.array_equal(back.residual("H1"), dec.residual("H1"))
    assert np.array_equal(back.signal("H1"), dec.signal("H1"))
    assert [type(c) for c in back.components] == [Trend, Tone]
    assert back.converged == dec.converged and len(back.history) == len(dec.history)
    Tone.version = "2"
    try:
        with pytest.warns(UserWarning, match="tone"):
            Decomposition.load(p)
    finally:
        Tone.version = "1"


def test_save_without_data_reloads_event(tmp_path, monkeypatch):
    import overtone.data as data
    masks = (Interval(9.0, 11.0),)
    calls = []

    def fake_load_event(**kwargs):
        calls.append(kwargs)
        return make_event(masks)

    monkeypatch.setitem(data.EVENTS, "toy", 0.0)
    monkeypatch.setattr(data, "load_event", fake_load_event)
    dec = refine(make_event(masks), [Trend(), Tone()], max_passes=5)
    p = tmp_path / "dec.pkl"
    dec.save(p, include_data=False)
    back = Decomposition.load(p)
    assert calls == [{"name": "toy", "t0": 0.0, "duration": 20.0, "protect": (9.0, 11.0)}]
    assert np.array_equal(back.residual("H1"), dec.residual("H1"))
    monkeypatch.setattr(data, "load_event", lambda **kw: make_event(masks, noise_seed=1))
    with pytest.raises(ValueError, match="H1: reloaded strain differs"):
        Decomposition.load(p)
    with pytest.raises(ValueError, match="include_data=False"):
        refine(make_event(), [Trend()], max_passes=1).save(p, include_data=False)


def test_diagnostics_recorded_per_pass():
    seen = []
    dec = refine(make_event(), [Trend(), Tone()], max_passes=3, tol=1e-12,
                 diagnostics=lambda d: {"rms": float(np.sqrt(np.mean(d.residual("H1") ** 2)))},
                 callback=lambda r: seen.append(r.diagnostics))
    rms = [r.diagnostics["rms"] for r in dec.history]
    assert len(rms) == 3 and rms[-1] <= rms[0] and seen == [r.diagnostics for r in dec.history]
    assert refine(make_event(), [Trend()], max_passes=1).history[0].diagnostics is None


@pytest.mark.parametrize("make", [lambda n: np.zeros(n + 1), lambda n: np.zeros((n, 1)),
                                  lambda n: np.zeros(n, dtype=complex)])
def test_other_bad_shapes_raise(make):
    class Odd(Bad):
        def template(self, state, segment):
            return make(segment.n)
    with pytest.raises(ValueError, match="bad/H1"):
        refine(make_event(), [Odd()])


class Tiny(Component):
    name = "tiny"
    version = "1"
    kind = "noise"

    def fit(self, segment, previous=None):
        return (previous or 0) + 1

    def template(self, state, segment):
        return 1e-12 * np.random.default_rng(state).normal(size=segment.n)


def test_duplicate_names_raise():
    with pytest.raises(ValueError, match="tone"):
        refine(make_event(), [Tone(), Tone()])


def test_negligible_component_does_not_block_convergence():
    dec = refine(make_event(), [Trend(), Tone(), Tiny()], max_passes=50)
    assert dec.converged is True


def test_defaults_converge_and_first_pass_changes_are_one():
    dec = refine(make_event(), [Trend(), Tone()])
    assert dec.converged is True
    assert all(v == 1.0 for per in dec.history[0].changes.values() for v in per.values())


class Needs(Component):
    name = "needs"
    version = "1"
    kind = "noise"
    requires = ("tone",)
    requires_help = "Hint: put tone first."

    def __init__(self, settings=None):
        super().__init__(settings)
        self.received = []

    def fit(self, segment, previous=None, context=None):
        self.received.append(context)
        return 0.0

    def template(self, state, segment):
        return np.zeros(segment.n)


def test_requires_missing_raises():
    with pytest.raises(ValueError, match="tone"):
        refine(make_event(), [Needs()])


def test_requires_order_raises():
    with pytest.raises(ValueError, match=r"(?s)needs.*tone.*earlier"):
        refine(make_event(), [Needs(), Tone()])


def test_requires_help_appended():
    with pytest.raises(ValueError, match="Hint: put tone first"):
        refine(make_event(), [Needs()])


def test_context_delivered():
    needs = Needs()
    seen_states = []
    refine(make_event(), [Tone(), needs], max_passes=2, tol=0.0,
           callback=None, diagnostics=lambda dec: seen_states.append(dict(dec.states["tone"])) or {})
    assert len(needs.received) == 2
    for ctx, tone_states in zip(needs.received, seen_states):
        assert set(ctx) == {"tone"}
        assert ctx["tone"] is tone_states["H1"]


def test_no_requires_unchanged():
    event = make_event()
    comps = [Trend(), Tone()]
    dec = refine(event, comps, max_passes=2, tol=0.0)
    # hand-rolled backfitting with the plain fit(segment, previous) signature
    seg = event.segments["H1"]
    tmpl = {c.name: np.zeros(seg.n) for c in comps}
    prev = {}
    for _ in range(2):
        for c in comps:
            other = sum(tmpl[o.name] for o in comps if o is not c)
            prev[c.name] = c.fit(seg.with_data(seg.data - other), prev.get(c.name))
            tmpl[c.name] = c.template(prev[c.name], seg)
    for c in comps:
        np.testing.assert_array_equal(dec.templates[c.name]["H1"], tmpl[c.name])


def _gain_event():
    """512 s of L1-like data: the five L1 reference violins and the five L1 calibration lines, a protected window."""
    from overtone.models.calibration.model import CalibrationComponent
    from overtone.models.response.model import ResponseComponent
    fs, dur = 4096, 512
    rng = np.random.default_rng(0)
    t = np.arange(fs * dur) / fs
    g = 0.005 * np.sin(2 * np.pi * 0.01 * t)
    x = rng.standard_normal(t.size)
    for f in ResponseComponent.default_settings()["reference_lines"]["L1"]:
        x += 4.0 * (1 + g) * np.cos(2 * np.pi * (f + 0.002) * t + rng.uniform(0, 2 * np.pi))
    for f in CalibrationComponent.default_settings()["frequencies"]["L1"]:
        x += 0.5 * (1 + g) * np.cos(2 * np.pi * (f + 0.001) * t + rng.uniform(0, 2 * np.pi))
    gps = 1e9 + 300.0
    seg = Segment(x, fs, 1e9, "L1", "synthetic", masks=(Interval(gps - 4, gps + 1),))
    return Event("synthetic", gps, {"L1": seg})


def test_refine_without_response_raises():
    from overtone.models.calibration.model import CalibrationComponent
    event = make_event()
    with pytest.raises(ValueError, match=r"(?s)response.*gain_aware=False"):
        refine(event, [CalibrationComponent()])
    dec = refine(event, [CalibrationComponent({"gain_aware": False, "frequencies": {"H1": (1.5,)},
                                               "band_halfwidth": 0.5})], max_passes=1)
    assert dec.states["calibration"]["H1"].lines[0].coupling == 0j


def test_save_load_round_trip_with_response(tmp_path):
    from overtone.models.calibration.model import CalibrationComponent
    from overtone.models.response.model import ResponseComponent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # response may warn about weak candidate lines
        dec = refine(_gain_event(), [ResponseComponent(), CalibrationComponent()], max_passes=2)
    state = dec.states["calibration"]["L1"]
    assert state.gain_t is not None and all(ln.gate is not None for ln in state.lines)
    p = tmp_path / "dec.pkl"
    dec.save(p)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        back = Decomposition.load(p)
    np.testing.assert_array_equal(back.residual("L1"), dec.residual("L1"))
    np.testing.assert_array_equal(back.templates["calibration"]["L1"], dec.templates["calibration"]["L1"])


def test_requires_itself_raises():
    class Selfish(Needs):
        requires = ("needs",)

    with pytest.raises(ValueError, match=r"(?s)needs.*itself or a later"):
        refine(make_event(), [Selfish()])


def test_calibration_gate_round_trip_with_nonzero_coupling(tmp_path):
    from overtone.models.calibration.model import CalibrationComponent
    from overtone.models.response.model import ResponseComponent
    fs, dur, f_cal = 2048, 3840, 331.3
    rng = np.random.default_rng(3)
    t = np.arange(fs * dur) / fs
    g = np.zeros(t.size)
    for fi, ai in zip(rng.uniform(0.003, 0.012, 30), rng.standard_normal(30)):
        g += ai * np.cos(2 * np.pi * fi * t + rng.uniform(0, 2 * np.pi))
    g *= 0.01 / g.std()
    x = rng.standard_normal(t.size)
    for f in ResponseComponent.default_settings()["reference_lines"]["L1"]:
        x += 4.0 * (1 + g) * np.cos(2 * np.pi * (f + 0.002) * t + rng.uniform(0, 2 * np.pi))
    x += 2.0 * (1 + g) * np.cos(2 * np.pi * (f_cal + 0.0007) * t + 0.8)
    gps = 1e9 + 1900.0
    seg = Segment(x, fs, 1e9, "L1", "synthetic", masks=(Interval(gps - 4, gps + 1),))
    event = Event("synthetic", gps, {"L1": seg})
    cal = CalibrationComponent({"frequencies": {"L1": (f_cal,)}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dec = refine(event, [ResponseComponent(), cal], max_passes=2)
    ln = dec.states["calibration"]["L1"].lines[0]
    assert ln.gate.passed and ln.coupling != 0
    # c error: same derivation as the calibration tests (sigma_c ~ 0.03 per component); tolerance 0.2 > 6 sigma
    assert abs(ln.coupling - 1) < 0.2
    p = tmp_path / "dec.pkl"
    dec.save(p)
    back = Decomposition.load(p)
    np.testing.assert_array_equal(back.residual("L1"), dec.residual("L1"))
