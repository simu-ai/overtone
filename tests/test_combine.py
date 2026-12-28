"""overtone.combine: the transient mask and the injection-calibrated null's signal stage."""
import numpy as np
import pytest
from scipy.stats import kstest

from overtone.combine import gate_window, linear_basis, select_refit, transient_mask, zone_gates, zone_window

FS = 1024.0


def _noise(seconds=600.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS - seconds / 2                 # merger at the centre
    return t, rng.standard_normal(n)


def _blip(t, t0, amp, width=0.005, f=200.0):
    return amp * np.exp(-0.5 * ((t - t0) / width) ** 2) * np.cos(2 * np.pi * f * (t - t0))


def test_clean_gaussian_is_barely_masked():
    t, x = _noise()
    m = transient_mask(x, FS, t)
    assert m["fraction_zeroed"] < 1e-4 and len(m["gates"]) <= 1
    assert m["sigma"] == pytest.approx(1.0, abs=0.01)


def test_glitches_found_and_merger_zone_untouched():
    t, x = _noise(seed=1)
    x = x + _blip(t, -100.0, 25.0) + _blip(t, 50.0, 12.0)          # loud short blips
    burst = (t > 120.0) & (t < 121.0)                               # a quiet 1 s burst: power x 2, no 6 sigma sample
    x[burst] *= 1.45
    x = x + _blip(t, -0.3, 30.0) + _blip(t, -1.15, 30.0)            # inside the merger zone, and just before it
    m = transient_mask(x, FS, t)
    w = m["window"]
    for tg in (-100.0, 50.0, 120.5):
        assert w[np.argmin(np.abs(t - tg))] == 0.0, tg
        assert any(f["start"] - 0.6 <= tg <= f["end"] + 0.6 and f["gated"] for f in m["flags"]), tg
    zone = (t >= -1.0) & (t <= 0.5)
    assert np.all(w[zone] == 1.0)
    inz = [f for f in m["flags"] if f["in_zone"]]
    assert any(f["start"] <= -0.3 <= f["end"] and f["peak_z"] > 20 for f in inz)
    assert w[np.argmin(np.abs(t + 1.15))] < 1.0                     # the gate before the zone is clipped, not dropped
    assert m["fraction_zeroed"] < 0.03                               # ~2.5 s per loud blip (1 s power window)


def test_gate_window_taper():
    t = np.linspace(-2, 2, 4001)
    w = gate_window(t, [(-0.5, 0.5)], 0.25)
    assert w[np.argmin(np.abs(t))] == 0 and w[0] == 1 and w[-1] == 1
    assert w[np.argmin(np.abs(t - 0.625))] == pytest.approx(0.5, abs=0.01)
    assert np.all(np.diff(w[t > 0.5]) >= -1e-12)


def test_select_refit_picks_best_and_refits_amplitude():
    rng = np.random.default_rng(0)
    h = rng.standard_normal((5, 300))
    d = 1.3 * h[2] + 0.1 * rng.standard_normal(300)
    c = (h @ d)[None, None, :]
    k, j, A, score, _ = select_refit(c, np.zeros_like(c), (h * h).sum(1)[None, :], "own")
    assert k == 2 and j == 0 and A == pytest.approx(1.3, abs=0.02)


def _toy(n_events=300, n_inj=60, n_cand=60, dim=1500, tangent=6, seed=3):
    """Fit-to-noise in a linear toy. The event's template is the max-likelihood point (the truth plus the noise's
    projection on the tangent space), so the naive leftover p (against plain noise) is conservative. The candidates
    are posterior draws about the event's own data. Injection nulls: "select" picks the best candidate for each
    injection (under-fits: the cloud is centred on the on-source data), "linear" moves the template by the
    injection noise's projection on the cloud's principal directions (combine.linear_basis), which calibrates."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, tangent + 5)))
    h = 10.0 * q[:, 0]
    e = q[:, 1:tangent + 1].T                                       # tangent directions (unit)
    # leftover family: h's direction and 3 tangents, each half outside the fitted space
    fam = (q[:, :4] + q[:, tangent + 1:]).T / np.sqrt(2)

    def stat(r):
        return float(np.max((fam @ r) ** 2))

    p = {"naive": [], "select": [], "linear": []}
    for _ in range(n_events):
        n_on = rng.standard_normal(dim)
        on = stat(n_on - (e.T @ (e @ n_on)) - h * (h @ n_on) / (h @ h))          # max-L: tangent + amplitude fit
        cand = h + (e @ n_on + rng.standard_normal((n_cand, tangent))) @ e     # posterior draws about the data
        xc = cand - cand.mean(axis=0)
        lam, u = np.linalg.eigh(xc @ xc.T)
        pcs = (xc.T @ (u[:, lam > 1e-9 * lam.max()] / np.sqrt(lam[lam > 1e-9 * lam.max()]))).T
        eig = (pcs @ xc.T) ** 2
        atoms = np.vstack([h, pcs[eig.sum(axis=1) / (n_cand - 1) > 0.5]])
        M = linear_basis(atoms @ atoms.T, range(len(atoms)))
        nulls = {"naive": [], "select": [], "linear": []}
        for _ in range(n_inj):
            n_i = rng.standard_normal(dim)
            nulls["naive"].append(stat(n_i))
            c = (cand @ (n_i + h))[None, None, :]
            k, _, A, _, _ = select_refit(c, np.zeros_like(c), (cand * cand).sum(1)[None, :], "own")
            nulls["select"].append(stat(n_i + h - A * cand[k]))
            nulls["linear"].append(stat(n_i - atoms.T @ (M @ (M.T @ (atoms @ n_i)))))
        for key, v in nulls.items():
            p[key].append((1 + np.sum(np.array(v) >= on)) / (1 + n_inj))
    return {k: np.array(v) for k, v in p.items()}


def test_injection_null_calibrates_a_fit_to_noise_toy():
    p = _toy()
    assert np.mean(p["naive"]) > 0.6 and kstest(p["naive"], "uniform").pvalue < 1e-4
    assert np.mean(p["select"]) > 0.6                              # selection from the on-source cloud under-fits
    assert abs(np.mean(p["linear"]) - 0.5) < 0.06 and kstest(p["linear"], "uniform").pvalue > 0.01


@pytest.mark.slow
def test_injection_null_linear_update_matches_full_scan():
    import warnings
    warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")
    from overtone.core import Decomposition
    from overtone.models.external_signal.model import ExternalSignalComponent
    from overtone.models.external_signal.tests.test_model import _event as ext_event, _samples
    from overtone.combine import injection_null
    from overtone.pipeline import _leftover_scan
    s, meta = _samples()
    s = np.concatenate([s] * 3)
    s["mass_1"] += np.repeat([0.0, 0.4, -0.4], 3)
    s["phase"] += np.repeat([0.0, 0.2, -0.2], 3)
    s["log_likelihood"][1] = 10.0
    comp = ExternalSignalComponent({"samples": (s, meta)})
    ev, _ = ext_event(comp, scale=1.0, sample=1)
    states = comp.fit_event(ev)
    tpl = {i: comp.template(states[i], seg) for i, seg in ev.segments.items()}
    dec = Decomposition(ev, [comp], {comp.name: states}, {comp.name: tpl})
    fam = ((1.0,), (1.0, 0.75), (0.0,))
    out = injection_null(dec, n=3, candidates=8, half=40.0, family=fam, select=(), min_spacing=2.0, debug=True,
                         linear=("amp", "lin_01"))
    assert out["n_inj"] == 3 and out["proj_on_amp"] == pytest.approx(0.0, abs=0.01)
    ia, ib = out["ia_ib"]
    for v in ("amp", "lin_01"):
        for j in range(out["n_inj"]):
            res = {}
            for ifo, seg in ev.segments.items():
                x = dec.residual(ifo).copy()
                s0 = ia + out["shifts"][j]
                x[s0:s0 + ib - ia] -= sum(c * a for c, a in zip(out[f"fit_{v}"][j], out["atoms"][ifo]))
                res[ifo] = x
            sc = _leftover_scan(dec, res, half=40.0, family=fam)
            assert out[f"rho2_{v}"][j] == pytest.approx(float(sc["netmax"][out["windows"][j]]), rel=0.02, abs=0.2)


def test_zone_moves_to_fake_merger_time():
    """A fake merger time gets the real merger's ungated zone; the real zone is then gated like any other time."""
    t, x = _noise(seed=2)
    x = x + _blip(t, -0.3, 30.0) + _blip(t, 100.2, 30.0) + _blip(t, -150.0, 30.0)   # real zone, fake zone, elsewhere
    m = transient_mask(x, FS, t)
    rec = {k: m[k] for k in ("flags", "taper", "settings", "gates")}
    assert zone_gates(rec, 0.0) == m["gates"]                       # on-source: bit-identical
    assert np.array_equal(zone_window(rec, t, 0.0), m["window"])
    at = {tg: np.argmin(np.abs(t - tg)) for tg in (-0.3, 100.2, -150.0)}
    w_fake = zone_window(rec, t, 100.0)
    assert np.all(w_fake[(t >= 99.0) & (t <= 100.5)] == 1.0)        # the fake's zone is ungated, glitch kept
    assert w_fake[at[-0.3]] == 0.0 and w_fake[at[-150.0]] == 0.0    # real zone and elsewhere gated
    w_other = zone_window(rec, t, -200.0)
    assert w_other[at[100.2]] == 0.0 and w_other[at[-0.3]] == 0.0   # for another fake time: gated
    assert m["window"][at[100.2]] == 0.0
    w_none = zone_window(rec, t, None)
    assert np.all(w_none <= m["window"]) and w_none[at[-0.3]] == 0.0
