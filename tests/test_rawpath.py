"""Raw-data path (overtone.rawpath): whitening, mask record, template subtraction, save/load round trip."""
import warnings

warnings.filterwarnings("ignore", message="Wswiglal-redir-stdio")

import numpy as np

from overtone import rawpath
from overtone.core import Event, Interval, Segment

FS = 1024


def _coloured(n, seed=0):
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    return np.fft.irfft(X * (1 + (30 / np.maximum(f, 1)) ** 2) * 1e-21, n)


def test_whiten_gives_unit_variance_and_ignores_protected_samples():
    n = 256 * FS
    x = _coloured(n)
    ok = np.ones(n, bool)
    ok[100 * FS:104 * FS] = False
    x[100 * FS:104 * FS] += 1e-17                     # huge, but excluded from the PSD
    w, f, P = rawpath.whiten(x, FS, ok)
    inner = slice(8 * FS, 96 * FS)
    assert abs(np.std(w[inner]) - 1) < 0.05
    assert len(f) == len(P) == 4 * FS // 2 + 1


def test_mask_record_flags_a_glitch_but_not_the_merger_zone():
    n = 256 * FS
    rng = np.random.default_rng(1)
    x = rng.standard_normal(n)
    t = np.arange(n) / FS - 128.0
    x[(t > 50) & (t < 50.02)] += 40.0                 # glitch off-source
    x[(t > -0.2) & (t < 0.0)] += 40.0                 # "merger" inside the zone: reported, never gated
    m = rawpath.mask_record(x, FS, t, (-4.0, 1.0))
    assert sum(a < 50 < b for a, b in m["gates"]) == 1
    taper = m["taper"]                                 # gates (with tapers) stay clear of the zone (-1, 0.5)
    assert all(b + taper <= -1.0 or a - taper >= 0.5 for a, b in m["gates"])
    assert any(fl["in_zone"] for fl in m["flags"])


def test_save_load_round_trip(tmp_path):
    n = 300 * FS
    x = np.random.default_rng(2).standard_normal(n)
    arrays = {"event": "X", "gps": 1e9, "protect": np.array([-4.0, 1.0]), "half": 64.0, "version": "1.0",
              "H1_t0": 1e9 - 150, "H1_fs": float(FS), "H1_n": n, "H1_white16": x.astype(np.float16),
              "H1_near_start": 86 * FS, "H1_near": x[86 * FS:214 * FS].astype(np.float32),
              "H1_template_near": np.zeros(128 * FS, np.float32), "H1_psd_f": np.arange(3.0),
              "H1_psd": np.ones(3)}
    rawpath.save(tmp_path, "X", arrays, {"H1": {"gates": []}}, {"event": "X", "a": np.float64(1.5)})
    r = rawpath.load(tmp_path, "X")
    assert r["ifos"] == ["H1"] and r["summary"]["a"] == 1.5
    assert np.max(np.abs(r["H1"]["white"] - x)) < 2e-3 * np.max(np.abs(x))
    assert np.array_equal(r["H1"]["near"], x[86 * FS:214 * FS].astype(np.float32))


def test_psd_survives_storage_and_v1_0_psd_is_dropped(tmp_path):
    f = np.linspace(0, 2048, 8193)
    P = np.full(f.size, 3e-47)                          # below float32's smallest subnormal (1.4e-45)
    n = 300 * FS
    base = {"event": "X", "gps": 1e9, "protect": np.array([-4.0, 1.0]), "half": 64.0, "version": "1.1",
            "H1_t0": 1e9 - 150, "H1_fs": float(FS), "H1_n": n, "H1_white16": np.zeros(n, np.float16),
            "H1_near_start": 86 * FS, "H1_near": np.zeros(128 * FS, np.float32),
            "H1_template_near": np.zeros(128 * FS, np.float32)}
    rawpath.save(tmp_path, "X", {**base, **rawpath.psd_arrays("H1", f, P)}, {"H1": {"gates": []}}, {"event": "X"})
    assert np.array_equal(rawpath.load(tmp_path, "X")["H1"]["psd"], P)
    old = {**base, "H1_psd_f": f.astype(np.float32), "H1_psd": P.astype(np.float32)}
    rawpath.save(tmp_path, "Y", old, {"H1": {"gates": []}}, {"event": "Y"})
    assert rawpath.load(tmp_path, "Y")["H1"]["psd"] is None
