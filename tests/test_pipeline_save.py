"""The compact full-span residual file (overtone.pipeline.save_residual / load_residual)."""
from types import SimpleNamespace

import numpy as np

from overtone.core import Decomposition, Event, Interval, Segment
from overtone.pipeline import load_residual, save_residual


def _dec():
    fs, n, t0, gps = 256.0, 256 * 64, 1000.0, 1040.0
    rng = np.random.default_rng(0)
    segs, tpl = {}, {"noise": {}, "sig": {}}
    for ifo in ("H1", "L1"):
        data = 1e-21 * rng.standard_normal(n)
        segs[ifo] = Segment(data, fs, t0, ifo, "synthetic", (Interval(gps - 4, gps + 1, "protected"),))
        tpl["noise"][ifo] = 0.5e-21 * np.sin(2 * np.pi * 60 * np.arange(n) / fs)
        s = np.zeros(n)
        s[int(36 * fs):int(41 * fs)] = 3e-22 * rng.standard_normal(int(5 * fs))
        tpl["sig"][ifo] = s
    comps = [SimpleNamespace(name="noise", kind="noise"), SimpleNamespace(name="sig", kind="signal")]
    return Decomposition(Event("synthetic", gps, segs), comps, {"noise": {}, "sig": {}}, tpl)


def test_save_load_roundtrip(tmp_path):
    dec = _dec()
    p = tmp_path / "x_residual_full.npz"
    save_residual(dec, p)
    r = load_residual(p)
    assert r["event"] == "synthetic" and r["gps"] == 1040.0 and r["ifos"] == ["H1", "L1"]
    for ifo, seg in dec.event.segments.items():
        d = r[ifo]
        assert d["t0"] == seg.t0 and d["fs"] == seg.fs
        assert d["residual"].dtype == np.float32
        np.testing.assert_allclose(d["residual"], dec.residual(ifo), rtol=1e-6, atol=1e-28)
        np.testing.assert_allclose(d["clean"], seg.data - dec.known_noise(ifo), rtol=1e-6, atol=1e-28)
        np.testing.assert_allclose(d["template"], dec.signal(ifo), rtol=1e-6, atol=1e-30)
        np.testing.assert_array_equal(d["fit_mask"], seg.fit_mask())
        assert (~d["fit_mask"]).sum() == 5 * 256
        assert len(d["psd_f"]) == len(d["psd"]) and np.all(d["psd"] > 0)
        # clean = residual + template up to float32 rounding
        np.testing.assert_allclose(d["clean"], d["residual"] + d["template"], rtol=0, atol=1e-27)
