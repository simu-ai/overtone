"""PE release selection (no downloads)."""
from overtone.models.external_signal import pe


def test_release_for_picks_gwtc3_for_o3b():
    assert pe.release_for("GW150914") is pe.GWTC2P1
    assert pe.release_for("GW190521") is pe.GWTC2P1
    assert pe.release_for("GW200224_222234") is pe.GWTC3
    assert pe.GWTC3.file("GW200129_065458") == "IGWN-GWTC3p0-v2-GW200129_065458_PEDataRelease_mixed_cosmo.h5"
    assert "8177023" in pe.GWTC3.url("GW200129_065458")


def test_release_for_o4a_and_label_choice():
    from overtone.data import EVENTS
    EVENTS.setdefault("GWTEST_O4A", 1380000000.0)
    assert pe.release_for("GWTEST_O4A") is pe.GWTC4
    assert pe.choose_label(["C00:Mixed", "C00:IMRPhenomXPHM-SpinTaylor", "C00:SEOBNRv5PHM"], pe.GWTC4) \
        == "C00:IMRPhenomXPHM-SpinTaylor"
    assert pe.choose_label(["C00:SEOBNRv5PHM"], pe.GWTC4) is None
    assert pe.choose_label(["C01:IMRPhenomXPHM"], pe.GWTC2P1) == "C01:IMRPhenomXPHM"


def test_slim_keeps_only_the_chosen_analysis_and_reads_its_flags(tmp_path):
    import h5py
    import numpy as np
    src = tmp_path / "full.hdf5"
    s = np.array([(1.0, 2.0)], dtype=[("mass_1", "f8"), ("log_likelihood", "f8")])
    with h5py.File(src, "w") as f:
        for lab in ("C00:Mixed", "C00:IMRPhenomXPHM-SpinTaylor"):
            g = f.create_group(lab)
            g["posterior_samples"] = s
            md = g.create_group("meta_data/meta_data")
            md["f_ref"], md["f_low"] = [20.0], [20.0]
            md["approximant"] = [b"IMRPhenomXPHM"]
            md["approximant_flags/PhenomXPrecVersion"] = [320]
    dst = tmp_path / pe.slim_name("full.hdf5")
    assert pe.slim(src, dst, pe.GWTC4) == "C00:IMRPhenomXPHM-SpinTaylor"
    with h5py.File(dst, "r") as f:
        assert list(f.keys()) == ["C00:IMRPhenomXPHM-SpinTaylor"]
    out, meta = pe._read(str(dst), pe.GWTC4.labels)
    assert meta["flags"] == {"PhenomXPrecVersion": 320} and meta["f_ref"] == 20.0
    assert meta["label"] == "C00:IMRPhenomXPHM-SpinTaylor" and out["mass_1"][0] == 1.0


def test_laldict_accepts_short_and_lal_names():
    import lalsimulation as ls
    from overtone.models.external_signal import waveform
    d = waveform._laldict({"PhenomXPrecVersion": 320, "hm": 122019})
    assert ls.SimInspiralWaveformParamsLookupPhenomXPrecVersion(d) == 320
    assert ls.SimInspiralWaveformParamsLookupPhenomXHMReleaseVersion(d) == 122019
