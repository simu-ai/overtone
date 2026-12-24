"""PE release selection (no downloads)."""
from overtone.models.external_signal import pe


def test_release_for_picks_gwtc3_for_o3b():
    assert pe.release_for("GW150914") is pe.GWTC2P1
    assert pe.release_for("GW190521") is pe.GWTC2P1
    assert pe.release_for("GW200224_222234") is pe.GWTC3
    assert pe.GWTC3.file("GW200129_065458") == "IGWN-GWTC3p0-v2-GW200129_065458_PEDataRelease_mixed_cosmo.h5"
    assert "8177023" in pe.GWTC3.url("GW200129_065458")
