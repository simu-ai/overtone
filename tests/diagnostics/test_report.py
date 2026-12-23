import numpy as np
import pandas as pd
import pytest

from overtone.core import Decomposition, Event, Segment
from overtone.diagnostics import response_summary
from overtone.models.response.model import ResponseState

COLUMNS = ["ifo", "g_rms", "g_merger", "g_merger_err", "inpaint_rms", "n_lines", "lines"]


def _state(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(100.0)
    measured = np.ones(100, bool)
    measured[40:50] = False
    g = 0.01 * rng.normal(size=100)
    return ResponseState(t=t, g=g, measured=measured, lines=(991.75, 995.65), inpaint_rms=0.002,
                         g_merger=float(g[45]), g_merger_err=0.002, lowpass_hz=0.03)


def _dec(states):
    seg = {ifo: Segment(np.zeros(8), 4.0, 0.0, ifo, "synthetic") for ifo in ("H1", "L1")}
    return Decomposition(event=Event("synthetic", 1.0, seg), components=[], states=states, templates={})


@pytest.mark.parametrize("seed", range(3))
def test_response_summary_columns(seed):
    states = {"H1": _state(seed), "L1": _state(seed + 10)}
    df = response_summary(_dec({"response": states}))
    assert list(df.columns) == COLUMNS
    assert list(df.ifo) == ["H1", "L1"]
    assert np.isfinite(df[COLUMNS[1:6]].to_numpy(float)).all()
    st = states["H1"]
    assert df.g_rms[0] == pytest.approx(np.sqrt(np.mean(st.g[st.measured] ** 2)))
    assert df.n_lines[0] == 2 and df.lines[0] == (991.75, 995.65)


def test_response_summary_absent():
    df = response_summary(_dec({}))
    assert isinstance(df, pd.DataFrame) and df.empty and list(df.columns) == COLUMNS


def test_response_summary_no_measured_samples_is_nan_without_warning():
    import warnings
    st = _state(0)
    st.measured[:] = False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        df = response_summary(_dec({"response": {"H1": st}}))
    assert np.isnan(df.g_rms[0])
