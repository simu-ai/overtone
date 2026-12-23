"""Decomposition-level reports built from the residual diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core import Decomposition
from ..dsp import line_excess
from .lines import find_lines, line_spectrum
from .residual import _tile_ratio, _usable, gaussianity, tf_excess, whiten, whiteness

STAGES = ("raw", "known noise removed", "residual")
_COLUMNS = ["ifo", "stage", "window", "max_ratio", "n_excess", "excess_kurtosis", "tail_5sigma",
            "expected_tail", "n_tiles_over", "tile_max"]


def _stage_data(dec: Decomposition, ifo: str, stage: str) -> np.ndarray:
    if stage == "raw":
        return dec.event.segments[ifo].data
    if stage == "known noise removed":
        return dec.event.segments[ifo].data - dec.known_noise(ifo)
    if stage == "residual":
        return dec.residual(ifo)
    raise ValueError(f"unknown stage {stage!r}")


def report(dec: Decomposition, stages=STAGES, threshold: float = 25.0) -> pd.DataFrame:
    """One row per (ifo, stage) over the fit-mask samples, plus a ``window="protected"`` row.

    The protected row (only when the segment has protected samples) holds ``tf_excess`` of the protected
    window, whitened and normalised with the fit-mask statistics, so a signal there stands out.
    """
    rows = []
    for ifo, seg in dec.event.segments.items():
        fit = seg.fit_mask()
        for stage in stages:
            x = _stage_data(dec, ifo, stage)
            tf = tf_excess(x, seg.fs, fit, threshold=threshold)
            rows.append({"ifo": ifo, "stage": stage, "window": "fit",
                         **whiteness(x, seg.fs, mask=fit), **gaussianity(x, seg.fs, fit),
                         "n_tiles_over": tf["n_tiles_over"], "tile_max": tf["max"]})
            if not fit.all():
                prot = _usable(seg.n, seg.fs, ~fit)
                r = _tile_ratio(whiten(x, seg.fs, fit), seg.fs, 0.5, _usable(seg.n, seg.fs, fit), prot)
                rows.append({"ifo": ifo, "stage": stage, "window": "protected",
                             "n_tiles_over": int(np.sum(r > threshold)), "tile_max": float(r.max())})
    return pd.DataFrame(rows, columns=_COLUMNS)


def footprint_check(dec: Decomposition, min_ratio: float = 20.0) -> pd.DataFrame:
    """Lines left in the residual inside each noise component's footprint bands.

    One row per remaining ``find_lines`` peak: its ratio in the residual spectrum, and ``line_excess``
    with only this component left in the data (``excess_before``: residual + its template) and in the
    residual (``excess_after``). Frequency bands only; the footprint's time ranges are not used.
    """
    rows = []
    for c in dec.components:
        if c.kind != "noise":
            continue
        for ifo, seg in dec.event.segments.items():
            res = dec.residual(ifo)
            before = res + dec.templates[c.name][ifo]
            spec = line_spectrum(res, seg.fs)
            for lo, hi in c.footprint(ifo).bands:
                for _, p in find_lines(spec, fmin=lo, fmax=hi, min_ratio=min_ratio).iterrows():
                    rows.append({"component": c.name, "ifo": ifo, "f": p.f, "ratio": p.ratio,
                                 "excess_before": line_excess(before, seg.fs, p.f),
                                 "excess_after": line_excess(res, seg.fs, p.f)})
    return pd.DataFrame(rows, columns=["component", "ifo", "f", "ratio", "excess_before", "excess_after"])


_RESPONSE_COLUMNS = ["ifo", "g_rms", "g_merger", "g_merger_err", "inpaint_rms", "n_lines", "lines"]


def response_summary(dec: Decomposition) -> pd.DataFrame:
    """One row per ifo of the ``response`` component: rms of g(t) over the measured samples, g at the merger
    (with its in-paint error), the in-paint rms and the reference lines used. Empty (same columns) when the
    run has no ``response`` component. A sibling of ``report`` so that its table keeps one schema."""
    rows = []
    for ifo, st in dec.states.get("response", {}).items():
        rows.append({"ifo": ifo, "g_rms": float(np.sqrt(np.mean(st.g[st.measured] ** 2))) if st.measured.any() else float("nan"),
                     "g_merger": st.g_merger, "g_merger_err": st.g_merger_err,
                     "inpaint_rms": st.inpaint_rms, "n_lines": len(st.lines), "lines": tuple(st.lines)})
    return pd.DataFrame(rows, columns=_RESPONSE_COLUMNS)
