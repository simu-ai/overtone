"""Recompute t_peak of a saved -lvk run with ExternalSignalComponent.peak_times (sky-delay consistent; v1.0 before
this fix took the per-detector argmax) and save the run again. Noise states and templates are untouched.
Usage: fix_tpeak.py EVENT"""
import sys
import warnings

warnings.filterwarnings("ignore")
from dataclasses import replace

from overtone.core import Decomposition
from overtone.models.external_signal import pe
from overtone.models.signal.model import _condition, _series
from overtone.pipeline import signal_of


def main(ev):
    path = f"/Users/thijs/Projects/overtone/data/runs/{ev}-lvk_smart_filters.pkl"
    dec = Decomposition.load(path)
    comp, st = signal_of(dec)
    event = dec.event
    first = st["H1"]
    s, meta = comp._samples(event)
    p = s[first.sample]
    w0, w1 = comp.settings["window"]
    hs = {i: _condition(_series(replace(seg, data=dec.signal(i)), event.gps + w0, event.gps + w1))
          for i, seg in event.segments.items()}
    new = comp.peak_times(p, event, hs, {i: st[i].psd for i in st}, first.m1, first.m2, first.chi)
    for i in st:
        print(ev, i, f"t_peak shift {1e3 * (new[i] - st[i].t_peak):+.2f} ms")
        st[i].t_peak = new[i]
    dec.save(path)


if __name__ == "__main__":
    main(sys.argv[1])
