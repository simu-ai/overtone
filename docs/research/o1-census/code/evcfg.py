"""Event configuration for the O1 census (scratch). Loads events through overtone.data without touching src/."""
import os, numpy as np
from pathlib import Path
CEN = Path("/private/tmp/claude-501/s/888114121113/scratchpad/census")
DATA = CEN / "data"
REPO = Path("/Users/thijs/Projects/overtone")
# t0: GW150914 as in load_event; new events: GWOSC event-centred 4096 s file, 128 s trimmed at both ends
EV = {
    "GW150914": dict(gps=1126259462.4, t0=1126256896, protect=(-4.0, 1.0),
                     files={"H1": REPO/"data/H-H1_LOSC_4_V1-1126256640-4096.hdf5",
                            "L1": REPO/"data/L-L1_LOSC_4_V1-1126256640-4096.hdf5"},
                     mass_grid=((30, 46, 1), (24, 42, 1))),
    "GW151012": dict(gps=1128678900.4, t0=1128676853 + 128, protect=(-4.0, 1.0),
                     files={"H1": DATA/"H-H1_GWOSC_4KHZ_R1-1128676853-4096.hdf5",
                            "L1": DATA/"L-L1_GWOSC_4KHZ_R1-1128676853-4096.hdf5"},
                     mass_grid=((20, 40, 1), (10, 24, 1))),
    # H1 has data only from GPS 1135136228 (lock 122.6 s before the event): a 2160 s span starting 4 s later
    "GW151226": dict(gps=1135136350.6, t0=1135136232, dur=2160, protect=(-8.0, 1.0),
                     files={"H1": DATA/"H-H1_GWOSC_4KHZ_R1-1135134303-4096.hdf5",
                            "L1": DATA/"L-L1_GWOSC_4KHZ_R1-1135134303-4096.hdf5"},
                     mass_grid=((11, 21, 1), (6, 12, 1))),
}
DUR = 3840
for _e in EV.values(): _e.setdefault("dur", DUR)
EVENTS = list(EV)
def evdir(name):
    d = CEN / "ev" / name; d.mkdir(parents=True, exist_ok=True); return d

def register(name):
    """Make overtone.data.load_event work for this event without modifying src/ (runtime patch only)."""
    import overtone.data as od
    from gwpy.timeseries import TimeSeries
    e = EV[name]
    od.EVENTS[name] = e["gps"]
    if name != "GW150914":
        def load_strain(event, ifo, start, end, _orig=od.load_strain):
            if event in EV and event != "GW150914":
                return TimeSeries.read(str(EV[event]["files"][ifo]), format="hdf5.gwosc").crop(start, end)
            return _orig(event, ifo, start, end)
        od.load_strain = load_strain

def load_event(name):
    import overtone.data as od
    register(name)
    e = EV[name]
    return od.load_event(name, t0=e["t0"], duration=e["dur"], protect=e["protect"])
