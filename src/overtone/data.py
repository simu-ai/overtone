"""Loading GWOSC strain data, cached in <repo>/data."""
from pathlib import Path
import urllib.request

import numpy as np
from gwpy.timeseries import TimeSeries

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

#: merger GPS times (GWTC), hardcoded so nothing depends on the GWOSC event API
EVENTS = {
    "GW150914": 1126259462.4,
    "GW151226": 1135136350.6,
    "GW170104": 1167559936.6,
    "GW170814": 1186741861.5,
    "GW190412": 1239082262.1,
    "GW190521": 1242442967.4,
}

#: GWOSC 4096 s, 4 kHz files per event (H1 and L1 urls are the same with H-H1 -> L-L1)
_H1_FILES = {
    "GW150914": "https://gwosc.org/archive/data/O1/1126170624/H-H1_LOSC_4_V1-1126256640-4096.hdf5",
    "GW151226": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW151226/v2/H-H1_GWOSC_4KHZ_R1-1135134303-4096.hdf5",
    "GW170104": "https://gwosc.org/archive/data/O2_4KHZ_R1/1167065088/H-H1_GWOSC_O2_4KHZ_R1-1167556608-4096.hdf5",
    "GW170814": "https://gwosc.org/archive/data/O2_4KHZ_R1/1185939456/H-H1_GWOSC_O2_4KHZ_R1-1186738176-4096.hdf5",
    "GW190412": "https://gwosc.org/archive/data/O3a_4KHZ_R1/1238368256/H-H1_GWOSC_O3a_4KHZ_R1-1239080960-4096.hdf5",
    "GW190521": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190521/v4/H-H1_GWOSC_4KHZ_R1-1242440920-4096.hdf5",
}
FILES = {e: {"H1": u, "L1": u.replace("/H-H1_", "/L-L1_")} for e, u in _H1_FILES.items()}

#: the analysis span starts this long after the file start (GW150914: 1126256896 = file start + 256 s) and runs
#: to the end of the 4096 s file, 3840 s in all
SPAN_OFFSET = 256.0
SPAN = 3840.0
MIN_SPAN = 1024.0       # shortest clean span accepted when the file has NaN gaps


def register_event(name: str, gps: float, h1_url: str, l1_url: str | None = None) -> None:
    """Add an event at run time (one call per event; the GWOSC ``gwosc.locate.get_event_urls`` gives the urls)."""
    EVENTS[name] = float(gps)
    FILES[name] = {"H1": h1_url, "L1": l1_url or h1_url.replace("/H-H1_", "/L-L1_")}


def file_start(event: str) -> float:
    """GPS start of the event's GWOSC file (from its name: ``...-<gps>-<duration>.hdf5``)."""
    return float(FILES[event]["H1"].rsplit("-", 2)[1])


def _path(event: str, ifo: str) -> Path:
    url = FILES[event][ifo]
    path = DATA_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        print(f"downloading {path.name} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def load_strain(event: str, ifo: str, start: float, end: float) -> TimeSeries:
    """Strain for ``ifo`` between GPS ``start`` and ``end``, downloading the bulk file on first use."""
    return TimeSeries.read(_path(event, ifo), format="hdf5.gwosc").crop(start, end)


def clean_span(name: str, t0: float, duration: float, min_span: float = MIN_SPAN) -> tuple[float, float]:
    """Longest span inside ``[t0, t0 + duration]`` with no NaN in either detector that contains the merger.

    Returns ``(t0, duration)`` on whole seconds; raises ``ValueError`` if it is shorter than ``min_span``."""
    gps = EVENTS[name]
    bad = None
    for ifo in ("H1", "L1"):
        ts = load_strain(name, ifo, t0, t0 + duration)
        fs = float(ts.sample_rate.value)
        x = np.asarray(ts.value)
        n = int(len(x) // fs)
        b = np.isnan(x[:int(n * fs)]).reshape(n, -1).any(axis=1)     # per whole second
        bad = b if bad is None else bad[:n] | b[:len(bad)]
    i_m = int((gps - t0) // 1)
    if bad[i_m]:
        raise ValueError(f"{name}: NaN at the merger")
    lo = i_m
    while lo > 0 and not bad[lo - 1]:
        lo -= 1
    hi = i_m
    while hi < len(bad) - 1 and not bad[hi + 1]:
        hi += 1
    span = hi + 1 - lo
    if span < min_span:
        raise ValueError(f"{name}: longest clean span around the merger is {span} s < {min_span:g} s")
    return float(t0 + lo), float(span)


def load_event(name: str = "GW150914", t0: float | None = None, duration: float | None = None,
               protect: tuple[float, float] = (-4.0, 1.0), crop_nans: bool = False):
    """H1 and L1 :class:`~overtone.core.Event` with the merger window ``gps + protect`` marked protected.

    ``t0`` / ``duration`` default to the event file's start + SPAN_OFFSET and SPAN (GW150914: GPS 1126256896,
    3840 s). Raises ``ValueError`` (naming the detector) if the strain contains NaN samples, unless
    ``crop_nans``: then the span is cropped to the longest NaN-free span containing the merger (:func:`clean_span`).
    """
    from overtone.core.segment import Event, Interval, Segment

    gps = EVENTS[name]
    if t0 is None:
        t0 = file_start(name) + SPAN_OFFSET
    if duration is None:
        duration = SPAN
    if crop_nans:
        t0, duration = clean_span(name, t0, duration)
    mask = Interval(gps + protect[0], gps + protect[1], "protected")
    segments = {}
    for ifo in ("H1", "L1"):
        ts = load_strain(name, ifo, t0, t0 + duration)
        data = np.asarray(ts.value, dtype=np.float64)
        k = int(np.sum(np.isnan(data)))
        if k:
            raise ValueError(f"{ifo}: {k} NaN samples in [{t0}, {t0+duration}]")
        segments[ifo] = Segment(data, float(ts.sample_rate.value), float(t0), ifo, name, (mask,))
    return Event(name, gps, segments)


# ------------------------------------------------------------------ GW170814 auxiliary-channel release
# GWOSC serves the whole release as ONE tar (~19 GB, HDF5, 64 s per file, H1 then L1, not time-ordered).
# The server supports HTTP range requests, so we index the tar by reading only its 512-byte member headers
# and then download just the members we want.
AUX_URL = "https://gwosc.org/aux/hdf/"
AUX_DIR = DATA_DIR / "aux_GW170814"
AUX_SPAN = (1186736448, 1186747264)   # GPS span of the release files (64 s before the nominal start)


def _range(url, start, length):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.status != 206:
            raise RuntimeError(f"server ignored the range request (HTTP {resp.status})")
        return resp.read()


def aux_index(url=AUX_URL, refresh=False):
    """DataFrame of all tar members: name, ifo, gps, data offset, size. Cached as CSV in AUX_DIR."""
    import re
    import pandas as pd
    cache = AUX_DIR / "index.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache)
    rows, pos = [], 0
    while True:
        hdr = _range(url, pos, 512)
        if hdr.strip(b"\0") == b"":            # two zero blocks mark the end of the archive
            break
        name = hdr[:100].split(b"\0", 1)[0].decode()
        size = int(hdr[124:136].split(b"\0", 1)[0].strip() or b"0", 8)
        m = re.search(r"([HL]1)_AUXR-(\d+)-(\d+)\.h5$", name)
        if m:
            rows.append({"name": name, "ifo": m[1], "gps": int(m[2]), "duration": int(m[3]),
                         "offset": pos + 512, "size": size})
        pos += 512 + (size + 511) // 512 * 512
    df = pd.DataFrame(rows).sort_values(["ifo", "gps"], ignore_index=True)
    AUX_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def fetch_aux(row, url=AUX_URL, chunk=8 << 20):
    """Download one indexed member (a row of :func:`aux_index`) into AUX_DIR; returns its path."""
    path = AUX_DIR / row["name"].rsplit("/", 1)[1]
    if path.exists() and path.stat().st_size == row["size"]:
        return path
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as fh:
        for s in range(0, int(row["size"]), chunk):
            fh.write(_range(url, int(row["offset"]) + s, min(chunk, int(row["size"]) - s)))
    tmp.rename(path)
    return path


def pick_scattered(index, ifo, n=10):
    """n members for ``ifo`` spread evenly over the release span (first and last included)."""
    import numpy as np
    sub = index[index.ifo == ifo].reset_index(drop=True)
    return sub.iloc[np.unique(np.round(np.linspace(0, len(sub) - 1, n)).astype(int))]


#: the event's file id in the LVK PE data releases (overtone.models.external_signal.pe; GWTC-2.1, Zenodo 6513631)
PE_FILES = {
    "GW150914": "GW150914_095045",
    "GW151226": "GW151226_033853",
    "GW170104": "GW170104_101158",
    "GW170814": "GW170814_103043",
    "GW190412": "GW190412_053044",
    "GW190521": "GW190521_030229",
}
