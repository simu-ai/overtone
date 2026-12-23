"""Loading GWOSC strain data, cached in <repo>/data."""
from pathlib import Path
import urllib.request

import numpy as np
from gwpy.timeseries import TimeSeries

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

#: merger GPS times (GWTC), hardcoded so nothing depends on the GWOSC event API
EVENTS = {"GW150914": 1126259462.4}

#: GWOSC bulk files (4096 s, 4 kHz) and where to get them
FILES = {
    "GW150914": {
        "H1": "https://gwosc.org/archive/data/O1/1126170624/H-H1_LOSC_4_V1-1126256640-4096.hdf5",
        "L1": "https://gwosc.org/archive/data/O1/1126170624/L-L1_LOSC_4_V1-1126256640-4096.hdf5",
    },
}


def load_strain(event: str, ifo: str, start: float, end: float) -> TimeSeries:
    """Strain for ``ifo`` between GPS ``start`` and ``end``, downloading the bulk file on first use."""
    url = FILES[event][ifo]
    path = DATA_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        print(f"downloading {path.name} ...")
        urllib.request.urlretrieve(url, path)
    return TimeSeries.read(path, format="hdf5.gwosc").crop(start, end)


def load_event(name: str = "GW150914", t0: float = 1126256896, duration: float = 3840,
               protect: tuple[float, float] = (-4.0, 1.0)):
    """H1 and L1 :class:`~overtone.core.Event` with the merger window ``gps + protect`` marked protected.

    Raises ``ValueError`` (naming the detector) if the strain contains NaN samples.
    """
    from overtone.core.segment import Event, Interval, Segment

    gps = EVENTS[name]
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
