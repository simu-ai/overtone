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
    # batch 2026-12-25 (GWTC-2.1 / GWTC-3 confident BBH, H1 and L1, network SNR >~ 10; GWOSC event API GPS)
    "GW151012": 1128678900.4,
    "GW170729": 1185389807.3,
    "GW170809": 1186302519.8,
    "GW170818": 1187058327.1,
    "GW170823": 1187529256.5,
    "GW190408_181802": 1238782700.2,
    "GW190413_134308": 1239198206.7,
    "GW190421_213856": 1239917954.2,
    "GW190503_185404": 1240944862.2,
    "GW190512_180714": 1241719652.4,
    "GW190513_205428": 1241816086.7,
    "GW190517_055101": 1242107479.8,
    "GW190519_153544": 1242315362.3,
    "GW190521_074359": 1242459857.4,
    "GW190602_175927": 1243533585.0,
    "GW190701_203306": 1246048404.5,
    "GW190706_222641": 1246487219.3,
    "GW190707_093326": 1246527224.1,
    "GW190720_000836": 1247616534.7,
    "GW190727_060333": 1248242631.9,
    "GW190728_064510": 1248331528.5,
    "GW190828_063405": 1251009263.7,
    "GW190828_065509": 1251010527.8,
    "GW190915_235702": 1252627040.6,
    "GW190924_021846": 1253326744.8,
    "GW191109_010717": 1257296855.2,
    "GW191129_134029": 1259070047.1,
    "GW191204_171526": 1259514944.0,
    "GW191215_223052": 1260484270.3,
    "GW191222_033537": 1261020955.1,
    "GW191230_180458": 1261764316.4,
    "GW200128_022011": 1264213229.9,
    "GW200129_065458": 1264316116.4,
    "GW200202_154313": 1264693411.5,
    "GW200208_130117": 1265202095.9,
    "GW200219_094415": 1266140673.1,
    "GW200224_222234": 1266618172.4,
    "GW200225_060421": 1266645879.3,
    "GW200311_115853": 1267963151.3,
    "GW200316_215756": 1268431094.1,
}

#: GWOSC 4096 s, 4 kHz files per event (H1 and L1 urls are the same with H-H1 -> L-L1)
_H1_FILES = {
    "GW150914": "https://gwosc.org/archive/data/O1/1126170624/H-H1_LOSC_4_V1-1126256640-4096.hdf5",
    "GW151226": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW151226/v2/H-H1_GWOSC_4KHZ_R1-1135134303-4096.hdf5",
    "GW170104": "https://gwosc.org/archive/data/O2_4KHZ_R1/1167065088/H-H1_GWOSC_O2_4KHZ_R1-1167556608-4096.hdf5",
    "GW170814": "https://gwosc.org/archive/data/O2_4KHZ_R1/1185939456/H-H1_GWOSC_O2_4KHZ_R1-1186738176-4096.hdf5",
    "GW190412": "https://gwosc.org/archive/data/O3a_4KHZ_R1/1238368256/H-H1_GWOSC_O3a_4KHZ_R1-1239080960-4096.hdf5",
    "GW190521": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190521/v4/H-H1_GWOSC_4KHZ_R1-1242440920-4096.hdf5",
    # batch 2026-12-25: the event API's 4 kHz 4096 s files
    "GW151012": "https://gwosc.org/archive/data/O1/1128267776/H-H1_LOSC_4_V1-1128677376-4096.hdf5",
    "GW170729": "https://gwosc.org/archive/data/O2_4KHZ_R1/1184890880/H-H1_GWOSC_O2_4KHZ_R1-1185386496-4096.hdf5",
    "GW170809": "https://gwosc.org/archive/data/O2_4KHZ_R1/1185939456/H-H1_GWOSC_O2_4KHZ_R1-1186299904-4096.hdf5",
    "GW170818": "https://gwosc.org/archive/data/O2_4KHZ_R1/1186988032/H-H1_GWOSC_O2_4KHZ_R1-1187057664-4096.hdf5",
    "GW170823": "https://gwosc.org/archive/data/O2_4KHZ_R1/1186988032/H-H1_GWOSC_O2_4KHZ_R1-1187528704-4096.hdf5",
    "GW190408_181802": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190408_181802/v2/H-H1_GWOSC_4KHZ_R1-1238780653-4096.hdf5",
    "GW190413_134308": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190413_134308/v2/H-H1_GWOSC_4KHZ_R1-1239196159-4096.hdf5",
    "GW190421_213856": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190421_213856/v2/H-H1_GWOSC_4KHZ_R1-1239915907-4096.hdf5",
    "GW190503_185404": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190503_185404/v2/H-H1_GWOSC_4KHZ_R1-1240942815-4096.hdf5",
    "GW190512_180714": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190512_180714/v2/H-H1_GWOSC_4KHZ_R1-1241717605-4096.hdf5",
    "GW190513_205428": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190513_205428/v2/H-H1_GWOSC_4KHZ_R1-1241814039-4096.hdf5",
    "GW190517_055101": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190517_055101/v2/H-H1_GWOSC_4KHZ_R1-1242105432-4096.hdf5",
    "GW190519_153544": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190519_153544/v2/H-H1_GWOSC_4KHZ_R1-1242313315-4096.hdf5",
    "GW190521_074359": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190521_074359/v2/H-H1_GWOSC_4KHZ_R1-1242457810-4096.hdf5",
    "GW190602_175927": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190602_175927/v2/H-H1_GWOSC_4KHZ_R1-1243531537-4096.hdf5",
    "GW190701_203306": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190701_203306/v2/H-H1_GWOSC_4KHZ_R1-1246046357-4096.hdf5",
    "GW190706_222641": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190706_222641/v2/H-H1_GWOSC_4KHZ_R1-1246485172-4096.hdf5",
    "GW190707_093326": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190707_093326/v2/H-H1_GWOSC_4KHZ_R1-1246525177-4096.hdf5",
    "GW190720_000836": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190720_000836/v2/H-H1_GWOSC_4KHZ_R1-1247614487-4096.hdf5",
    "GW190727_060333": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190727_060333/v2/H-H1_GWOSC_4KHZ_R1-1248240584-4096.hdf5",
    "GW190728_064510": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190728_064510/v2/H-H1_GWOSC_4KHZ_R1-1248329481-4096.hdf5",
    "GW190828_063405": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190828_063405/v2/H-H1_GWOSC_4KHZ_R1-1251007216-4096.hdf5",
    "GW190828_065509": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190828_065509/v2/H-H1_GWOSC_4KHZ_R1-1251008480-4096.hdf5",
    "GW190915_235702": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190915_235702/v2/H-H1_GWOSC_4KHZ_R1-1252624993-4096.hdf5",
    "GW190924_021846": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190924_021846/v2/H-H1_GWOSC_4KHZ_R1-1253324697-4096.hdf5",
    "GW191109_010717": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191109_010717/v1/H-H1_GWOSC_4KHZ_R1-1257294808-4096.hdf5",
    "GW191129_134029": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191129_134029/v1/H-H1_GWOSC_4KHZ_R1-1259068000-4096.hdf5",
    "GW191204_171526": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191204_171526/v1/H-H1_GWOSC_4KHZ_R1-1259512896-4096.hdf5",
    "GW191215_223052": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191215_223052/v1/H-H1_GWOSC_4KHZ_R1-1260482223-4096.hdf5",
    "GW191222_033537": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191222_033537/v1/H-H1_GWOSC_4KHZ_R1-1261018908-4096.hdf5",
    "GW191230_180458": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191230_180458/v1/H-H1_GWOSC_4KHZ_R1-1261762269-4096.hdf5",
    "GW200128_022011": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200128_022011/v1/H-H1_GWOSC_4KHZ_R1-1264211182-4096.hdf5",
    "GW200129_065458": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200129_065458/v1/H-H1_GWOSC_4KHZ_R1-1264314069-4096.hdf5",
    "GW200202_154313": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200202_154313/v1/H-H1_GWOSC_4KHZ_R1-1264691364-4096.hdf5",
    "GW200208_130117": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200208_130117/v1/H-H1_GWOSC_4KHZ_R1-1265200048-4096.hdf5",
    "GW200219_094415": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200219_094415/v1/H-H1_GWOSC_4KHZ_R1-1266138626-4096.hdf5",
    "GW200224_222234": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200224_222234/v1/H-H1_GWOSC_4KHZ_R1-1266616125-4096.hdf5",
    "GW200225_060421": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200225_060421/v1/H-H1_GWOSC_4KHZ_R1-1266643832-4096.hdf5",
    "GW200311_115853": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200311_115853/v1/H-H1_GWOSC_4KHZ_R1-1267961104-4096.hdf5",
    "GW200316_215756": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200316_215756/v1/H-H1_GWOSC_4KHZ_R1-1268429047-4096.hdf5",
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


#: the event's file id in the LVK PE data releases (overtone.models.external_signal.pe: GWTC-2.1, Zenodo 6513631, for
#: O1-O3a; GWTC-3, Zenodo 8177023, for O3b; pe.release_for picks it from the GPS time)
PE_FILES = {
    "GW150914": "GW150914_095045",
    "GW151226": "GW151226_033853",
    "GW170104": "GW170104_101158",
    "GW170814": "GW170814_103043",
    "GW190412": "GW190412_053044",
    "GW190521": "GW190521_030229",
    "GW151012": "GW151012_095443",
    "GW170729": "GW170729_185629",
    "GW170809": "GW170809_082821",
    "GW170818": "GW170818_022509",
    "GW170823": "GW170823_131358",
    "GW190408_181802": "GW190408_181802",
    "GW190413_134308": "GW190413_134308",
    "GW190421_213856": "GW190421_213856",
    "GW190503_185404": "GW190503_185404",
    "GW190512_180714": "GW190512_180714",
    "GW190513_205428": "GW190513_205428",
    "GW190517_055101": "GW190517_055101",
    "GW190519_153544": "GW190519_153544",
    "GW190521_074359": "GW190521_074359",
    "GW190602_175927": "GW190602_175927",
    "GW190701_203306": "GW190701_203306",
    "GW190706_222641": "GW190706_222641",
    "GW190707_093326": "GW190707_093326",
    "GW190720_000836": "GW190720_000836",
    "GW190727_060333": "GW190727_060333",
    "GW190728_064510": "GW190728_064510",
    "GW190828_063405": "GW190828_063405",
    "GW190828_065509": "GW190828_065509",
    "GW190915_235702": "GW190915_235702",
    "GW190924_021846": "GW190924_021846",
    "GW191109_010717": "GW191109_010717",
    "GW191129_134029": "GW191129_134029",
    "GW191204_171526": "GW191204_171526",
    "GW191215_223052": "GW191215_223052",
    "GW191222_033537": "GW191222_033537",
    "GW191230_180458": "GW191230_180458",
    "GW200128_022011": "GW200128_022011",
    "GW200129_065458": "GW200129_065458",
    "GW200202_154313": "GW200202_154313",
    "GW200208_130117": "GW200208_130117",
    "GW200219_094415": "GW200219_094415",
    "GW200224_222234": "GW200224_222234",
    "GW200225_060421": "GW200225_060421",
    "GW200311_115853": "GW200311_115853",
    "GW200316_215756": "GW200316_215756",
}
