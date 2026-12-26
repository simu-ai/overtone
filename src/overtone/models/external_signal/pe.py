"""Published LVK parameter-estimation (PE) samples: the release, its files and their local cache (data/pe/).

The event -> PE file id mapping lives in the event registry (``overtone.data.PE_FILES``). Files are fetched once
from the release's Zenodo record and read with h5py; the samples of one (file, label) are cached in memory.

v1.2: GWTC-4.0 (O4a). A release can name several analysis labels in order of preference (``labels``; the first
one present in the file is used) and leave its waveform flags to the file (``waveform`` None: the analysis'
``meta_data/approximant_flags``, inserted into the LAL dict by name). Files downloaded from now on are **slimmed**
(:func:`slim`): only the chosen analysis' posterior samples, meta data and config are kept, as
``<file stem>.slim.h5``; a full file already on disk is still preferred."""
from __future__ import annotations

import functools
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Release:
    name: str
    zenodo: str              # Zenodo record id
    pattern: str             # file name, {id} = the PE file id (e.g. GW150914_095045)
    label: str               # analysis label inside the file (the first of ``labels`` present, if given)
    waveform: dict | None    # lalsimulation settings of the release's waveform generation (see waveform.LEGACY);
                             # None: read from the analysis' meta_data/approximant_flags
    labels: tuple = ()       # analysis labels in order of preference (empty: ``label`` only)

    def file(self, pe_id: str) -> str:
        return self.pattern.format(id=pe_id)

    def url(self, pe_id: str) -> str:
        return f"https://zenodo.org/records/{self.zenodo}/files/{self.file(pe_id)}?download=1"


#: GWTC-2.1 (Zenodo 6513631), cosmologically reweighted "mixed" files; the IMRPhenomXPHM analysis (bilby 1.0.4,
#: lalsimulation 2.4.0: PrecVersion 223, HM release 122019, FinalSpinMod 3)
GWTC2P1 = Release(name="GWTC-2.1", zenodo="6513631", pattern="IGWN-GWTC2p1-v2-{id}_PEDataRelease_mixed_cosmo.h5",
                  label="C01:IMRPhenomXPHM", waveform={"prec": 223, "hm": 122019, "fsm": 3})
#: GWTC-3 (Zenodo 8177023, v2 files), O3b: the same generator (bilby 1.0.4, analysis label C01:IMRPhenomXPHM) and
#: the lalsimulation defaults of the time, so the same legacy waveform settings
GWTC3 = Release(name="GWTC-3", zenodo="8177023", pattern="IGWN-GWTC3p0-v2-{id}_PEDataRelease_mixed_cosmo.h5",
                label="C01:IMRPhenomXPHM", waveform={"prec": 223, "hm": 122019, "fsm": 3})
#: GWTC-4.0 (Zenodo 17602505, the 2026-05 "rerun" files, version 38214bd95_724), O4a: bilby 2.x; the
#: IMRPhenomXPHM analyses only (lalsimulation can generate them; SEOBNRv5PHM / NRSur7dq4 / Mixed cannot be
#: reproduced here), SpinTaylor precession first; waveform flags from the file
GWTC4 = Release(name="GWTC-4.0", zenodo="17602505", pattern="IGWN-GWTC4p0-38214bd95_724-{id}-combined_PEDataRelease.hdf5",
                label="C00:IMRPhenomXPHM-SpinTaylor", waveform=None,
                labels=("C00:IMRPhenomXPHM-SpinTaylor", "C00:IMRPhenomXPHM"))
RELEASES = {GWTC2P1.name: GWTC2P1, GWTC3.name: GWTC3, GWTC4.name: GWTC4}

#: first GPS second of O3b: later events are in GWTC-3, earlier ones (O1, O2, O3a) in GWTC-2.1
O3B_START = 1256655618
#: first GPS second of O4a (2023-05-24): later events are in GWTC-4.0
O4A_START = 1368975618


def release_for(event: str) -> Release:
    """The PE release holding ``event``: GWTC-4.0 for O4a events, GWTC-3 for O3b, else GWTC-2.1 (by the registry's
    GPS time)."""
    from overtone.data import EVENTS
    gps = EVENTS[event]
    return GWTC4 if gps >= O4A_START else GWTC3 if gps >= O3B_START else GWTC2P1


def choose_label(keys, release: Release) -> str | None:
    """The release's preferred analysis label among ``keys`` (None: none of them)."""
    for lab in release.labels or (release.label,):
        if lab in keys:
            return lab
    return None


def pe_dir() -> Path:
    from overtone.data import DATA_DIR
    return DATA_DIR / "pe"


def pe_id(event: str) -> str | None:
    """The event's PE file id in the registry (None: no PE file)."""
    from overtone.data import PE_FILES
    return PE_FILES.get(event)


def slim_name(file: str) -> str:
    return file.rsplit(".", 1)[0] + ".slim.h5"


def slim(src: Path, dst: Path, release: Release) -> str:
    """Write ``dst`` holding only the preferred analysis of ``src`` (its posterior_samples, meta_data, config_file
    and approximant, as in the release file); returns the label. Raises KeyError if the file has none of the
    release's labels."""
    import h5py
    with h5py.File(src, "r") as f:
        lab = choose_label(list(f.keys()), release)
        if lab is None:
            raise KeyError(f"{src.name}: none of {release.labels or (release.label,)} in {sorted(f.keys())}")
        tmp = dst.with_suffix(".tmp")
        with h5py.File(tmp, "w") as g:
            grp = g.create_group(lab)
            for k in ("posterior_samples", "meta_data", "config_file", "approximant", "version"):
                if k in f[lab]:
                    f.copy(f[lab][k], grp, name=k)
            g.attrs["slimmed_from"] = src.name
    tmp.rename(dst)
    return lab


def path(event: str, release: Release = GWTC2P1, download: bool = True) -> Path:
    """Local path of the event's PE file: the full release file if on disk, else its slimmed copy, downloading and
    slimming it (:func:`slim`) on first use."""
    pid = pe_id(event)
    if pid is None:
        raise KeyError(f"no PE file registered for {event!r} (overtone.data.PE_FILES)")
    full = pe_dir() / release.file(pid)
    if full.exists():
        return full
    p = pe_dir() / slim_name(release.file(pid))
    if not p.exists():
        if not download:
            raise FileNotFoundError(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {full.name} ...")
        tmp = full.with_suffix(".part")
        urllib.request.urlretrieve(release.url(pid), tmp)
        try:
            slim(tmp, p, release)
        finally:
            tmp.unlink()
    return p


def _decode(v):
    v = v[()]
    v = v[0] if hasattr(v, "__len__") and not isinstance(v, (bytes, str)) else v
    return v.decode() if isinstance(v, bytes) else v


@functools.lru_cache(maxsize=4)
def _read(p: str, labels: tuple):
    import h5py
    with h5py.File(p, "r") as f:
        label = next(lab for lab in labels if lab in f)
        g = f[label]
        s = g["posterior_samples"][()]
        md = g["meta_data/meta_data"] if "meta_data/meta_data" in g else g["meta_data"]
        meta = {"f_ref": float(_decode(md["f_ref"])), "f_low": float(_decode(md["f_low"])),
                "approximant": _decode(md["approximant"]) if "approximant" in md else label.split(":")[-1],
                "label": label}
        if "f_start" in md:                 # the waveform's start frequency (GWTC-4.0: 13.33 Hz)
            meta["f_start"] = float(_decode(md["f_start"]))
        if "approximant_flags" in md:
            meta["flags"] = {k: int(_decode(v)) for k, v in md["approximant_flags"].items()}
        if "duration" in md:                # the analysis' segment length (its frequency resolution 1/duration)
            meta["duration"] = float(_decode(md["duration"]))
            cfg = g["config_file/config"] if "config_file/config" in g else {}
            post = cfg["post-trigger-duration"] if "post-trigger-duration" in cfg else None
            meta["post_trigger"] = float(_decode(post)) if post is not None else 2.0   # bilby_pipe's default
    return s, meta


def load(event: str, release: Release = GWTC2P1) -> tuple[np.ndarray, dict]:
    """(posterior samples as a structured array, metadata incl. f_ref, f_low, the label, the file's waveform flags
    if it has them, and the provenance)."""
    p = path(event, release)
    s, meta = _read(str(p), tuple(release.labels or (release.label,)))
    return s, {**meta, "release": release.name, "file": p.name, "event": event}


def pick(samples: np.ndarray, sample="maxL") -> tuple[int, np.ndarray]:
    """(index, row): ``"maxL"`` the largest log_likelihood (distance- and time-marginalised, so its distance is a
    conditional draw), or an integer index."""
    k = int(np.argmax(samples["log_likelihood"])) if sample == "maxL" else int(sample)
    return k, samples[k]
