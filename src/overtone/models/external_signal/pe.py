"""Published LVK parameter-estimation (PE) samples: the release, its files and their local cache (data/pe/).

The event -> PE file id mapping lives in the event registry (``overtone.data.PE_FILES``). Files are fetched once
from the release's Zenodo record and read with h5py; the samples of one (file, label) are cached in memory."""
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
    label: str               # analysis label inside the file
    waveform: dict           # lalsimulation settings of the release's waveform generation (see waveform.LEGACY)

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
RELEASES = {GWTC2P1.name: GWTC2P1, GWTC3.name: GWTC3}

#: first GPS second of O3b: later events are in GWTC-3, earlier ones (O1, O2, O3a) in GWTC-2.1
O3B_START = 1256655618


def release_for(event: str) -> Release:
    """The PE release holding ``event``: GWTC-3 for O3b events, else GWTC-2.1 (by the registry's GPS time)."""
    from overtone.data import EVENTS
    return GWTC3 if EVENTS[event] >= O3B_START else GWTC2P1


def pe_dir() -> Path:
    from overtone.data import DATA_DIR
    return DATA_DIR / "pe"


def pe_id(event: str) -> str | None:
    """The event's PE file id in the registry (None: no PE file)."""
    from overtone.data import PE_FILES
    return PE_FILES.get(event)


def path(event: str, release: Release = GWTC2P1, download: bool = True) -> Path:
    """Local path of the event's PE file, downloading it on first use."""
    pid = pe_id(event)
    if pid is None:
        raise KeyError(f"no PE file registered for {event!r} (overtone.data.PE_FILES)")
    p = pe_dir() / release.file(pid)
    if not p.exists():
        if not download:
            raise FileNotFoundError(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {p.name} ...")
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(release.url(pid), tmp)
        tmp.rename(p)
    return p


@functools.lru_cache(maxsize=4)
def _read(p: str, label: str):
    import h5py
    with h5py.File(p, "r") as f:
        g = f[label]
        s = g["posterior_samples"][()]
        md = g["meta_data/meta_data"]
        meta = {"f_ref": float(md["f_ref"][()][0]), "f_low": float(md["f_low"][()][0]),
                "approximant": md["approximant"][()][0].decode() if "approximant" in md else label.split(":")[-1]}
    return s, meta


def load(event: str, release: Release = GWTC2P1) -> tuple[np.ndarray, dict]:
    """(posterior samples as a structured array, metadata incl. f_ref, f_low and the provenance)."""
    p = path(event, release)
    s, meta = _read(str(p), release.label)
    return s, {**meta, "release": release.name, "file": p.name, "label": release.label, "event": event}


def pick(samples: np.ndarray, sample="maxL") -> tuple[int, np.ndarray]:
    """(index, row): ``"maxL"`` the largest log_likelihood (distance- and time-marginalised, so its distance is a
    conditional draw), or an integer index."""
    k = int(np.argmax(samples["log_likelihood"])) if sample == "maxL" else int(sample)
    return k, samples[k]
