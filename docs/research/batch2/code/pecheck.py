"""Stage 2: download + slim each stage-1 event's PE file (overtone pe.path) and read its provenance: detectors
analysed, channels / frame types / data_dict (glitch-subtracted data), waveform flags. Writes dl/pe_provenance.json.

uv run python pecheck.py [EVENT ...]"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
import h5py

from overtone.models.external_signal import pe

B = "/private/tmp/claude-501/s/888114121113/scratchpad/batch2/"
S = json.load(open(B + "dl/stage1.json"))
names = sys.argv[1:] or [k for k, v in S.items() if v["status"] == "ok"]
try:
    out = json.load(open(B + "dl/pe_provenance.json"))
except FileNotFoundError:
    out = {}


def s_(v):
    v = v[()]
    if hasattr(v, "__len__") and not isinstance(v, (bytes, str)):
        v = v[0] if len(v) == 1 else [x.decode() if isinstance(x, bytes) else str(x) for x in v]
    return v.decode() if isinstance(v, bytes) else (v if isinstance(v, list) else str(v))


for name in names:
    if name in out and "error" not in out[name]:
        continue
    try:
        rel = pe.release_for(name)
        p = pe.path(name, rel)
        info = {"file": p.name, "release": rel.name}
        with h5py.File(p, "r") as f:
            lab = pe.choose_label(list(f.keys()), rel)
            g = f[lab]
            info["label"] = lab
            info["n"] = int(g["posterior_samples"].shape[0])
            found = {}

            def walk(n, o):
                if isinstance(o, h5py.Dataset) and any(t in n.lower() for t in (
                        "channel", "data-dict", "data_dict", "frame_type", "detectors", "ifos", "glitch",
                        "subtract", "minimum-frequency", "minimum_frequency", "approximant_flags", "psd_dict",
                        "psd-dict")):
                    try:
                        found[n] = s_(o)
                    except Exception as e:
                        found[n] = repr(e)
            g.visititems(walk)
            info["fields"] = found
        out[name] = info
        print(name, lab, info["n"], flush=True)
    except Exception as e:
        out[name] = {"error": repr(e)}
        print(name, "ERROR", repr(e), flush=True)
    json.dump(out, open(B + "dl/pe_provenance.json", "w"), indent=1)
