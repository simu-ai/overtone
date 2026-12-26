"""Stage 2 of the batch2 selection: from each PE file's provenance (pecheck.py) decide the analysed detectors and
glitch subtraction; write docs/research/batch2/selection.json (every candidate with its status) and the raw-path
queue of the new events (<scratch>/batch2/queue_new.txt).

Glitch-subtracted LVK input, any of: an O3 channel with the gating / BayesWave subtraction suffix (T1700406 or
P1800169, as in batch 1); an O4a channel other than GDS-CALIB_STRAIN_CLEAN_AR; a data/frame path or frame type
naming a glitch, gate or subtraction product (other than the standard SUB60HZ cleaning)."""
import json
import re

B = "/private/tmp/claude-501/s/888114121113/scratchpad/batch2/"
S1 = json.load(open(B + "dl/stage1.json"))
PV = json.load(open(B + "dl/pe_provenance.json"))
OUT = "/Users/thijs/Projects/overtone/docs/research/batch2/selection.json"
GLITCH = re.compile(r"T1700406|P1800169|glitch|gate|gating|deglitch|bayeswave|_BW|subtract", re.I)


def judge(name, v):
    if name not in PV:
        return "pending: PE provenance not read"
    p = PV[name]
    if "error" in p:
        return "failed: PE file " + p["error"][:80]
    f = p["fields"]
    det = " ".join(str(x) for k, x in f.items() if k.endswith(("detectors", "IFOs", "ifos")))
    if det and not ("H1" in det and "L1" in det):
        return f"skipped: PE analysis detectors {det}"
    strs = " ".join(str(x) for k, x in f.items() if "psd" not in k.lower())
    txt = strs.replace("SUB60HZ", "")
    if GLITCH.search(txt):
        return "skipped: glitch-subtracted data in the LVK analysis (" + GLITCH.search(txt).group(0) + ")"
    if v["release"] == "GWTC-4.0":
        ch = [str(x) for k, x in f.items() if k.endswith(("channel-dict", "channel_dict"))]
        chans = set(re.findall(r"[HL]1:([A-Za-z0-9_\-]+)", " ".join(ch)))
        if chans - {"GDS-CALIB_STRAIN_CLEAN_AR"}:
            return f"skipped: non-standard O4a channel {sorted(chans)}"
    if not f:
        return "ok (no config in the PE file: provenance not checked)"
    return "ok"


def main():
    sel = {}
    for k, v in S1.items():
        st = v["status"] if v["status"] != "ok" else judge(k, v)
        sel[k] = {kk: v[kk] for kk in ("gps", "snr", "cat", "m1", "m2", "z", "chi_eff", "mc_det", "files", "pe_id",
                                       "pe_file", "release")} | {"status": st,
                                                                 "pe_label": PV.get(k, {}).get("label")}
    json.dump(sel, open(OUT, "w"), indent=1)
    ok = [k for k, v in sel.items() if v["status"].startswith("ok")]
    open(B + "queue_new.txt", "w").write("\n".join(sorted(ok, key=lambda e: sel[e]["gps"])) + "\n")
    import collections
    print(collections.Counter(v["status"].split(" (")[0].split(" [")[0] for v in sel.values()))
    for k, v in sel.items():
        if not v["status"].startswith(("ok", "skipped: network", "skipped: no PE")):
            print(k, v["status"])


if __name__ == "__main__":
    main()
