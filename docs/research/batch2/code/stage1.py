"""Stage 1 of the batch2 selection (event API level): writes dl/stage1.json, every candidate with a status.

Rules (batch 1's, SNR threshold lowered to 8): BBH (m2_source >= 3 Msun; known BNS/NSBH out), both H1 and L1
4 kHz 4096 s hdf5 files, network SNR >= 8, a PE file with an IMRPhenomXPHM analysis lalsimulation can generate,
detector-frame chirp mass in 4-150 Msun. Stage 2 (pecheck.py) reads each PE file: detectors analysed, glitch
subtraction."""
import json
B = "/private/tmp/claude-501/s/888114121113/scratchpad/batch2/"
OLD = "/private/tmp/claude-501/s/888114121113/scratchpad/batch/dl/"
d = json.load(open(B + "dl/candidates.json"))
z = {}
for r, pat in (("6513631", "GWTC-2.1"), ("8177023", "GWTC-3")):
    for f in json.load(open(OLD + f"zen_{r}.json"))["files"]:
        if f["key"].endswith("mixed_cosmo.h5"):
            pid = f["key"].split("-v2-")[1].split("_PEData")[0]
            z[pid] = dict(record=r, key=f["key"], size=f["size"], release=pat)
for f in json.load(open(B + "dl/zen_17602505.json"))["files"]:
    if f["key"].endswith("combined_PEDataRelease.hdf5"):
        pid = f["key"].split("_724-")[1].split("-combined")[0]
        z[pid] = dict(record="17602505", key=f["key"], size=f["size"], release="GWTC-4.0")
NONBBH = {"GW190425", "GW190814", "GW190917_114630", "GW191219_163120", "GW200115_042309", "GW200210_092254"}
out = {}
for k, v in d.items():
    st = "ok"
    m1, m2, zz = v["m1"], v["m2"], v["z"]
    mc_det = ((m1 * m2) ** 0.6 / (m1 + m2) ** 0.2 * (1 + zz)) if (m1 and m2 and zz is not None) else None
    pid = k if k in z else next((p for p in z if p.split("_")[0] == k), None)
    if k in NONBBH or (m2 is not None and m2 < 3):
        st = "skipped: not BBH (m2 %.1f)" % (m2 or -1)
    elif not ("H1" in v["files"] and "L1" in v["files"]):
        st = "skipped: detectors " + "+".join(sorted(v["files"]))
    elif (v["snr"] or 0) < 8:
        st = "skipped: network SNR %.1f < 8" % (v["snr"] or 0)
    elif pid is None:
        st = "skipped: no PE file in the release"
    elif v["cat"] == "GWTC-4.0" and not any("IMRPhenomXPHM" in p["wf"] and ":" in p["wf"] and "Spin" in p["wf"]
                                            or p["wf"] == "C00:IMRPhenomXPHM" for p in v["pe"].values()):
        st = "skipped: no IMRPhenomXPHM analysis (" + ",".join(sorted({p["wf"] for p in v["pe"].values()})) + ")"
    elif mc_det is None or not 4 <= mc_det <= 150:
        st = f"skipped: chirp mass {mc_det}"
    out[k] = {**v, "status": st, "pe_id": pid, "pe_file": z.get(pid, {}).get("key"),
              "pe_size": z.get(pid, {}).get("size"), "release": z.get(pid, {}).get("release"),
              "mc_det": mc_det}
json.dump(out, open(B + "dl/stage1.json", "w"), indent=1)
import collections
print(collections.Counter(v["status"].split(" (")[0].split(" m2")[0] if not v["status"].startswith("skipped: det") else "skipped: detectors" for v in out.values()))
ok = [v for v in out.values() if v["status"] == "ok"]
print(len(ok), "ok;", round(sum(v["pe_size"] for v in ok) / 1e9, 1), "GB of PE to download")
for k, v in out.items():
    if v["status"] != "ok":
        print(k, v["cat"], v["snr"], v["status"])
