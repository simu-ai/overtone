"""Insert the stage-1 'ok' events into overtone.data (EVENTS, _H1_FILES, PE_FILES) and pipeline.PUBLISHED."""
import json, re
B = "/private/tmp/claude-501/s/888114121113/scratchpad/batch2/"
S = json.load(open(B + "dl/stage1.json"))
ok = {k: v for k, v in S.items() if v["status"] == "ok"}
for k, v in ok.items():
    assert v["files"]["L1"] == v["files"]["H1"].replace("/H-H1_", "/L-L1_"), k
R = "/Users/thijs/Projects/overtone/src/overtone/"
d = open(R + "data.py").read()
c = "    # batch2 2026-12-26 (GWTC-2.1/3 confident BBH at network SNR 8-10, GWTC-4.0 O4a BBH with an XPHM PE analysis)\n"
ev = c + "".join(f'    "{k}": {v["gps"]},\n' for k, v in ok.items())
fi = c + "".join(f'    "{k}": "{v["files"]["H1"]}",\n' for k, v in ok.items())
pf = c + "".join(f'    "{k}": "{v["pe_id"]}",\n' for k, v in ok.items())
def ins(s, anchor, text):
    i = s.index(anchor)
    j = s.index("\n}\n", i)
    return s[:j + 1] + text + s[j + 1:]
d = ins(d, "EVENTS = {", ev)
d = ins(d, "_H1_FILES = {", fi)
d = ins(d, "PE_FILES = {", pf)
d = d.replace("O1-O3a; GWTC-3, Zenodo 8177023, for O3b; pe.release_for picks it from the GPS time)",
              "O1-O3a; GWTC-3, Zenodo 8177023, for O3b; GWTC-4.0, Zenodo 17602505, for O4a; pe.release_for picks it from\n#: the GPS time)")
open(R + "data.py", "w").write(d)
p = open(R + "pipeline.py").read()
pub = c + "".join(f'    "{k}": dict(m1={v["m1"]}, m2={v["m2"]}, z={v["z"]}, snr={v["snr"]}, chi_eff={v["chi_eff"]}),\n'
                  for k, v in ok.items())
p = ins(p, "PUBLISHED = {", pub)
open(R + "pipeline.py", "w").write(p)
print(len(ok))
