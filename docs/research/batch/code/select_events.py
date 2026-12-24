import json
d = json.load(open('dl/candidates.json'))
z = {}
for r, pat in (("6513631", "IGWN-GWTC2p1-v2-{}_PEDataRelease_mixed_cosmo.h5"), ("8177023", "IGWN-GWTC3p0-v2-{}_PEDataRelease_mixed_cosmo.h5")):
    for f in json.load(open(f'dl/zen_{r}.json'))['files']:
        if f['key'].endswith('mixed_cosmo.h5'):
            pid = f['key'].split('-v2-')[1].split('_PEData')[0]
            z[pid] = dict(record=r, key=f['key'], size=f['size'])
registered = {"GW150914", "GW151226", "GW170104", "GW170814", "GW190521"}
low = {"GW190803_022701", "GW190929_012149", "GW190930_133541", "GW191105_143521", "GW191127_050227", "GW200209_085452"}
sel = {}
for k, v in d.items():
    if not ('H1' in v['files'] and 'L1' in v['files']) or k in registered or k in low:
        continue
    pid = [p for p in z if p.startswith(k + '_') or p == k or (('_' in k) and p == k)]
    pid = [p for p in z if p == k] or [p for p in z if p.split('_')[0] == k]
    assert len(pid) == 1, (k, pid)
    sel[k] = {**v, 'pe': pid[0], **z[pid[0]]}
print(len(sel), round(sum(s['size'] for s in sel.values()) / 1e9, 2), 'GB')
json.dump(sel, open('dl/selected.json', 'w'), indent=1)
for k, s in sel.items(): print(k, s['pe'], s['record'], round(s['size']/1e6))
