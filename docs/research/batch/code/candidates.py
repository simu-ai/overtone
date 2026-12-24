import json, urllib.request, sys, time
def get(u):
    for k in range(5):
        try: return json.load(urllib.request.urlopen(u, timeout=60))
        except Exception as e: print('retry', e); time.sleep(5)
    raise RuntimeError(u)
d = json.load(open(sys.argv[1]))['events']
skip = {"GW170817", "GW190425", "GW200115_042309", "GW190814", "GW191219_163120", "GW200210_092254", "GW190917_114630"}
out = {}
for v in sorted(d.values(), key=lambda v: v['GPS']):
    if v['catalog.shortName'] not in ('GWTC-2.1-confident', 'GWTC-3-confident'): continue
    snr = v['network_matched_filter_snr'] or 0
    if snr < 9.2 or v['commonName'] in skip: continue
    j = get(v['jsonurl'])
    ev = list(j['events'].values())[0]
    files = {}
    for s in ev['strain']:
        if s['duration'] == 4096 and s['sampling_rate'] == 4096 and s['format'] == 'hdf5':
            files[s['detector']] = s['url']
    out[v['commonName']] = dict(gps=v['GPS'], snr=snr, cat=v['catalog.shortName'], m1=v['mass_1_source'], m2=v['mass_2_source'],
                                z=v['redshift'], chi_eff=v['chi_eff'], files=files)
    print(v['commonName'], snr, sorted(files), flush=True)
json.dump(out, open('candidates.json', 'w'), indent=1)
