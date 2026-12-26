"""Fetch event JSONs (GWOSC event API) for GWTC-4.0 events and GWTC-2.1/3-confident events not handled before;
write dl/candidates.json with GPS, SNR, masses, chi_eff, final mass, 4 kHz 4096 s hdf5 urls and PE urls."""
import json, time, urllib.request
B = "/private/tmp/claude-501/s/888114121113/scratchpad/batch2/"


def get(u):
    u = u if u.endswith('/') else u + '/'
    for k in range(5):
        try:
            return json.load(urllib.request.urlopen(u, timeout=60))
        except Exception as e:
            print('retry', u, e)
            time.sleep(5)
    raise RuntimeError(u)


d = json.load(open(B + 'dl/allevents.json'))['events']
prev = json.load(open('/Users/thijs/Projects/overtone/docs/research/batch/selection.json'))
best = {}
for v in d.values():
    c = v['catalog.shortName']
    if c == 'GWTC-4.0' or (c in ('GWTC-2.1-confident', 'GWTC-3-confident') and v['commonName'] not in prev):
        key = v['commonName']
        if key not in best or v['version'] > best[key]['version']:
            best[key] = v
out = {}
for v in sorted(best.values(), key=lambda v: v['GPS']):
    j = get(v['jsonurl'])
    ev = list(j['events'].values())[0]
    files = {s['detector']: s['url'] for s in ev['strain']
             if s['duration'] == 4096 and s['sampling_rate'] == 4096 and s['format'] == 'hdf5'}
    pes = {k: dict(wf=p['waveform_family'], url=p['data_url'], pref=p['is_preferred'], date=p['date_added'])
           for k, p in ev['parameters'].items() if p['pipeline_type'] == 'pe'}
    out[v['commonName']] = dict(gps=v['GPS'], snr=v['network_matched_filter_snr'], cat=v['catalog.shortName'],
                                version=v['version'], m1=v['mass_1_source'], m2=v['mass_2_source'], z=v['redshift'],
                                chi_eff=v['chi_eff'], mf=v.get('final_mass_source'), mc=v.get('chirp_mass_source'),
                                p_astro=v.get('p_astro'), files=files, pe=pes)
    print(v['commonName'], v['catalog.shortName'], v['network_matched_filter_snr'], sorted(files), len(pes), flush=True)
json.dump(out, open(B + 'dl/candidates.json', 'w'), indent=1)
