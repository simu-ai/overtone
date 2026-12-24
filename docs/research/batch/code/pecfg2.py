import h5py, glob, json
out = {}
for p in sorted(glob.glob('/Users/thijs/Projects/overtone/data/pe/*.h5')):
    e = p.split('-v2-')[1].split('_PEData')[0]
    with h5py.File(p, 'r') as f:
        g = f['C01:IMRPhenomXPHM']
        found = {}
        def walk(n, o):
            if isinstance(o, h5py.Dataset) and any(s in n for s in ('channel', 'data-dict', 'data_dict', 'minimum-frequency', 'minimum_frequency', 'flow')):
                v = o[()]
                found[n] = (v[0] if hasattr(v, '__len__') else v)
                found[n] = found[n].decode() if isinstance(found[n], bytes) else str(found[n])
        g['config_file'].visititems(walk)
        sampler = 'lalinference' if 'lalinference' in g['config_file'] else 'bilby'
        ch = ' '.join(v for k, v in found.items() if 'channel' in k and 'state' not in k)
        deg = any(s in ch for s in ('T1700406', 'P1800169'))
        fl = ' '.join(v for k, v in found.items() if 'freq' in k or 'flow' in k)
        out[e] = dict(sampler=sampler, deglitched=deg, channels=ch, fmin=fl, n=len(g['posterior_samples']))
        print(f"{e:16s} {sampler:12s} deglitch={deg!s:5s} n={out[e]['n']:6d} fmin={fl[:60]}")
json.dump(out, open('/private/tmp/claude-501/s/888114121113/scratchpad/batch/pe_provenance.json', 'w'), indent=1)
