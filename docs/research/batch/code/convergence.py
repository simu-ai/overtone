"""Per event: last-pass relative template change per component/ifo (from the states pickles), worst offenders."""
import glob, json, pickle, sys
rows = {}
for p in sorted(glob.glob('/Users/thijs/Projects/overtone/data/runs/*-lvk_states.pkl')):
    e = p.rsplit('/', 1)[1].split('-lvk')[0]
    b = pickle.load(open(p, 'rb'))
    last = b['history'][-1].changes
    worst = sorted(((v, c, i) for c, d in last.items() for i, v in d.items()), reverse=True)[:2]
    rows[e] = {"passes": len(b['history']), "converged": b['converged'],
               "worst": [(c, i, round(v, 5)) for v, c, i in worst]}
    print(e, len(b['history']), b['converged'], rows[e]['worst'])
json.dump(rows, open('/private/tmp/claude-501/s/888114121113/scratchpad/batch/convergence.json', 'w'), indent=1)
