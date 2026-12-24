"""python -m bmcrit.portclocks ARM [REGION ...]: lower edges and leaks of one arm, and the named regions' verdicts."""
import json, os, sys

from . import arms, measure
from .. import paths

if __name__ == '__main__':
    name, regions = sys.argv[1], sys.argv[2:]
    a = measure.Arm(name); d = paths.run_dir('port-clocks'); os.makedirs(d, exist_ok=True)
    out = dict(t0={'+'.join(r): a.lower_edge(r) for r in measure.SCREEN})
    try:
        thi = measure.stored(name, 'tau.json')
        out['leak_at_band_top'] = {str(e): float(a.leak([thi[str(e)]]).max()) for e in measure.EPS}
    except FileNotFoundError:
        leak = measure.stored(name, 'leak.json'); out['leak'] = dict(t=leak['t'], leak=a.leak_implicit(leak['t']))
    for r in regions:
        out[r] = a.region(r.split('+'))['rows']['CR2']
    print(json.dumps(out, indent=1))
    with open(os.path.join(d, name + '.json'), 'w') as f: json.dump(out, f, indent=1)
