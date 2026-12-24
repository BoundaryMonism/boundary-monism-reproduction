"""Per-value leaks of {B, R, Y, Sigma, Sigma2} with two copies of the self-record: the chain and each law that cuts one
setter off, at the band's lower edge and at the band tops of eps = 0.05 and 0.1.

    python -m bmcrit.two_setters.cut_leaks     writes outputs/self-record/two-setters/cut_leaks.json"""
import time
from .. import units, linalg as LA
from ..paths import outputs
import json

REGION = ['B', 'R', 'Y', 'Sg', 'Sg2']
SPLITS = {'Sg2': 'B+R+Y+Sg|Sg2', 'Sg': 'B+R+Y+Sg2|Sg'}      # the setter cut off: the split


def main():
    t0 = time.time()
    C, LA_, Q, G, lab, pi, thi, eps = units.setup('two', 'both_reg')
    rows = {r['eps']: r for r in json.load(open(outputs('self-record', 'two-setters', 'units',
                                                        'two_both_reg_%s.json' % '+'.join(REGION))))['rows']['CR2']}
    spans = [rows[0.05]['band'][0], rows[0.05]['band'][1], rows[0.1]['band'][1]]
    Rg = C.Region(Q, G, lab, pi, REGION); cuts = Rg.cut_laws()
    out = dict(region=REGION, spans=spans)

    def leaks(M, name):
        out[name] = (1 - LA.keeps_krylov(M, lab, Rg.starts, spans)).tolist()     # [value][span]
        units.jdump(out, outputs('self-record', 'two-setters', 'cut_leaks.json'))
        print(name, out[name], round(time.time() - t0), flush=True)
    leaks(Q, 'chain')
    for off, split in SPLITS.items():
        leaks(cuts[split], 'cut_' + off)


if __name__ == '__main__':
    main()
