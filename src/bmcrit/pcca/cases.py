"""The chains of Section 9's statement. On the slowly tilted ball (tilt switching at rate 1e-6, strength 0.3) the
two-group split is compared with the well label and the tilt, and the criterion is run on the split as a label. On the
two slaving chains the split is compared with the follower's sign and the driver's sign."""
import contextlib, json, os
from scipy.sparse.csgraph import connected_components

from .split import split, overlap
from ..clauses import evaluate as CL, rows as CR
from ..dense import holders as H
from ..spins import engine as E
from ..textbook import engine as tb
from .. import paths

TILT = (1e-6, 0.3)          # switching rate and strength of the tilt
SLAVING = ['S1', 'S2']


@contextlib.contextmanager
def slow_drive():
    """Settings the slowly tilted ball needs. Its band tops lie beyond the engines' default time ceiling, and on some
    of its drives the long-run law from eigenvalues is not a number; an irreducible drive has one stationary law, taken
    here by elimination."""
    old = (tb.TMAX, E.TMAX, E.tb.TMAX, E.C.stat_limit)

    def stat_limit(M, p0):
        if M.shape[0] > 1 and connected_components(M > 0, directed=True, connection='strong')[0] == 1:
            return tb.gth(M)
        return old[3](M, p0)
    tb.TMAX = E.TMAX = E.tb.TMAX = 1e9; E.C.stat_limit = stat_limit
    try: yield
    finally: tb.TMAX, E.TMAX, E.tb.TMAX, E.C.stat_limit = old


def tilt(criterion=True):
    B = H.case_tilt(*TILT)
    g, rate = split(B['Q'])
    pi = tb.gth(B['Q'])                                    # by elimination: the two rates differ by seven decades
    out = dict(rate=rate, well=overlap(g, B['lab'], pi), tilt=overlap(g, B['c']['t'], pi))
    if not criterion: return out
    atoms = ['x', 't']
    ch = dict(name='tilted ball', atoms=atoms, sizes={a: B['sizes'][a] for a in atoms}, N=B['N'], Q=B['Q'],
              c=B['c'], pi=pi, states=None, params={})
    E._CURVES.clear()
    with slow_drive():
        cells = CR._spins(ch, {a: [a] for a in atoms}, 't', 't', B['c']['t'], CR.GRID)
    out['failing'] = {e: {r: CL.failing(v) for r, v in c.items()} for e, c in cells.items()}
    out['selected'] = {e: CL.select({tuple(r.split('+')): v for r, v in c.items()}) for e, c in cells.items()}
    return out


def slaving(name):
    f = tb.build_case(name + 'F'); d = tb.build_case(name + 'D')
    g, rate = split(f['Q'])
    return dict(rate=rate, follower=overlap(g, f['lab'], f['pi']), driver=overlap(g, d['lab'], f['pi']))


def run(criterion=True, names=SLAVING):
    out = {name: slaving(name) for name in names}
    out['tilt'] = tilt(criterion)
    return out


def stored():
    return json.load(open(paths.outputs('criterion', 'pcca', 'splits.json')))


if __name__ == '__main__':
    d = run(); out = paths.run_dir('pcca'); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'splits.json'), 'w') as fh: json.dump(d, fh, indent=1)
    print(json.dumps(d, indent=1))
