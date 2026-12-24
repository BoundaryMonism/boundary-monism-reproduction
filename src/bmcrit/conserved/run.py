"""The computed cases of the criterion paper's Appendix F: the direct statement at d = 0 (weights w* from the
breaking) and the criterion at d -> 0, with the engine cross-check and the breaking rates.

    python -m bmcrit.conserved.run OUTDIR"""
import itertools, json, os, sys
import numpy as np

from .criterion import evaluate, direct, slow_weights, longrun
from .crosscheck import crosscheck
from .residual import residuals, asymmetric
from . import models

EPS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4]
DS = [1e-1, 1e-2, 1e-3, 1e-4]
CASES = dict(interlock=models.interlock, follower=models.follower,
             guard_neutral=lambda d: models.guard(d, 1.0), guard_shielded=lambda d: models.guard(d, 0.05),
             stuck_door=models.stuck_door)
FILES = {'results_interlock_follower_guard_neutral_guard_shielded.json':
         ['interlock', 'follower', 'guard_neutral', 'guard_shielded'],
         'results_stuck_door.json': ['stuck_door']}


def regions(ch):
    others = [a for a in range(len(ch.sizes)) if a != ch.core]
    return [[ch.core] + list(c) for k in range(len(others) + 1) for c in itertools.combinations(others, k)]


def select(adm):
    """adm: dict frozenset(region) -> bool; selected = admitted with no admitted strict subset"""
    return sorted(['+'.join(sorted(r)) for r, ok in adm.items() if ok and not any(o and s < r for s, o in adm.items())])


def run(name, mk, out):
    ch0 = mk(0.0); res = dict(name=name)
    w, kap = slow_weights(ch0, mk(1e-6), 1e-6); res['w_star'] = w; res['kappa'] = kap
    print('==', name, 'w* =', np.round(w, 4), 'kappa =', np.round(kap, 4)); sys.stdout.flush()
    regs = regions(ch0); nm = lambda S: '+'.join(ch0.names[a] for a in S)
    res['direct'] = {}
    for S in regs:
        res['direct'][nm(S)] = direct(ch0, S, EPS, w)
    res['direct_selected'] = {str(e): select({frozenset(nm(S).split('+')): r['admitted']
                                              for S in regs for r in res['direct'][nm(S)] if r['eps'] == e}) for e in EPS}
    for S in regs:
        print('  direct', nm(S), [(r['eps'], r['why']) for r in res['direct'][nm(S)]])
    res['leaky'] = {}
    for d in DS:
        ch = mk(d); pi = longrun(ch.Q, np.ones(ch.N) / ch.N)
        res['leaky'][str(d)] = dict(mass=[float(pi[ch.lab == a].sum()) for a in (0, 1)], rows={})
        for S in regs:
            rows = evaluate(ch, S, EPS, pi=pi)
            res['leaky'][str(d)]['rows'][nm(S)] = rows
            print('  d=%g' % d, nm(S), [(r['eps'], r['why']) for r in rows]); sys.stdout.flush()
        res['leaky'][str(d)]['selected'] = {str(e): select({frozenset(nm(S).split('+')): r['admitted']
                                                           for S in regs for r in res['leaky'][str(d)]['rows'][nm(S)] if r['eps'] == e}) for e in EPS}
    out[name] = res


def dump(obj, *path):
    with open(os.path.join(*path), 'w') as f:
        json.dump(obj, f, indent=1, default=float)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1: raise SystemExit('usage: python -m bmcrit.conserved.run OUTDIR')
    outdir = argv[0]; os.makedirs(outdir, exist_ok=True)
    for fname, names in FILES.items():
        out = {}
        for nm in names: run(nm, CASES[nm], out)
        dump(out, outdir, fname)
    dump(crosscheck(), outdir, 'crosscheck.json')
    dump(dict(asymmetric=asymmetric(), residual=residuals()), outdir, 'asymmetric_residual.json')


if __name__ == '__main__':
    main()
