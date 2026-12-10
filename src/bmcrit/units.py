"""Units: one criterion evaluation of one region of one model.

A unit is named FAMILY:ARM:REGION, with REGION's parts joined by '+'. The family and arm names are the ids the stored
outputs use (outputs/ID_MAP.md gives their meaning):

  redund:ARM:REGION     redundancy model, ARM in int|leak . single|decoupled|dup|asym|single2
  two:ARM:REGION        regulator with two self-records, ARM in both_reg, reg_rev
  loopv2:ARM:REGION     the regulator and its variants, ARM in design, err_lo, oracle, design_noisy, design_clear;
                        parts B, R, Y, Sg, I
  regfull:ARM:REGION    the regulator's regions that hold the disturbance (part D), ARM in design, err_lo, oracle
  ports:ARM:REGION      published-rule ports, ARM in bog, sh, rb, aif, hgf, pd, bog_yblind

run_unit() runs engine.evaluate once and returns the rows of both readings ('CR2', the criterion; 'CR', the earlier
reading through the larger leak). Stored inputs (stationary laws where the original run stored them, band tops, rule
kernels) are read from the outputs directory; every law propagation can be checkpointed under a directory so that a unit
cut short resumes where it stopped.

    python -m bmcrit.units UNIT OUTDIR
"""
import sys, os, json, time, hashlib, platform
import numpy as np

from . import engine as E
from .paths import outputs

FAMILIES = ('redund', 'two', 'loopv2', 'regfull', 'ports')


def jdump(obj, path):
    json.dump(obj, open(path + '.tmp', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else (None if o is None else float(o)))
    os.replace(path + '.tmp', path)


class Ckpt:
    def __init__(s, d): s.d = d; os.makedirs(d, exist_ok=True)

    def __call__(s, name, fn):
        f = os.path.join(s.d, name.replace('/', '_') + '.npy')
        if os.path.exists(f): return np.load(f)
        v = np.asarray(fn()); np.save(f + '.tmp.npy', v); os.replace(f + '.tmp.npy', f); return v


def no_ckpt(name, fn): return np.asarray(fn())


def thi_clean(d): return {k: v for k, v in d.items() if not str(k).startswith('resid') and v is not None}


# --------------------------------------------------------------------------------------------- family setups
def setup(fam, arm):
    """returns (C, LA, Q, G, lab, pi, thi, eps_list): the family's region module, the linear algebra, the chain, its
    label, the stored stationary law (None: computed), the band tops and the tolerance grid."""
    from . import linalg as LA
    if fam == 'redund':
        from .redundancy import run2, crit_r as C
        d = outputs('criterion', 'redundancy', 'run')
        Q, G, inf = run2.build(arm)
        pi = np.array(json.load(open(os.path.join(d, arm + '.steps', 'law.json')))['pi'])
        thi = json.load(open(os.path.join(d, arm + '.json')))['tau_hi']
        return C, LA, Q, G, inf['lab'], pi, thi_clean(thi), run2.EPS
    if fam == 'two':
        from .two_setters import loop2, crit2 as C
        d = outputs('self-record', 'two-setters')
        Q, G, inf = loop2.build(dict(loop2.ARMS[arm]))
        pi = np.load(os.path.join(d, 'run', arm + '.steps', 'inforce_pi.npy'))
        thi = json.load(open(os.path.join(d, 'selection', arm + '.steps', 'tau_hi.json')))['thi']
        return C, LA, Q, G, inf['lab'], pi, thi_clean(thi), [0.01, 0.05, 0.1]
    if fam in ('loopv2', 'regfull'):
        from .regulator import loop, crit as C
        inp = json.load(open(outputs('criterion', 'regulator', 'inputs.json')))
        spec = dict(loop.ARMS[arm])
        if spec['sig'] == 'oracle': spec['pu_table'] = inp['arms'][arm]['pu_table']
        Q, G, inf = loop.build(spec)
        return C, LA, Q, G, inf['lab'], None, thi_clean(inp['arms'][arm]['tau_hi']), list(loop.EPS)
    if fam == 'ports':
        from .regulator import loop, crit as C
        from .ports import rloop
        d = outputs('criterion', 'ports', 'run')
        rloop.OUTDIR['dir'] = d
        spec = dict(rloop.ARMS[arm]); spec['name'] = arm
        Q, G, inf = rloop.rbuild(spec)
        thi = json.load(open(os.path.join(d, arm + '.crit.json')))['tau_hi']
        return C, LA, Q, G, inf['lab'], None, thi_clean(thi), list(loop.EPS)
    raise ValueError(fam)


def run_unit(unit, ckpt_dir=None, log=print, chain=None):
    """unit 'FAMILY:ARM:REGION'. chain: an optional (C, LA, Q, G, lab, pi, thi, eps) from setup(), shared across
    units of one arm (the stationary law, when computed, is then computed once)."""
    fam, arm, reg = unit.split(':')
    name = unit.replace(':', '_'); t00 = time.time()
    ck = Ckpt(os.path.join(ckpt_dir, name)) if ckpt_dir else no_ckpt
    C, LA, Q, G, lab, pi, thi, eps = chain if chain is not None else setup(fam, arm)
    if pi is None: pi = ck('pi', lambda: LA.stationary(Q)[0])
    st = LA.starts_of(pi, lab); cache = {}

    def Kcl(ts):
        need = [t for t in ts if C.key(t) not in cache]
        if need:
            k = LA.keeps_krylov(Q, lab, st, need)
            for j, t in enumerate(need): cache[C.key(t)] = k[:, j]
        return np.array([cache[C.key(t)] for t in ts]).T
    res = E.evaluate(C, LA, Q, G, lab, pi, reg.split('+'), eps, thi, Kcl, log=log, cache=ck)
    res['unit'] = name; res['P_broken'] = float(pi[lab == 1].sum()); res['N'] = int(Q.shape[0])
    res['provenance'] = dict(python=platform.python_version(), numpy=np.__version__, sec=round(time.time() - t00))
    return res


def stationary_for(chain):
    """fill in a computed stationary law once for an arm's shared chain tuple"""
    C, LA, Q, G, lab, pi, thi, eps = chain
    if pi is None: pi = LA.stationary(Q)[0]
    return (C, LA, Q, G, lab, pi, thi, eps)


def main():
    unit, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    name = unit.replace(':', '_'); f = os.path.join(out, name + '.json')
    if os.path.exists(f): print('exists', f); return
    res = run_unit(unit, ckpt_dir=os.path.join(out, 'ckpt'))
    jdump(res, f); print('done', unit)


if __name__ == '__main__':
    main()
