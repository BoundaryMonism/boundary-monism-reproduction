"""Units: one criterion evaluation of one region of one model.

A unit is named FAMILY:ARM:REGION, with REGION's parts joined by '+'. The family and arm names are the ids the stored
outputs use (outputs/ID_MAP.md gives their meaning):

  redund:ARM:REGION     redundancy model, ARM in int|leak . single|decoupled|dup|asym|single2
  two:ARM:REGION        regulator with two self-records, ARM in both_reg, reg_rev
  loopv2:ARM:REGION     the regulator and its variants, ARM in design, err_lo, oracle, design_noisy, design_clear;
                        parts B, R, Y, Sg, I
  regfull:ARM:REGION    the regulator's regions that hold the disturbance (part D), ARM in design, err_lo, oracle
  ports:ARM:REGION      published-rule ports, ARM in bog, sh, rb, aif, hgf, pd, bog_yblind
  toy:WHICH:REGION      the minimal subject model (WHICH = toy) and its variant (WHICH = variant): own return and
                        interaction re-decided under both readings from per-value keeps on the stored candidate spans
  bb:SETTING:LABEL      two objects in a bowl: the same re-decision for every region of LABEL with a stored band

run_unit() runs engine.evaluate once and returns the rows of both readings ('CR2', the criterion; 'CR', the earlier
reading through the larger leak). Stored inputs (stationary laws where the original run stored them, band tops, rule
kernels) are read from the outputs directory; every law propagation can be checkpointed under a directory so that a unit
cut short resumes where it stopped.

    python -m bmcrit.units UNIT OUTDIR
"""
import sys, os, json, math, time, itertools, hashlib, platform
import numpy as np

from . import engine as E
from .paths import outputs

FAMILIES = ('redund', 'two', 'loopv2', 'regfull', 'ports', 'toy', 'bb')
FULL = ('redund', 'two', 'loopv2', 'regfull', 'ports')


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
        # band tops: the region-set run's inputs; the regulator run's selection for the one-regime worlds
        thi = inp['arms'][arm]['tau_hi'] if fam == 'regfull' or arm in inp['arms'] else \
            json.load(open(outputs('self-record', 'regulator', 'run', arm + '.crit.json')))['tau_hi']
        return C, LA, Q, G, inf['lab'], None, thi_clean(thi), list(loop.EPS)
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


# --------------------------------------------------------------------------------------------- re-decision units
def redecide(kq, kr, cuts, grids, bands, eps):
    """own return on Gamma0 and interaction on the stored band, both readings, from per-value keeps."""
    out = {}
    for r in E.RULES:
        out[r] = {}
        for e in eps:
            g = grids.get(str(e))
            if not g: continue
            tol = math.log(1 + e)
            d = E.loss(r, kq[str(e)], kr[str(e)]); row = dict(dlaw=[float(d.min()), float(d.max())], own_return=bool(d.max() <= tol))
            b = bands.get(str(e))
            if b and cuts:
                jb = [i for i, t in enumerate(g) if t >= b[0] * (1 - 1e-12)]
                dd = np.min([E.loss(r, kq[str(e)][:, jb], c[str(e)][:, jb]) for c in cuts.values()], axis=0)
                row.update(delta=[float(dd.min()), float(dd.max())], interaction=bool(dd.min() >= tol))
            out[r][str(e)] = row
    return out


TOY = {'toy': dict(design='design.json', pi='pi_toy.npy', eps=[0.01, 0.02, 0.05, 0.1, 0.2]),
       'variant': dict(design='design_variant.json', pi='pi_variant.npy', eps=[0.01, 0.02, 0.05])}


def run_toy(which, reg, ckpt_dir=None, name=None):
    """The minimal subject model or its variant: per-value keeps of the actual law, the replaced law and every cut
    law on the stored candidate spans; own return and interaction re-decided under both readings on the stored band."""
    from .subject_toy import model as toy, regions as TR
    from . import kry
    t00 = time.time(); ck = Ckpt(os.path.join(ckpt_dir, name)) if ckpt_dir else no_ckpt
    CFG = TOY[which]; here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'subject_toy')
    P = dict(toy.BASE, **json.load(open(os.path.join(here, CFG['design'])))); Q, G, ex = toy.build(P, 'track'); N = Q.shape[0]
    pi = np.load(outputs('criterion', 'subject-toy', 'inputs', CFG['pi'])); lab = toy.label(P, G)
    starts = [np.where(lab == a, pi, 0) / pi[lab == a].sum() for a in (0, 1)]; cw = (starts[0] + starts[1]) / 2
    ATOM_OF = {'B': 'X', 'R': 'R', 'Sg': 'S', 'I': 'I', 'D': 'D', 'C': 'C'}
    region = reg.split('+'); rn = '_'.join(region); sout = outputs('criterion', 'subject-toy', 'run_' + which)
    th = json.load(open(os.path.join(sout, 'thi.json')))['tau_hi']; ed = json.load(open(os.path.join(sout, 'edge_%s.json' % rn)))
    rows = json.load(open(os.path.join(sout, 'eval_%s.json' % rn)))
    grids = {}
    for e in CFG['eps']:
        t = th.get(str(e))
        if t is None or ed['mass_pi_min'] <= e or t < ed['edge']: continue
        n = int(math.floor(math.log(t / ed['edge']) / math.log(1 + e))) if t > ed['edge'] else 0
        grids[str(e)] = sorted(set(list(np.geomspace(ed['edge'], t, 400)) + [t])) if n + 1 > 400 else sorted(set([t / (1 + e) ** i for i in range(n + 1)] + [ed['edge']]))
    U = sorted(set(t for g in grids.values() for t in g))

    def keeps(Qm):
        A = Qm.T.tocsr(); out_ = []
        for a in (0, 1):
            vs = kry.propagate(A, starts[a], U, m=40, tol=1e-11); out_.append([float(v[lab == a].sum()) for v in vs])
        return np.array(out_)
    Sat = [ATOM_OF[p] for p in region]; Eat = [a for a in TR.ATOMS if a not in Sat]
    iS, nS = TR.sub_index(P, G, Sat); iE, nE = TR.sub_index(P, G, Eat)
    cS = np.bincount(iS, weights=cw, minlength=nS); cS /= cS.sum()
    Kq = ck('K_Q', lambda: keeps(Q))
    Kr = ck('K_Qr', lambda: keeps(TR.averaged_law(Q, iE, nE, iS, nS, cS, lambda r, c: iS[r] == iS[c])))
    cuts = {}
    for kk in range(1, len(region)):
        for P1 in itertools.combinations(region, kk):
            if 'B' not in P1: continue
            P2 = [p for p in region if p not in P1]; a1 = [ATOM_OF[p] for p in P1]; a2 = [ATOM_OF[p] for p in P2]
            i1, n1 = TR.sub_index(P, G, a1); i2, n2 = TR.sub_index(P, G, a2)
            rest = [a for a in TR.ATOMS if a not in a1 + a2]
            ir, nr = TR.sub_index(P, G, rest) if rest else (np.zeros(N, np.int64), 1)
            p1 = np.bincount(i1, weights=pi, minlength=n1); p2 = np.bincount(i2, weights=pi, minlength=n2)
            nm = '+'.join(P1) + '|' + '+'.join(P2)

            def law(i1=i1, i2=i2, ir=ir, n1=n1, n2=n2, nr=nr, p1=p1, p2=p2):
                Qc = TR.averaged_law(Q, i1 * nr + ir, n1 * nr, i2, n2, p2, lambda r, c: (i1[r] != i1[c]))
                return TR.averaged_law(Qc, i2 * nr + ir, n2 * nr, i1, n1, p1, lambda r, c: (i2[r] != i2[c]))
            cuts[nm] = ck('K_cut_' + nm.replace('|', '__'), lambda law=law: keeps(law()))
    ix = lambda g: [U.index(t) for t in g]
    kq = {e: Kq[:, ix(g)] for e, g in grids.items()}; kr = {e: Kr[:, ix(g)] for e, g in grids.items()}
    kc = {nm: {e: c[:, ix(g)] for e, g in grids.items()} for nm, c in cuts.items()}
    bands = {str(r['eps']): r.get('band') for r in rows}
    dec = redecide(kq, kr, kc, grids, bands, CFG['eps'])
    reg_ = {}
    for r in rows:
        e = str(r['eps'])
        if e in dec['CR']:
            x = dec['CR'][e]; reg_[e] = dict(dlaw_stored=r.get('dlaw'), dlaw_CR=x['dlaw'], delta_stored=r.get('delta'), delta_CR=x.get('delta'))
    return dict(unit=name, decisions=dec, stored_rows=[{k: v for k, v in r.items() if k not in ('top_gaps', 'tau_lo_by', 'delta_at')} for r in rows],
                regression_CR_vs_stored=reg_, mass=[float(pi[lab == a].sum()) for a in (0, 1)],
                provenance=dict(sec=round(time.time() - t00)))


def run_bb(setting, label, ckpt_dir=None, name=None):
    """Two objects in a bowl: per-value keeps (uniformization, the two-object criterion's propagator) of the actual,
    replaced and cut laws on the stored times of every region with a stored band; re-decided under both readings."""
    from .two_objects import criterion as BB
    from .npztree import load_tree
    t00 = time.time(); ck = Ckpt(os.path.join(ckpt_dir, name)) if ckpt_dir else no_ckpt
    d = outputs('criterion', 'two-objects')
    X = BB.Ctx(setting, label)
    stat = json.load(open(os.path.join(d, '%s_%s.json' % (setting, label))))
    curves = load_tree(os.path.join(d, '%s_%s.npz' % (setting, label)))
    ev = json.load(open(os.path.join(d, 'eval_%s_%s.json' % (setting, label))))
    res = {}
    for rn, st in stat['regions'].items():
        rows = [ev['grid'][e]['eval'][rn] for e in sorted(ev['grid'], key=float) if rn in ev['grid'][e]['eval']]
        if not any(r.get('band') for r in rows): continue
        tl = list(curves[rn]['t']); parts = st['parts']; R = BB.build_region(X, parts)
        keeps = lambda Qm: BB.keeps_from(BB.unif(Qm, X.V0, tl), X.lab).T
        Kq = ck(rn + '.K_Q', lambda: keeps(X.Q)); Kr = ck(rn + '.K_Qr', lambda: keeps(R['Qr']))
        cuts = {k: ck(rn + '.K_cut_' + k.replace('|', '__'), lambda Qc=Qc: keeps(Qc)) for k, Qc in BB.cut_laws(X, R, parts).items()}
        grids = {}; bands = {}
        for r in rows:
            e = r['eps']
            if r.get('band') is None and r.get('dlaw') is None: continue
            th = stat['tau_hi'].get(str(e)); t0 = st['edge']
            if th is None or not (th >= t0): continue
            grids[str(e)] = BB.span_grid(th, t0, e); bands[str(e)] = r.get('band')
        ix = lambda g: [int(np.argmin(np.abs(np.array(tl) - t))) for t in g]
        kq = {e: Kq[:, ix(g)] for e, g in grids.items()}; kr = {e: Kr[:, ix(g)] for e, g in grids.items()}
        kc = {nm: {e: c[:, ix(g)] for e, g in grids.items()} for nm, c in cuts.items()}
        res[rn] = dict(decisions=redecide(kq, kr, kc, grids, bands, [float(e) for e in grids]),
                       stored=[{k: r.get(k) for k in ('eps', 'why', 'admitted', 'dlaw', 'delta', 'band')} for r in rows])
    return dict(unit=name, regions=res, provenance=dict(sec=round(time.time() - t00)))


def stationary_for(chain):
    """fill in a computed stationary law once for an arm's shared chain tuple"""
    C, LA, Q, G, lab, pi, thi, eps = chain
    if pi is None: pi = LA.stationary(Q)[0]
    return (C, LA, Q, G, lab, pi, thi, eps)


def main():
    unit, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    name = unit.replace(':', '_'); f = os.path.join(out, name + '.json')
    if os.path.exists(f): print('exists', f); return
    fam, a, b = unit.split(':')
    ck = os.path.join(out, 'ckpt')
    if fam in FULL: res = run_unit(unit, ckpt_dir=ck)
    elif fam == 'toy': res = run_toy(a, b, ckpt_dir=ck, name=name)
    elif fam == 'bb': res = run_bb(a, b, ckpt_dir=ck, name=name)
    else: raise ValueError(unit)
    jdump(res, f); print('done', unit)


if __name__ == '__main__':
    main()
