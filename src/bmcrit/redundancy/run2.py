"""The criterion on every region of the redundancy model.
    python -m bmcrit.redundancy.run2 ARM OUTDIR   (ARM in ARMS, or 'all'). Checkpointed per region under OUTDIR/ARM.steps/."""
import sys, os, json, math, time, itertools
import numpy as np, scipy.linalg as la
from . import mr, crit_r as crit
from .. import linalg as LA

EPS = [0.01, 0.02, 0.05, 0.1]
WORLD = dict(q=0.2, a=0.1)
RULES = {'int': dict(K=0.15, kap=0.0), 'leak': dict(K=0.15, kap=0.05)}   # leak: leaky integral controllers
CFG = {'single': dict(n_ctrl=1), 'decoupled': dict(n_ctrl=2, push='one'), 'dup': dict(n_ctrl=2),
       'asym': dict(n_ctrl=2, k1=1.5, k2=0.5), 'single2': dict(n_ctrl=1, k1=2.0)}   # single2: descriptive
ARMS = [r + '.' + c for r in RULES for c in CFG]


def build(arm):
    r, c = arm.split('.'); P = dict(WORLD, **RULES[r])
    cf = dict(CFG[c]); k1 = cf.pop('k1', 1.0); k2 = cf.pop('k2', 1.0)
    return mr.build(P, rule='leak' if r == 'leak' else 'int', K1=k1 * P['K'], K2=k2 * P['K'], **cf)


def regions_of(arm):
    others = ['D', 'U1'] + (['U2'] if CFG[arm.split('.')[1]]['n_ctrl'] == 2 else [])
    return [['X'] + list(c) for k in range(len(others) + 1) for c in itertools.combinations(others, k)]


class Steps:
    def __init__(s, out, arm): s.d = os.path.join(out, arm + '.steps'); os.makedirs(s.d, exist_ok=True)

    def get(s, name, fn):
        f = os.path.join(s.d, name + '.json')
        if os.path.exists(f): return json.load(open(f))
        v = fn(); json.dump(v, open(f + '.tmp', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else (None if o is None else float(o)))
        os.replace(f + '.tmp', f); return json.load(open(f))


def slow_mode(Rg, G, pi, lab):
    """descriptive: for the value setting t0, the second slowest mode of the killed projected chain and its
    QSD-weighted correlation with the controllers' sum, difference and gain-weighted split"""
    M, piS, labS = Rg.projected(); out = {}
    piSx = np.bincount(Rg.iS, weights=pi, minlength=Rg.nS)
    feat = {nm: np.bincount(Rg.iS, weights=pi * G[k], minlength=Rg.nS) / np.maximum(piSx, 1e-300)
            for nm, k in (('x', 0), ('d', 1), ('u1', 2), ('u2', 3))}
    feat['u1+u2'] = feat['u1'] + feat['u2']; feat['u1-u2'] = feat['u1'] - feat['u2']
    for a in (0, 1):
        A = np.nonzero(labS == a)[0]
        if len(A) < 3: out[str(a)] = dict(n=len(A)); continue
        K = M[np.ix_(A, A)].copy(); o_ = M[A].sum(1); np.fill_diagonal(K, 0); np.fill_diagonal(K, -o_)
        w, VL, VR = la.eig(K, left=True, right=True); o = np.argsort(-w.real); w, VL, VR = w[o], VL[:, o], VR[:, o]
        qsd = np.abs(VL[:, 0].real); qsd /= qsd.sum(); v2 = VR[:, 1].real; v2 = v2 - qsd @ v2
        v2 /= math.sqrt(max(qsd @ (v2 * v2), 1e-300)); cor = {}
        for nm, fv in feat.items():
            g = fv[A] - qsd @ fv[A]; sd = math.sqrt(max(qsd @ (g * g), 0))
            cor[nm] = float(qsd @ (g * v2) / sd) if sd > 1e-9 else None
        out[str(a)] = dict(n=len(A), l1=float(-w[0].real), l2=float(-w[1].real), t_mix=float(1 / (w[0].real - w[1].real)),
                           corr_with_mode2=cor)
    return out


def run(arm, out):
    S = Steps(out, arm); logf = open(os.path.join(out, arm + '.log'), 'a')

    def log(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    Q, G, inf = build(arm); lab = inf['lab']
    law = S.get('law', lambda: (lambda pc: dict(pi=pc[0], chk=pc[1]))(LA.stationary(Q, check=True)))
    pi = np.array(law['pi']); st = LA.starts_of(pi, lab)
    log(arm, 'N', inf['N'], 'P_broken', float(pi[lab == 1].sum()), 'chk', law['chk'])
    th = S.get('tau_hi', lambda: dict(zip(['thi', 'curve'], crit.tau_hi(Q, lab, st, EPS, tmax=20000.0))))['thi']
    log('tau_hi', th); cache = {}

    def Dcl(ts):
        need = [t for t in ts if crit.key(t) not in cache]
        if need:
            for t, d in zip(need, LA.closures(Q, lab, st, need)[0]): cache[crit.key(t)] = float(d)
        return np.array([cache[crit.key(t)] for t in ts])
    regs = {}
    for parts in regions_of(arm):
        nm = '+'.join(parts)

        def f():
            rows, info = crit.evaluate(Q, G, lab, pi, parts, EPS, th, Dcl, log=log)
            info = {k: v for k, v in info.items() if k != 'closures'}
            Rg = crit.Region(Q, G, lab, pi, parts)
            info['slow_mode'] = slow_mode(Rg, G, pi, lab)
            # descriptive: every split's interaction gap on the candidate spans (interaction reads the minimum on the band)
            if len(parts) > 1:
                per = {}
                for e in EPS:
                    t = th.get(str(e))
                    if t is None or t < info['edge']['t_mix'] or info['edge']['mass_pi_min'] <= e: continue
                    g0 = crit.span_grid(t, info['edge']['t_mix'], e); dq = Dcl(g0)
                    per[str(e)] = dict(spans=g0, split={nmc: (dq - LA.closures(Qc, lab, Rg.starts, g0)[0]).tolist()
                                                        for nmc, Qc in Rg.cut_laws().items()})
                info['per_split_on_candidates'] = per
            return dict(rows=rows, info=info)
        regs[nm] = S.get('region_' + nm, f)
        log('region', nm, [(r['eps'], r.get('why')) for r in regs[nm]['rows']])
    sel = {}
    for e in EPS:
        adm = [p for p in regions_of(arm) if [r for r in regs['+'.join(p)]['rows'] if r['eps'] == e][0].get('admitted')]
        sel[str(e)] = ['+'.join(p) for p in adm if not any(set(q) < set(p) for q in adm)]
    res = dict(arm=arm, N=inf['N'], P=inf['P'], P_broken=float(pi[lab == 1].sum()), law_check=law['chk'], tau_hi=th,
               regions=regs, selected=sel)
    json.dump(res, open(os.path.join(out, arm + '.json'), 'w'), indent=1, default=float)
    log('selected', sel); log('done', arm)


if __name__ == '__main__':
    arms = ARMS if sys.argv[1] == 'all' else [sys.argv[1]]
    os.makedirs(sys.argv[2], exist_ok=True)
    for a in arms: run(a, sys.argv[2])
