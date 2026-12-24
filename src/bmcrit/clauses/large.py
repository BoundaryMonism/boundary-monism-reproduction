"""The toggle switch's and the regulator's rows. A clause is computed only while it can still decide a selection: cheap
clauses first, each law at the band's top before its other spans, and no region that strictly holds a region already
admitted under the same removal. Every leak is cached in the run folder, so a stopped run resumes. These rows take
hours together:  python -m bmcrit.clauses.run TG-R1-LU"""
import os, json, math, time, itertools
import numpy as np

from . import evaluate as CL
from ..paths import run_dir

LOG = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
kf = lambda t: '%.10e' % t


class Store:
    def __init__(s, row):
        os.makedirs(run_dir('clauses'), exist_ok=True); s.fn = os.path.join(run_dir('clauses'), row + '.leaks.json'); s.d = json.load(open(s.fn)) if os.path.exists(s.fn) else {}
    def get(s, name, ts, fn):
        m = s.d.setdefault(name, {}); need = sorted({kf(t): t for t in ts if kf(t) not in m}.values())
        if need:
            t0 = time.time(); L = np.asarray(fn(need))
            for i, t in enumerate(need): m[kf(t)] = [float(x) for x in L[:, i]]
            s.save(); LOG('  law', name, len(need), 'spans', round(time.time() - t0), 's')
        return np.array([m[kf(t)] for t in ts]).T
    def val(s, name, fn):
        if name not in s.d: s.d[name] = fn(); s.save()
        return s.d[name]
    def save(s):
        json.dump(s.d, open(s.fn + '.t', 'w'), default=float); os.replace(s.fn + '.t', s.fn)


class Lazy:
    """one region. P supplies: static(reg) -> t0, Dk; held(reg) -> Pe, mass_r; tv(reg, F); env(reg); splits(reg); law(reg, key, ts)"""
    def __init__(s, P, reg): s.P, s.reg, s.n = P, reg, '+'.join(reg)
    def D(s, key, ts): return -np.log(np.maximum(s.P.leak(s.reg, key, ts), 1e-300))
    def static(s): return s.P.S.val('static|' + s.n, lambda: s.P.static(s.reg))
    def BE(s, e): return s.P.thi[e] >= s.static()['t0']
    def FL(s, e): d = s.static()['Dk']; return d is not None and d == d and d > math.log(2) + 1e-9
    def ND(s, e): return s.P.mass_pi > e
    def CT(s, e): h = s.P.S.val('held|' + s.n, lambda: s.P.held(s.reg)); return not (min(h['mass_r']) > e and h['Pe'] <= e)
    def g(s, e): return CL.spans(s.P.thi[e], s.static()['t0'], e)
    def tops(s): return [s.P.thi[e] for e in s.P.eps]
    def _or(s, e, ts):
        s.D('r', s.tops()); s.D('cl', s.tops())
        return (s.D('cl', ts) - s.D('r', ts)).max(0)
    def OR(s, e):
        tol = math.log1p(e)
        if s._or(e, [s.P.thi[e]])[0] > tol: return False
        return bool(s._or(e, list(s.g(e))).max() <= tol)
    def TV(s, F): return s.P.S.val('tv|%s|%s' % (s.n, '+'.join(F)), lambda: s.P.tv(s.reg, F))
    def place(s, e):
        """placements holding at the top; stops at the first one"""
        t = [s.P.thi[e]]; T = s.tops(); tol = math.log1p(e); E = s.P.env(s.reg); Dr = lambda: s.D('r', t).min(0)[0]; s.D('r', T)
        order = [()] + ([E] if E else []) + [F for k in range(1, len(E)) for F in itertools.combinations(E, k)]
        for F in order:
            if s.TV(F) <= e:                                                       # (b): the plateau holds at the top itself
                if not F: return 'b', F
                s.D(('F', F) if F == E else ('frz', F), T)
                if abs(s.D(('F', F) if F == E else ('frz', F), t).min(0)[0] - Dr()) <= tol: return 'b', F
            s.D(('F', F), T)
            if abs(s.D(('F', F), t).min(0)[0] - Dr()) <= tol:
                if 0 < len(F) < len(E):
                    s.D(('frz', F), T)
                    if abs(s.D(('frz', F), t).min(0)[0] - Dr()) > tol: continue
                return 'a', F
        return None
    def PL(s, e): return s.place(e) is not None
    def _in(s, ts):
        return min(((s.D('cl', ts) - s.D(('cut', c), ts)).max(0).min(), c) for c in s.P.splits(s.reg))[0]
    def INtop(s, e): return len(s.reg) == 1 or bool(s._in([s.P.thi[e]]) >= math.log1p(e))
    def INfull(s, e): return len(s.reg) == 1 or (s.INtop(e) and bool(s._in(list(s.g(e))) >= math.log1p(e)))
    def tau_lo(s, e):
        """lower end of the band, for interaction (all placements)"""
        E = s.P.env(s.reg); g = s.g(e); tol = math.log1p(e); Dr = s.D('r', list(g)).min(0); best = None
        plat = np.abs((Dr - Dr[-1]) - (math.log(s.P.thi[e]) - np.log(g))) <= tol
        for F in [()] + ([E] if E else []) + [F for k in range(1, len(E)) for F in itertools.combinations(E, k)]:
            part = 0 < len(F) < len(E); t = [s.P.thi[e]]
            gt = abs(s.D(('F', F), t).min(0)[0] - Dr[-1]) <= tol; tv = s.TV(F) <= e
            if not (gt or tv): continue
            if part and abs(s.D(('frz', F), t).min(0)[0] - Dr[-1]) > tol: continue
            a = np.abs(s.D(('F', F), list(g)).min(0) - Dr) <= tol
            z = (np.abs(s.D(('frz', F), list(g)).min(0) - Dr) <= tol) if part else (a if F else np.ones(len(g), bool))
            for o in (a & z, plat & z if tv else None):
                i = CL.lead(o) if o is not None else None
                if i is not None: best = i if best is None else min(best, i)
            if best == 0: break
        return best
    def IN(s, e):
        if len(s.reg) == 1: return True
        if not s.INtop(e): return False
        if s.INfull(e): return True
        i = s.tau_lo(e); return i is not None and bool(s._in(list(s.g(e)[i:])) >= math.log1p(e))


ORDER = ['ND', 'BE', 'FL', 'OR', 'INtop', 'PL', 'IN', 'CT']


def admitted(L, e, rem, why):
    drop = {'BAND': ['BE', 'PL'], 'PLtop': ['PL'], 'SEL': []}.get(rem, [rem])
    for c in ORDER:
        if c in drop or (c == 'INtop' and 'IN' in drop): continue
        f = c
        if c == 'IN' and rem in ('PL', 'BAND'): f = 'INfull'
        if c == 'IN' and rem == 'PLtop': f = 'INtop'
        if not getattr(L, f)(e): why[c.replace('INtop', 'IN')] = why.get(c.replace('INtop', 'IN'), 0) + 1; L.last = c.replace('INtop', 'IN'); return False
    L.last = 'admitted'; return True


def run(row, P, regions, removals, eps_be=None):
    LZ = {r: Lazy(P, r) for r in regions}; out = {}
    for rem in removals:
        out[rem] = {}
        for e in P.eps:
            sel = []; fails = {}
            for r in sorted(regions, key=len):
                if rem != 'SEL' and any(set(q) < set(r) for q in sel): continue
                if admitted(LZ[r], e, rem if rem != 'full' else None, {}): sel.append(r)
                fails['+'.join(r)] = LZ[r].last
            out[rem][str(e)] = dict(selected=sorted(sorted(r) for r in sel), first_fail=fails)
            LOG(row, rem, e, out[rem][str(e)]['selected'])
        json.dump(out, open(os.path.join(run_dir('clauses'), row + '.lazy.json'), 'w'), indent=1)
    return out


# ---------------------------------------------------------------- toggle
class Toggle:
    eps = [0.01, 0.02, 0.05, 0.1, 0.2]
    def __init__(s, R, lab, row):
        from ..toggle import chain as CH, laws as EN, prop2 as P2
        s.CH, s.EN, s.P2 = CH, EN, P2; s.S = Store(row); s.cs = CH.build(CH.params(R)); s.pi, _ = CH.stationary(s.cs['Q'])
        s.lab = CH.labels(s.cs)[lab]; s.name = lab; s.R = {}; s.mass_pi = float(min(s.pi[s.lab == a].sum() for a in (0, 1)))
        s.sts = [np.where(s.lab == a, s.pi, 0) / s.pi[s.lab == a].sum() for a in (0, 1)]; s.nas = [(s.lab != a).astype(float) for a in (0, 1)]
        s.thi = {float(k): v for k, v in s.S.val('thi', s.tau).items()}; LOG(row, 'thi', s.thi, 'mass', s.mass_pi)
    def at(s, blocks, ts):
        if len(ts) <= 8: return s.P2.pb_law(blocks, ts)['L']
        from scipy.interpolate import CubicSpline
        pa = s.P2.pa_law(blocks, ts[0] / 1.25, ts[-1] * 1.25)
        return np.exp([CubicSpline(np.log(pa['ts']), np.log(np.maximum(pa['L'][a], 1e-300)))(np.log(ts)) for a in (0, 1)])
    def tau(s):
        f = lambda x: math.log(s.at([(s.cs['Q'], s.sts, s.nas)], [math.exp(x)]).max()); xs = np.log(10.0) * np.arange(-6, 6.01, 0.5); ys = []
        for x in xs:
            ys.append(f(x)); LOG('  D_cl', math.exp(x), ys[-1])
            if ys[-1] > math.log(0.25): break
        from scipy.optimize import brentq
        out = {}
        for e in s.eps:
            i = next(j for j, y in enumerate(ys) if y > math.log(e)); out[str(e)] = math.exp(brentq(lambda x: f(x) - math.log(e), xs[i - 1], xs[i], xtol=1e-9))
        return out
    def reg(s, r):
        if r not in s.R: s.R[r] = s.EN.Region(s.cs, s.pi, s.lab, r)
        return s.R[r]
    def env(s, r): return tuple(a for a in s.CH.ATOMS if a not in r)
    def static(s, r):
        R = s.reg(r); q = R.qsd(); return dict(t0=q['t_mix'] if q['t_mix'] > 0 else q['t_min'], Dk=R.window()['D_k'])
    def held(s, r): R = s.reg(r); pe, m = R.pe(R.pir); return dict(Pe=pe, mass_r=m)
    def tv(s, r, F): return s.reg(r).tv(F) if s.env(r) else 0.0
    def splits(s, r): return ['|'.join([','.join(a), ','.join(b)]) for a, b in s.reg(r).splits(s.CH.parts_of(s.name))]
    def leak(s, r, key, ts):
        E = s.env(r)
        if key == 'cl' or (not E and key[0] != 'cut'): return s.S.get('cl', ts, lambda n: s.at([(s.cs['Q'], s.sts, s.nas)], n))
        R = s.reg(r); nm = '%s|%s' % ('+'.join(r), key if key == 'r' else key[0] + ':' + ('+'.join(key[1]) if key[0] != 'cut' else key[1]))
        def f(n):
            if key == 'r': b = R.full_blocks(R.Qr)
            elif key[0] == 'F': b = R.flaw_blocks(key[1])
            elif key[0] == 'frz': b = R.frozen_only_blocks(key[1])
            else: a, c = key[1].split('|'); b = R.full_blocks(R.cut_law(a.split(','), c.split(',')))
            return s.at(b, n)
        return s.S.get(nm, ts, f)


# ---------------------------------------------------------------- regulator
class Regulator:
    eps = [0.01, 0.05, 0.1]
    def __init__(s, arm, row):
        from ..regulator import loop, crit
        from .. import linalg as LA, kry
        s.C, s.LA, s.kry = crit, LA, kry; s.S = Store(row); spec = dict(loop.ARMS[arm])
        if spec['sig'] == 'oracle': spec['pu_table'] = s.S.val('pu', lambda: loop.oracle_table(log=LOG))
        s.Q, s.G, inf = loop.build(spec); s.lab = inf['lab']; s.pi, _ = LA.stationary(s.Q); s.R = {}; s.pir = {}
        s.mass_pi = float(min(s.pi[s.lab == a].sum() for a in (0, 1))); s.sts = LA.starts_of(s.pi, s.lab)
        s.thi = {float(k): v for k, v in s.S.val('thi', lambda: {k: v for k, v in crit.tau_hi(s.Q, s.lab, s.sts, s.eps)[0].items() if not k.startswith('resid')}).items()}
        LOG(row, 'thi', s.thi, 'mass', s.mass_pi)
    def reg(s, r):
        if r not in s.R: s.R[r] = s.C.Region(s.Q, s.G, s.lab, s.pi, list(r))
        return s.R[r]
    def env(s, r): return tuple(s.C.NAME[a] for a in s.reg(r).Eat)
    def static(s, r): d = s.reg(r).edge(); return dict(t0=d['t_mix'], Dk=d['D_k'])
    def _pr(s, r):
        if r not in s.pir: R = s.reg(r); s.pir[r] = (s.LA.stationary(R.replaced())[0], R.parents())
        return s.pir[r]
    def held(s, r): p, par = s._pr(r); a, b = s.reg(r).held(p, par); return dict(Pe=a, mass_r=[b, b], par=par)
    def tv(s, r, F): p, par = s._pr(r); return s.reg(r).tv_gate(p, par, [s.C.PART[a] for a in F])
    def splits(s, r):
        o = [a for a in r if a != 'B']; return ['+'.join(('B',) + x) + '|' + '+'.join(a for a in o if a not in x) for k in range(len(o)) for x in itertools.combinations(o, k)]
    def prop(s, Q, ts):
        A = Q.T.tocsr(); return np.array([[v[s.lab != a].sum() for v in s.kry.propagate(A, s.sts[a], ts, m=40, tol=1e-11)] for a in (0, 1)])
    def leak(s, r, key, ts):
        if key == 'cl': return s.S.get('cl', ts, lambda n: s.prop(s.Q, n))
        R = s.reg(r); nm = '%s|%s' % ('+'.join(r), key if key == 'r' else key[0] + ':' + ('+'.join(key[1]) if key[0] != 'cut' else key[1]))
        def f(n):
            if key == 'r': return s.prop(R.replaced(), n)
            if key[0] == 'F': d = R.F_law_closures([s.C.PART[a] for a in key[1]], n); return np.stack([np.exp(-d)] * 2)   # larger leak; placement reads only that
            if key[0] == 'frz': return s.prop(R.frozen_only([s.C.PART[a] for a in key[1]]), n)
            if not hasattr(R, '_cuts'): R._cuts = R.cut_laws()
            k = next(k for k in R._cuts if {frozenset(x.split('+')) for x in k.split('|')} == {frozenset(x.split('+')) for x in key[1].split('|')})
            return s.prop(R._cuts[k], n)
        return s.S.get(nm, ts, f)


def subsets(core, others): return [(core,) + c for k in range(len(others) + 1) for c in itertools.combinations(others, k)]


def lazy_row(row, store_row=None):
    """Compute a toggle or regulator row. Returns {file name stem: {removal: {eps: selected, first failing clause}}}."""
    kind, a, *b = row.split('-')
    if kind == 'TG':
        P = Toggle(a, b[0], row); c = {'LU': 'U', 'LO': 'OU'}[b[0]]
        regs = [tuple(x for x in P.CH.ATOMS if x in r) for r in subsets(c, [x for x in P.CH.ATOMS if x != c])]
        return {row: run(row, P, regs, ['full', 'SEL', 'ND', 'FL', 'CT', 'BE', 'IN', 'PL', 'PLtop', 'OR', 'BAND'])}
    P = Regulator({'design': 'design', 'err': 'err_lo', 'oracle': 'oracle'}[a], row)
    no_ic = subsets('B', ['R', 'Y', 'Sg', 'D']); allr = subsets('B', ['R', 'Y', 'Sg', 'D', 'I', 'C'])
    # regions holding I or C have an empty band at every eps (criterion paper, Appendix E.3): they enter only when
    # the band edge is removed
    return {row: run(row, P, no_ic, ['full', 'ND', 'FL', 'CT', 'PL', 'PLtop', 'OR']), row + '-BE': run(row + '-BE', P, allr, ['BE', 'BAND'])}
