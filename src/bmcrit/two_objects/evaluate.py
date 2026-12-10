"""The clauses per eps from criterion.py's curves (the dense criterion's rules plus interaction, the floor and
non-degeneracy), selection per eps, admission intervals on [0.005, 0.499), and the accuracy check (uniformization
against Krylov).

    run_case('M_well')                       one setting and label, from stored curves (outputs/criterion/two-objects)
    python -m bmcrit.two_objects.evaluate    every stored case"""
import sys, os, json, math, glob
import numpy as np
from scipy.interpolate import CubicSpline
from ..paths import outputs
from ..npztree import load_tree

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
OUT = outputs('criterion', 'two-objects')
PARTS = ['Bp', 'X', 'Wp', 'T']


def span_grid(thi, t0, eps, cap=400):
    n = int(math.floor(math.log(thi / t0) / math.log(1 + eps))) if thi > t0 else 0
    if n + 1 > cap:
        return sorted(set(list(np.geomspace(t0, thi, cap)) + [thi]))
    return sorted(set([thi / (1 + eps) ** i for i in range(n + 1)] + [t0]))


class Case:
    def __init__(self, name):
        self.name = name
        self.st = json.load(open(os.path.join(OUT, name + '.json')))
        self.cv = load_tree(os.path.join(OUT, name + '.npz'))
        T, D = self.cv['T_cl'], self.cv['D_cl']
        self.T, self.D = T, D
        self.cs = CubicSpline(np.log(T), D)
        self.sp = {}
        self.exact = {}
        for rn, c in self.cv.items():
            if rn in ('T_cl', 'D_cl') or not len(c.get('t', [])): continue
            self.exact[rn] = {round(math.log(t), 10): i for i, t in enumerate(c['t'])}

    def thi(self, e):
        if e in self.st['tau_hi'] or str(e) in self.st['tau_hi']:
            return float(self.st['tau_hi'].get(str(e), self.st['tau_hi'].get(e)))
        tgt = math.log(1 / e); T, D = self.T, self.D
        i = next((j for j in range(len(T)) if D[j] < tgt), None)
        if i is None or i == 0: return float('nan')
        a, b = math.log(T[i - 1]), math.log(T[i])
        for _ in range(80):
            m = (a + b) / 2
            if self.cs(m) >= tgt: a = m
            else: b = m
        return math.exp(a)

    def Dv(self, rn, law, ts):
        c = self.cv[rn]; ex = self.exact[rn]
        idx = [ex.get(round(math.log(t), 10)) for t in ts]
        if all(i is not None for i in idx):
            return np.array([c[law][i] for i in idx])
        k = (rn, law)
        if k not in self.sp:
            self.sp[k] = CubicSpline(np.log(c['t']), c[law])
        return self.sp[k](np.log(ts))

    def evaluate(self, rn, eps):
        r = self.st['regions'][rn]; t0 = r['edge']; tol = math.log(1 + eps)
        thi = self.thi(eps)
        out = dict(region=rn, eps=eps, tau_hi=thi, edge=t0, P_e=r['P_e'], TV0=r['TV']['-'], parents=r['parents'],
                   D_k=r['floor']['D_k'], band=None, margins={})
        nondeg = min(self.st['mass_pi']) > eps
        if not nondeg:
            out.update(admitted=False, why=['degenerate']); return out
        if not (math.isfinite(thi) and thi >= t0):
            out.update(admitted=False, why=['tau_hi < t0']); return out
        g0 = np.array(span_grid(thi, t0, eps))
        dr = self.Dv(rn, 'r', g0); dcl = self.Dv(rn, 'cl', g0)
        dl0 = dcl - dr
        out['dlaw'] = [float(dl0.min()), float(dl0.max())]
        R4p = bool(dl0.max() <= tol); out['margins']['own_return'] = float(tol - dl0.max())
        lg = np.log(g0)
        plateau = np.abs((dr - dr[-1]) - (math.log(thi) - lg)) <= tol
        env = r['env']; Fs = [l[2:] for l in r['laws'] if l.startswith('F:')]
        Fl = {F: ([] if F == '-' else F.split('+')) for F in Fs}
        Efull = '+'.join(env) if env else '-'
        frz_ok = {'-': np.ones(len(g0), bool)}
        gaps = {}
        for F, at in Fl.items():
            gaps[F] = self.Dv(rn, 'F:' + F, g0) - dr
            if 0 < len(at) < len(env):
                frz_ok[F] = np.abs(self.Dv(rn, 'frz:' + F, g0) - dr) <= tol
        frz_ok[Efull] = np.abs(gaps[Efull]) <= tol
        cands = {}
        for F, at in Fl.items():
            ok = np.abs(gaps[F]) <= tol
            if 0 < len(at) < len(env): ok &= frz_ok[F]
            cands[('a', F)] = ok
            if r['TV'][F] <= eps:
                cands[('b', F)] = plateau & frz_ok.get(F, np.ones(len(g0), bool))
        npar = lambda F: len([a for a in Fl[F] if a in r['parents']])
        best = None; per = {}
        for k, ok in cands.items():
            if not ok[-1]: continue
            i = len(g0) - 1
            while i > 0 and ok[i - 1]: i -= 1
            per[k[0] + ':' + k[1]] = float(g0[i])
            rank = (g0[i], npar(k[1]), 0 if k[0] == 'b' else 1, len(Fl[k[1]]))
            if best is None or rank < best[0]: best = (rank, k)
        out['tau_lo_by'] = per
        out['top_gaps'] = {F: float(g[-1]) for F, g in gaps.items()}
        out['gap_avg_top'] = float(gaps['-'][-1]); out['gap_frz_top'] = float(gaps[Efull][-1])
        why = []
        if not R4p: why.append('own return')
        if best is None:
            why.append('band (no placement at tau_hi)')
            out.update(admitted=False, why=why); return out
        lo = best[0][0]; kind, F = best[1]
        sel = g0 >= lo
        # deciding margin of the placement: tol - |gap| (a) or plateau (b) over the band
        if kind == 'a':
            pm = float((tol - np.abs(gaps[F][sel])).min())
        else:
            pm = float((tol - np.abs((dr - dr[-1]) - (math.log(thi) - lg))[sel]).min())
        out['margins']['placement'] = pm
        out.update(band=[float(lo), float(thi)], placement=kind, F=Fl[F],
                   conditions=[a for a in Fl[F] if a in r['parents']], n_band=int(sel.sum()))
        # interaction on Gamma_eps
        cuts = [l for l in r['laws'] if l.startswith('cut:')]
        if len(r['parts']) > 1:
            gb = g0[sel]
            dd = np.min([self.Dv(rn, 'cl', gb) - self.Dv(rn, c, gb) for c in cuts], axis=0)
            out['delta'] = [float(dd.min()), float(dd.max())]
            inter = bool(dd.min() >= tol); out['margins']['interaction'] = float(dd.min() - tol)
            if not inter: why.append('interaction')
        floor = r['floor']['D_k'] > math.log(2)
        if not floor: why.append('floor')
        held = min(r['mass_r']) > eps and r['P_e'] <= eps
        if held: why.append('environment-held')
        out['margins']['held'] = r['P_e'] - eps
        out.update(admitted=not why, why=why or ['admitted'])
        return out

    def accuracy(self, rn, eps):
        """Largest |uniformization - Krylov| over every law at the Krylov times within [t0, tau_hi(eps)]."""
        c = self.cv[rn]; r = self.st['regions'][rn]
        kt = r['kry_t']; thi = self.thi(eps)
        if not kt: return None
        idx = [self.exact[rn][round(math.log(t), 10)] for t in kt]
        m = 0.0
        for law in r['laws']:
            kv = c['kry_' + law]
            for j, t in enumerate(kt):
                if t <= thi * (1 + 1e-9):
                    m = max(m, abs(c[law][idx[j]] - kv[j]))
        return m / math.log(1 + eps)


def subregion(a, b):
    sa, sb = set(a.split('+')), set(b.split('+'))
    return sa < sb


def run_case(name, scan=True):
    C = Case(name)
    regs = list(C.st['regions'])
    res = dict(case=name, tau_hi=C.st['tau_hi'], mass_pi=C.st['mass_pi'], grid={}, intervals={}, static={})
    for rn in regs:
        r = C.st['regions'][rn]
        res['static'][rn] = dict(parents=r['parents'], edge=r['edge'], eps_star=r['qsd']['eps_star'], D_k=r['floor']['D_k'],
                                 t_L=r['floor']['t_L'], t_f=r['floor']['t_f'], P_e=r['P_e'], mass_r=r['mass_r'],
                                 TV0=r['TV']['-'])
    for e in GRID:
        ev = {rn: C.evaluate(rn, e) for rn in regs}
        for rn in regs:
            if C.cv[rn].get('t') is not None and len(C.cv[rn]['t']):
                ev[rn]['eta'] = C.accuracy(rn, e)
        adm = [rn for rn in regs if ev[rn]['admitted']]
        sel = [rn for rn in adm if not any(subregion(o, rn) for o in adm)]
        res['grid'][str(e)] = dict(eval=ev, admitted=adm, selected=sel)
    if scan:
        hi = min(0.499, C.st['eps_max'])
        es = np.geomspace(0.005, hi, 120)
        for rn in regs:
            adm = [C.evaluate(rn, e)['admitted'] for e in es]
            segs = []
            def bis(a, b, want_a):
                for _ in range(25):
                    m = math.sqrt(a * b)
                    if C.evaluate(rn, m)['admitted'] == want_a: a = m
                    else: b = m
                return a, b
            for i in range(len(es)):
                if adm[i] and (i == 0 or not adm[i - 1]):
                    start = es[0] if i == 0 else bis(es[i - 1], es[i], False)[1]
                if adm[i] and (i == len(es) - 1 or not adm[i + 1]):
                    end = es[-1] if i == len(es) - 1 else bis(es[i], es[i + 1], True)[0]
                    segs.append([float(start), float(end)])
            res['intervals'][rn] = dict(segments=segs, scan_hi=float(hi))
    return res


if __name__ == '__main__':
    names = sys.argv[1:] or sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(OUT, '*_*.npz')))
    for n in names:
        res = run_case(n)
        print('==', n, 'tau_hi', {k: round(v, 3) for k, v in res['tau_hi'].items()})
        for e, g in res['grid'].items():
            print(' eps', e, 'selected', g['selected'], 'admitted', g['admitted'])
            for rn, ev in g['eval'].items():
                print('   %-14s %-30s band %s pl %s cond %s dlaw %s delta %s Pe %.3f TV0 %.3f eta %s' % (
                    rn, ','.join(ev['why']), [round(x, 3) for x in ev['band']] if ev['band'] else None,
                    ev.get('placement', '') + ':' + '+'.join(ev.get('F', []) or ['-']) if ev.get('placement') else '',
                    ev.get('conditions'), [round(x, 4) for x in ev['dlaw']] if 'dlaw' in ev else None,
                    [round(x, 4) for x in ev['delta']] if 'delta' in ev else None, ev['P_e'], ev['TV0'],
                    '%.2g' % ev['eta'] if ev.get('eta') is not None else None))
        for rn, iv in res['intervals'].items():
            print('  interval', rn, [[round(a, 4), round(b, 4)] for a, b in iv['segments']])
