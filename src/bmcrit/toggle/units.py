"""The toggle run's units and evaluation (Ev): region statistics, closure curves of every label, the laws' leak
curves, and the verdicts. rerun.py reuses this module's statistics, law keys, law blocks and evaluation with its own
propagators; run units through rerun.py. Outputs are read from and written to OUT (rerun.py sets it)."""
import sys, os, json, time, math, pickle, itertools, argparse
import numpy as np
from . import chain as CH, laws as EN, prop as PR
from .compat import tb, dcrit as C
from ..paths import run_dir

OUT = run_dir('toggle')
GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
EPS_LO, EPS_HI = 0.005, 0.499
CL_RANGE = (1e-7, 1e6)
CL_CHUNK = 24
LABS = ['L1', 'LU', 'LO', 'L1m', 'LV', 'LOp']
_CS = {}


def fname(unit, ext):
    return os.path.join(OUT, unit.replace(':', '_').replace('|', '~') + ext)


def chain_for(R):
    if R not in _CS:
        cs = CH.build(CH.params(R)); pi, _ = CH.stationary(cs['Q'])     # R1 not rescaled: its gate passed
        _CS[R] = (cs, pi, CH.labels(cs))
    return _CS[R]


def region_obj(R, lab, reg):
    cs, pi, L = chain_for(R)
    return EN.Region(cs, pi, L[lab], tuple(reg.split('+')))


def parse_F(s):
    return tuple(a for a in s.split(',') if a) if s else ()


def law_keys(Rg, lab):
    """Every law entering the region's verdict."""
    keys = []
    if Rg.Env:
        keys.append('r')
        for k in range(len(Rg.Env) + 1):
            for F in itertools.combinations(Rg.Env, k):
                keys.append('F=' + ','.join(F))
                if 0 < k < len(Rg.Env): keys.append('fo=' + ','.join(F))
    if len(Rg.splits(CH.parts_of(lab))) and len([p for p in CH.parts_of(lab) if set(p) <= set(Rg.region)]) > 1:
        for S1, S2 in Rg.splits(CH.parts_of(lab)):
            keys.append('cut=' + ','.join(S1) + '|' + ','.join(S2))
    return keys


def law_blocks(Rg, key):
    if key == 'r': return Rg.full_blocks(Rg.Qr)
    kind, arg = key.split('=', 1)
    if kind == 'F': return Rg.flaw_blocks(parse_F(arg))
    if kind == 'fo': return Rg.frozen_only_blocks(parse_F(arg))
    if kind == 'cut':
        a, b = arg.split('|'); return Rg.full_blocks(Rg.cut_law(a.split(','), b.split(',')))
    raise ValueError(key)


def cl_blocks(R):
    cs, pi, L = chain_for(R)
    sts, nas = [], []
    for lab in LABS:
        l = L[lab]
        for a in (0, 1):
            sts.append(np.where(l == a, pi, 0) / pi[l == a].sum()); nas.append((l != a).astype(float))
    return [(cs['Q'], sts, nas)]


def load_cl(R):
    c1 = pickle.load(open(fname('cl:%s:P1' % R, '.pkl'), 'rb'))
    ts2, L2 = [], []
    k = 0
    while os.path.exists(fname('cl:%s:P2:%d' % (R, k), '.pkl')):
        d = pickle.load(open(fname('cl:%s:P2:%d' % (R, k), '.pkl'), 'rb')); ts2.append(d[0]); L2.append(d[1]); k += 1
    out = {}
    for i, lab in enumerate(LABS):
        sl = slice(2 * i, 2 * i + 2)
        out[lab] = dict(P1=(c1['P1'][0], c1['P1'][1][sl]),
                        P2=(np.concatenate(ts2), np.concatenate(L2, 1)[sl]) if ts2 else None)
    return out


def cl_tau(R, lab, eps):
    return tb.Curve(*load_cl(R)[lab]['P1']).tau_hi(eps)


def law_range(R, lab, reg):
    st = json.load(open(fname('stats:%s:%s:%s' % (R, lab, reg), '.json')))
    t0 = st['t0']
    c = tb.Curve(*load_cl(R)[lab]['P1'])
    th = [c.tau_hi(e) for e in np.geomspace(EPS_LO, EPS_HI, 160)]
    tmax = max([x for x in th if math.isfinite(x)] or [0.0])
    return t0 / 1.25, min(tmax * 1.25, CL_RANGE[1]), t0


# ------------------------------------------------------------------ units
def u_stats(R, lab, reg):
    Rg = region_obj(R, lab, reg)
    q = Rg.qsd(); t0 = q['t_mix'] if q['t_mix'] > 0 else q['t_min']
    win = Rg.window()
    Pe, mass_r = Rg.pe(Rg.pir)
    TV = {}
    for k in range(len(Rg.Env) + 1):
        for F in itertools.combinations(Rg.Env, k):
            TV[','.join(F)] = Rg.tv(F)
    res = dict(region=reg, label=lab, parents=Rg.par, env=Rg.Env, t0=t0, qsd=q, window=win, P_e=Pe, mass_r=mass_r,
               mass_pi=float(min(Rg.piA)), TV=TV, Qr_pir_check=float(np.abs(Rg.pir @ Rg.Qr).sum()),
               law_keys=law_keys(Rg, lab), P_e_pi=Rg.pe(Rg.pi)[0])
    return res


def u_cl(R, which, k=None):
    bl = cl_blocks(R)
    if which == 'P1':
        ts, L, info = PR.rk_leaks(bl, *CL_RANGE)
        return dict(P1=(ts, L), info=info)
    ts = PR.grid(*CL_RANGE, PR.M2_TAL, offset=0.5)
    ts = ts[k * CL_CHUNK:(k + 1) * CL_CHUNK]
    L = np.zeros((len(bl[0][1]), len(ts)))
    import scipy.sparse as sp
    for j, t in enumerate(ts):
        L[:, j] = PR.talbot.talbot_leaks(sp.csc_matrix(bl[0][0]), bl[0][1], bl[0][2], t, PR.TAL_N)
    return (ts, L)


def u_law(R, lab, reg, key):
    lo, hi, t0 = law_range(R, lab, reg)
    if hi <= lo:
        return dict(skipped='tau_hi(0.5) < t0', lo=lo, hi=hi)
    Rg = region_obj(R, lab, reg)
    bl = law_blocks(Rg, key)
    return PR.law_curves(bl, lo, hi)


def load_law(R, lab, reg, key):
    return pickle.load(open(fname('law:%s:%s:%s:%s' % (R, lab, reg, key), '.pkl'), 'rb'))


class Ev:
    """tb.RegionEval.evaluate on curves read from the law units, with partial frozen sets handled as dcrit.evaluate
    (5: (a) with a partial F also needs the frozen-only law; (b) with F != {} needs it, F = E uses Q_F)."""

    def __init__(self, R, lab, reg, prop):
        self.st = json.load(open(fname('stats:%s:%s:%s' % (R, lab, reg), '.json')))
        self.t0 = self.st['t0']; self.Env = self.st['env']; self.par = self.st['parents']
        clc = load_cl(R)[lab][prop]
        self.cl = tb.Curve(*clc)
        self.multipart = len([p for p in CH.parts_of(lab) if set(p) <= set(reg.split('+'))]) > 1
        self.laws = {}
        for key in self.st['law_keys']:
            fn = fname('law:%s:%s:%s:%s' % (R, lab, reg, key), '.pkl')
            if not os.path.exists(fn): continue
            d = pickle.load(open(fn, 'rb'))
            if 'skipped' in d or d.get(prop) is None: continue
            self.laws[key] = tb.Curve(*d[prop]); self.laws[key].rng = (d['t_lo'], d['t_hi'])
        if not self.Env:
            self.laws['r'] = self.cl; self.laws['F='] = self.cl
        self.FL = {}
        for k in range(len(self.Env) + 1):
            for F in itertools.combinations(self.Env, k):
                self.FL[F] = self.laws.get('F=' + ','.join(F))
        if not self.Env: self.FL[()] = self.cl
        self.r = self.laws.get('r')
        self.cuts = [v for k, v in self.laws.items() if k.startswith('cut=')]
        self.TV = {tuple(a for a in k.split(',') if a): v for k, v in self.st['TV'].items()}
        if not self.Env: self.TV[()] = 0.0
        self.win = self.st['window']; self.mass_pi = self.st['mass_pi']; self.Pe = self.st['P_e']; self.mass_r = self.st['mass_r']

    def curves_used(self, F_all=True):
        out = [('cl', self.cl), ('r', self.r)] + [('F=' + ','.join(F), c) for F, c in self.FL.items()]
        out += [(k, v) for k, v in self.laws.items() if k.startswith('fo=') or k.startswith('cut=')]
        return out

    def evaluate(self, eps):
        tol = math.log(1 + eps)
        thi = self.cl.tau_hi(eps)
        floor = (self.win['D_k'] == self.win['D_k']) and self.win['D_k'] > math.log(2)
        out = dict(eps=eps, tau_hi=thi, t0=self.t0, t_f=self.win['t_f'], P_e=self.Pe, TV0=self.TV.get((), 0.0),
                   floor=floor, nondeg=bool(self.mass_pi > eps))
        held = min(self.mass_r) > eps and self.Pe <= eps
        out['held'] = held
        if not out['nondeg']:
            out.update(admitted=False, why='degenerate'); return out
        if not (math.isfinite(thi) and thi >= self.t0):
            out.update(admitted=False, why='tau_hi < t0'); return out
        g0 = C.span_grid(thi, self.t0, eps)
        Dcl = np.array([self.cl.D(t) for t in g0]); Dr = np.array([self.r.D(t) for t in g0])
        dl = Dcl - Dr
        out['dlaw'] = [float(dl.min()), float(dl.max())]; out['own_return'] = bool(dl.max() <= tol)
        lg = np.log(g0)
        plat_dev = (Dr - Dr[-1]) - (math.log(thi) - lg)
        plateau = np.abs(plat_dev) <= tol
        Env = self.Env
        DF = {F: np.array([c.D(t) for t in g0]) for F, c in self.FL.items()}
        frz_ok = {(): np.ones(len(g0), bool)}
        if Env: frz_ok[tuple(Env)] = np.abs(DF[tuple(Env)] - Dr) <= tol
        for F in self.FL:
            if 0 < len(F) < len(Env):
                fo = self.laws['fo=' + ','.join(F)]
                frz_ok[F] = np.abs(np.array([fo.D(t) for t in g0]) - Dr) <= tol
        cands = {}; gaps_top = {}
        for F in self.FL:
            gap = DF[F] - Dr; gaps_top[','.join(F) or '-'] = float(gap[-1])
            ok = np.abs(gap) <= tol
            if 0 < len(F) < len(Env): ok = ok & frz_ok[F]
            cands[('a', F)] = ok
            if self.TV[F] <= eps:
                cands[('b', F)] = plateau & frz_ok[F]
        out['gaps_top'] = gaps_top; out['plateau_dev_t0'] = float(plat_dev[0])
        def npar(F): return len([a for a in F if a in self.par])
        best = None; per = {}
        for k, ok in cands.items():
            if not ok[-1]: continue
            i = len(g0) - 1
            while i > 0 and ok[i - 1]: i -= 1
            per[k[0] + ':' + (','.join(k[1]) or '-')] = g0[i]
            rank = (g0[i], npar(k[1]), 0 if k[0] == 'b' else 1, len(k[1]))
            if best is None or rank < best[0]: best = (rank, k)
        out['tau_lo_by'] = per
        out['top_margins'] = {('a:' + (','.join(F) or '-')): float(tol - abs(DF[F][-1] - Dr[-1])) for F in self.FL}
        out['own_margin'] = float(tol - dl.max())
        if best is None:
            out.update(admitted=False, band=None, why='band empty (no placement at tau_hi)' if out['own_return']
                       else 'band empty; own return'); return out
        lo = best[0][0]; kind, F = best[1]
        sel = [i for i, t in enumerate(g0) if t >= lo]
        band = [g0[i] for i in sel]
        out.update(band=[float(lo), float(thi)], placement=kind, F=list(F), conditions=[a for a in F if a in self.par])
        if kind == 'a':
            m = tol - np.abs(DF[F] - Dr)[sel]
            if 0 < len(F) < len(Env):
                fo = self.laws['fo=' + ','.join(F)]
                m = np.minimum(m, tol - np.abs(np.array([fo.D(t) for t in band]) - Dr[sel]))
            out['place_margin'] = float(m.min())
        else:
            out['place_margin'] = float(min(tol - np.abs(plat_dev)[sel]))
        inter = True
        if self.multipart and self.cuts:
            dd = np.array([min(self.cl.D(t) - c.D(t) for c in self.cuts) for t in band])
            out['delta'] = [float(dd.min()), float(dd.max())]; inter = bool(dd.min() >= tol)
            out['inter_margin'] = float(dd.min() - tol)
        out['interaction'] = inter
        adm = out['own_return'] and inter and not held and floor
        out['admitted'] = bool(adm)
        out['why'] = 'admitted' if adm else ('own return' if not out['own_return'] else
                                             'interaction' if not inter else 'environment-held' if held else 'floor')
        return out

    interval = tb.RegionEval.interval
    tf_window = tb.RegionEval.tf_window


def u_eval(R, lab, reg, eps_list=None, scan=True):
    e1 = Ev(R, lab, reg, 'P1')
    has2 = load_cl(R)[lab]['P2'] is not None
    e2 = Ev(R, lab, reg, 'P2') if has2 else None
    res = dict(region=reg, label=lab, regime=R, stats=e1.st, grid=[])
    for e in (eps_list or GRID):
        a = e1.evaluate(e)
        if e2 is not None:
            b = e2.evaluate(e); a['P2_admitted'] = b['admitted']; a['P2_why'] = b['why']; a['tau_hi_P2'] = b['tau_hi']
            thi = a['tau_hi']; tol = math.log(1 + e)
            if math.isfinite(thi) and thi >= e1.t0 and a['nondeg']:
                g0 = C.span_grid(thi, e1.t0, e)
                c1 = dict(e1.curves_used()); c2 = dict(e2.curves_used())
                diffs = {k: max(abs(c1[k].D(t) - c2[k].D(t)) for t in g0) / tol for k in c1 if c1[k] is not None and c2.get(k) is not None}
                a['eta'] = max(diffs.values()); a['eta_by_law'] = diffs
        res['grid'].append(a)
    if scan:
        res['intervals_P1'] = e1.interval()
        if e2 is not None: res['intervals_P2'] = e2.interval()
        res['T1_window_tf'], res['D28_window_t0'] = e1.tf_window()
    return res
