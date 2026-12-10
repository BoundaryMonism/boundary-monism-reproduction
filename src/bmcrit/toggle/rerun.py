"""One resumable work unit of the toggle switch's run.

    python -m bmcrit.toggle.rerun UNIT [--out DIR] [--stage grid|scan] [--pb-per-oct P]

Units (':'-separated):
  stats:R:LAB:REGION         region statistics (units.u_stats, unchanged)
  cl:R                       D_cl of every label on Q: PA on CL_RANGE, PB at P points per octave
  law:R:LAB:REGION:KEY       one law (KEY: r | F=<atoms> | fo=<atoms> | cut=<S1>|<S2>): PA and PB
  eval:R:LAB:REGION          verdicts at the grid eps: nominal (PA), three-valued under the accuracy rule (eta) and under
                             the acceptance factor (10 eta); with --stage scan also the admission intervals
Stage 'grid' integrates every law to 1.25 x the largest tau_hi over the grid eps (the scored verdicts); stage 'scan'
continues the same integrations (PA state saved) to 1.25 x the largest tau_hi over the scan [0.005, 0.499].
Output: OUT/<unit with ':' -> '_' and '|' -> '~'>.json or .pkl (the run's own propagation curves), written atomically;
an existing output is skipped. OUT defaults to runs/toggle in the repository. driver.py runs every unit in order."""
import sys, os, json, time, math, pickle, itertools, argparse
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from . import chain as CH, laws as EN
from . import prop2 as P2
from . import units as RU0                 # unit code: u_stats, law_keys, law_blocks, Ev.evaluate
from .compat import tb, dcrit as C, curve_rule

OUT = RU0.OUT
GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
EPS_LO, EPS_HI = 0.005, 0.499
CL_RANGE = (1e-7, 1e6)
PB_PER_OCT = 2
U_ROUND = 1.1102230246251565e-16
CM_FACTOR = 10.0           # common-mode drift estimate: CM_FACTOR * u * max rate * t (absolute, in leak)
ACCEPT = 10.0              # acceptance: every comparison the verdict rests on has |margin| > ACCEPT * eta
LABS = RU0.LABS
_CS = {}


def fname(unit, ext):
    return os.path.join(OUT, unit.replace(':', '_').replace('|', '~') + ext)


def chain_for(R):
    if R not in _CS:
        p = CH.params(R)                                       # R1 not rescaled: the original gate passed
        cs = CH.build(p); pi, _ = CH.stationary(cs['Q'])
        _CS[R] = (cs, pi, CH.labels(cs))
    return _CS[R]


RU0.chain_for = chain_for


def region_obj(R, lab, reg):
    cs, pi, L = chain_for(R)
    return EN.Region(cs, pi, L[lab], tuple(reg.split('+')))


# ------------------------------------------------------------------------------------------------ curves
class Curve2:
    """D(t) = -ln max_a leak_a(t) from PA's leaks at its step ends, splined as ln leak_a in ln t (cubic). Carries the
    accuracy terms used by the evaluation: PA's truncation bound and worst-case floating-point bound (absolute, per
    step end), the common-mode drift estimate, the spline error (spline through every other point, read at the
    others), and PB's leaks at its own spans."""

    def __init__(self, pa, pb=None, rmax=None):
        self.ts = pa['ts']; self.L = pa['L']; self.btr = pa['btr']; self.bfp = pa['bfp']; self.rmax = rmax
        self.lt = np.log(self.ts)
        Lp = np.maximum(self.L, 1e-300)
        self.sp = [CubicSpline(self.lt, np.log(Lp[a])) for a in range(Lp.shape[0])]
        sp2 = [CubicSpline(self.lt[::2], np.log(Lp[a, ::2])) for a in range(Lp.shape[0])]
        Dodd = -np.log(Lp[:, 1::2].max(0)); D2 = -np.max([s(self.lt[1::2]) for s in sp2], 0)
        self.spl_err_pts = (self.ts[1::2], np.abs(Dodd - D2))
        self.pb = pb
        self.lo, self.hi = self.ts[0], self.ts[-1]

    def lnleak(self, t):
        x = math.log(t)
        return max(float(s(x)) for s in self.sp)

    def D(self, t):
        return -self.lnleak(t)

    def Dv(self, ts):
        x = np.log(np.asarray(ts, float))
        return -np.max([s(x) for s in self.sp], 0)

    def tau_hi(self, eps):
        lm = np.log(np.maximum(self.L.max(0), 1e-300))
        i = next((k for k in range(len(self.ts)) if lm[k] > math.log(eps)), None)
        if i is None: return math.inf
        if i == 0: return 0.0
        f = lambda x: max(float(s(x)) for s in self.sp) - math.log(eps)
        return math.exp(brentq(f, self.lt[i - 1], self.lt[i], xtol=1e-13))

    def eta(self, a, b):
        """Accuracy of D on [a, b] in nats: PA-PB difference at PB's spans in [a/1.25, 1.25 b] (a's eta), plus PA's
        truncation bound and the common-mode drift estimate relative to the larger leak, plus the spline error.
        Also returns the worst-case floating-point bound (reported, not used)."""
        m = (self.ts >= a / 1.25) & (self.ts <= b * 1.25)
        if not m.any(): m = np.argmin(np.abs(self.lt - math.log(max(a, 1e-300)))) == np.arange(len(self.ts))
        lmax = np.maximum(self.L[:, m].max(0), 1e-300)
        tr = float((self.btr[:, m].max(0) / lmax).max())
        cm = float((CM_FACTOR * U_ROUND * self.rmax * self.ts[m] / lmax).max())
        fp = float((self.bfp[:, m].max(0) / lmax).max())
        se_t, se = self.spl_err_pts
        ms = (se_t >= a / 1.25) & (se_t <= b * 1.25)
        spl = float(se[ms].max()) if ms.any() else 0.0
        ab = 0.0
        if self.pb is not None:
            tb, LB = self.pb['ts'], self.pb['L']
            mb = (tb >= a / 1.25) & (tb <= b * 1.25) & (tb >= self.lo) & (tb <= self.hi)
            if mb.any():
                DB = -np.log(np.maximum(LB[:, mb].max(0), 1e-300))
                ab = float(np.abs(self.Dv(tb[mb]) - DB).max())
        return dict(eta=ab + tr + cm + spl, ab=ab, tr=tr, cm=cm, spl=spl, fp_worst=fp)


def load_curve(fn):
    d = pickle.load(open(fn, 'rb'))
    if 'skipped' in d: return None
    return Curve2(d['PA'], d.get('PB'), d['rmax'])


# ------------------------------------------------------------------------------------------------ ranges
def cl_curves(R):
    d = pickle.load(open(fname('cl:%s' % R, '.pkl'), 'rb'))
    out = {}
    for i, lab in enumerate(LABS):
        sl = slice(2 * i, 2 * i + 2)
        pa = dict(ts=d['PA']['ts'], L=d['PA']['L'][sl], btr=d['PA']['btr'][sl], bfp=d['PA']['bfp'][sl])
        pb = dict(ts=d['PB']['ts'], L=d['PB']['L'][sl]) if d.get('PB') else None
        out[lab] = Curve2(pa, pb, d['rmax'])
    return out


def law_range(R, lab, reg, stage):
    st = json.load(open(fname('stats:%s:%s:%s' % (R, lab, reg), '.json')))
    t0 = st['t0']; c = cl_curves(R)[lab]
    es = GRID if stage == 'grid' else list(np.geomspace(EPS_LO, EPS_HI, 160))
    th = [c.tau_hi(e) for e in es]
    tmax = max([x for x in th if math.isfinite(x)] or [0.0])
    return t0 / 1.25, min(tmax * 1.25, CL_RANGE[1]), t0


def pb_spans(lo, hi, per_oct, prev=None):
    k = np.arange(math.floor(math.log2(lo) * per_oct), math.ceil(math.log2(hi) * per_oct) + 1)
    ts = 2.0 ** ((k + 0.5) / per_oct)
    ts = ts[(ts >= lo) & (ts <= hi)]
    if prev is not None: ts = ts[ts > prev.max() * (1 + 1e-12)] if len(prev) else ts
    return ts


def merge_pa(old, new):
    out = dict(ts=np.concatenate([old['ts'], new['ts']]))
    for k in ('L', 'btr', 'bfp'): out[k] = np.concatenate([old[k], new[k]], 1)
    out['info'] = [old['info'], new['info']] if not isinstance(old['info'], list) else old['info'] + [new['info']]
    out['state'] = new['state']
    return out


def run_law(blocks, lo, hi, per_oct, prev=None):
    """PA and PB on [lo, hi]; with prev (an earlier stage's result) the PA integration is continued from its state."""
    rmax = max(P2.max_rate(sp_csr(G)) for G, _, _ in blocks)
    if prev is None:
        pa = P2.pa_law(blocks, lo, hi)
        pb = P2.pb_law(blocks, pb_spans(lo, hi, per_oct))
    else:
        if hi <= prev['PA']['ts'][-1] * (1 + 1e-12): return prev
        pa = merge_pa(prev['PA'], P2.pa_law(blocks, prev['PA']['state']['T'], hi, state=prev['PA']['state']))
        pbn = P2.pb_law(blocks, pb_spans(lo, hi, per_oct, prev['PB']['ts']))
        pb = dict(ts=np.concatenate([prev['PB']['ts'], pbn['ts']]), L=np.concatenate([prev['PB']['L'], pbn['L']], 1),
                  info=[prev['PB']['info'], pbn['info']])
    return dict(PA=pa, PB=pb, rmax=rmax, lo=lo, hi=hi)


def sp_csr(G):
    import scipy.sparse as sp
    return sp.csr_matrix(G)


# ------------------------------------------------------------------------------------------------ units
def u_stats(R, lab, reg):
    return RU0.u_stats(R, lab, reg)


def u_cl(R, stage, per_oct, prev):
    cs, pi, L = chain_for(R)
    sts, nas = [], []
    for lab in LABS:
        l = L[lab]
        for a in (0, 1):
            sts.append(np.where(l == a, pi, 0) / pi[l == a].sum()); nas.append((l != a).astype(float))
    return run_law([(cs['Q'], sts, nas)], CL_RANGE[0], CL_RANGE[1], per_oct, prev)


def u_law(R, lab, reg, key, stage, per_oct, prev):
    lo, hi, t0 = law_range(R, lab, reg, stage)
    if hi <= lo:
        return dict(skipped='tau_hi < t0 over the stage', lo=lo, hi=hi)
    Rg = region_obj(R, lab, reg)
    return run_law(RU0.law_blocks(Rg, key), lo, hi, per_oct, prev)


class Ev2(RU0.Ev):
    """The original evaluation (run_unit.Ev.evaluate, unchanged) on PA curves, plus the three-valued evaluation."""

    def __init__(self, R, lab, reg):
        self.st = json.load(open(fname('stats:%s:%s:%s' % (R, lab, reg), '.json')))
        self.t0 = self.st['t0']; self.Env = self.st['env']; self.par = self.st['parents']
        self.cl = cl_curves(R)[lab]
        self.multipart = len([p for p in CH.parts_of(lab) if set(p) <= set(reg.split('+'))]) > 1
        self.laws = {}
        for key in self.st['law_keys']:
            fn = fname('law:%s:%s:%s:%s' % (R, lab, reg, key), '.pkl')
            if not os.path.exists(fn): continue
            c = load_curve(fn)
            if c is not None: self.laws[key] = c
        if not self.Env:
            self.laws['r'] = self.cl; self.laws['F='] = self.cl
        self.FL = {}
        for k in range(len(self.Env) + 1):
            for F in itertools.combinations(self.Env, k):
                self.FL[F] = self.laws.get('F=' + ','.join(F))
        if not self.Env: self.FL[()] = self.cl
        self.r = self.laws.get('r')
        self.cuts = [v for k, v in self.laws.items() if k.startswith('cut=')]
        self.cutkeys = [k for k in self.laws if k.startswith('cut=')]
        self.TV = {tuple(a for a in k.split(',') if a): v for k, v in self.st['TV'].items()}
        if not self.Env: self.TV[()] = 0.0
        self.win = self.st['window']; self.mass_pi = self.st['mass_pi']; self.Pe = self.st['P_e']; self.mass_r = self.st['mass_r']

    # ---------------------------------------------------------------- three-valued (Kleene) evaluation
    def evaluate3(self, eps, scale):
        """Each comparison with ln(1+eps) is True / False when its margin exceeds scale * eta_c, else None; eta_c is
        the sum of the etas of the closure exponents it compares (each over [t0, tau_hi]). Clauses combine by
        Kleene logic; the band's lower edge is bracketed by reading undecided placement points as holding (widest
        band) and as failing (narrowest band). Non-propagator quantities (masses, P_e, TV, t0, t_f, D_k) are
        decided as computed. Returns the three-valued admission and the per-clause status."""
        tol = math.log(1 + eps); T, F_, U = True, False, None
        AND = lambda *xs: F_ if any(x is F_ for x in xs) else (U if any(x is U for x in xs) else T)
        out = dict(eps=eps, scale=scale)
        thi = self.cl.tau_hi(eps)
        nondeg = bool(self.mass_pi > eps)
        floor = (self.win['D_k'] == self.win['D_k']) and self.win['D_k'] > math.log(2)
        held = min(self.mass_r) > eps and self.Pe <= eps
        if not nondeg:
            out.update(adm=F_, why='degenerate'); return out
        # tau_hi >= t0 (D_cl decreasing; R11): the comparison D_cl(t0) >= ln(1/eps), uncertain by eta_cl
        if not math.isfinite(thi):
            top = F_                     # the leak never reaches eps: tb's evaluation reads this as no band
        else:
            lo_, hi_ = sorted([max(thi, 1e-300), self.t0])
            e_cl0 = self.cl.eta(lo_, hi_)['eta'] * scale
            m = self.cl.D(self.t0) - math.log(1 / eps)
            top = T if m > e_cl0 else (F_ if m < -e_cl0 else U)
            if thi < self.t0 and top is T: top = U          # D_cl not monotone at this resolution: undecided
        out['tau_hi_ge_t0'] = top
        if top is F_:
            out.update(adm=F_, why='tau_hi < t0'); return out
        g0 = C.span_grid(thi, self.t0, eps) if thi >= self.t0 else [self.t0]
        g0 = np.array(g0); a, b = g0[0], g0[-1]
        eta = {}
        def E(key, c):
            if key not in eta: eta[key] = c.eta(a, b)['eta']
            return eta[key] * scale
        e_cl = E('cl', self.cl)                                  # already multiplied by scale
        Dcl = self.cl.Dv(g0)
        def tri(m, c):            # m > 0 means the comparison holds; c its uncertainty
            return np.where(m > c, 1, np.where(m < -c, -1, 0))
        # own return
        Dr = self.r.Dv(g0) if self.r is not self.cl else Dcl
        e_r = E('r', self.r) if self.r is not self.cl else e_cl
        c_own = (e_cl + e_r) if self.r is not self.cl else 0.0
        own = tri(tol - (Dcl - Dr), c_own)
        own_s = F_ if (own == -1).any() else (U if (own == 0).any() else T)
        # placements
        Env = self.Env
        DF = {F: (self.FL[F].Dv(g0) if self.FL[F] is not self.cl else Dcl) for F in self.FL}
        eF = {F: (E('F=' + ','.join(F), self.FL[F]) if self.FL[F] is not self.cl else e_cl) for F in self.FL}
        frz = {(): np.ones(len(g0), int)}
        if Env:
            frz[tuple(Env)] = tri(tol - np.abs(DF[tuple(Env)] - Dr), eF[tuple(Env)] + e_r)
        for F in self.FL:
            if 0 < len(F) < len(Env):
                fo = self.laws['fo=' + ','.join(F)]
                frz[F] = tri(tol - np.abs(fo.Dv(g0) - Dr), E('fo=' + ','.join(F), fo) + e_r)
        plat = tri(tol - np.abs((Dr - Dr[-1]) - (math.log(thi) - np.log(g0))), 2 * e_r)
        cands = {}
        for F in self.FL:
            ok = tri(tol - np.abs(DF[F] - Dr), eF[F] + (e_r if Env else 0.0)) if Env else np.ones(len(g0), int)
            if 0 < len(F) < len(Env): ok = np.minimum(ok, frz[F])
            cands[('a', F)] = ok
            if self.TV[F] <= eps: cands[('b', F)] = np.minimum(plat, frz[F])
        def lo_edge(ok, optimistic):
            good = ok >= (0 if optimistic else 1)
            if not good[-1]: return None
            i = len(g0) - 1
            while i > 0 and good[i - 1]: i -= 1
            return g0[i]
        tops = {k: ok[-1] for k, ok in cands.items()}
        sure = [k for k, v in tops.items() if v == 1]; maybe = [k for k, v in tops.items() if v >= 0]
        band_s = T if sure else (U if maybe else F_)
        lo_opt = min([lo_edge(cands[k], True) for k in maybe], default=None)
        lo_pess = min([lo_edge(cands[k], False) for k in sure], default=None)
        out.update(own=own_s, band=band_s, band_lo=[lo_opt, lo_pess])
        # interaction
        inter_s = T
        if self.multipart and self.cuts and band_s is not F_:
            ec = max(E(k, self.laws[k]) for k in self.cutkeys)
            dd = np.min([Dcl - c.Dv(g0) for c in self.cuts], 0)
            it = tri(dd - tol, e_cl + ec)
            if lo_pess is not None and (it[g0 >= lo_pess] == -1).any(): inter_s = F_
            elif lo_opt is not None and (it[g0 >= lo_opt] == 1).all(): inter_s = T
            else: inter_s = U
        out['inter'] = inter_s
        out['eta'] = dict(eta)
        out['adm'] = AND(T, top, band_s, own_s, inter_s, F_ if held else T, T if floor else F_)
        return out

    def eta_report(self, eps):
        thi = self.cl.tau_hi(eps)
        if not (math.isfinite(thi) and thi >= self.t0): return {}
        rep = {'cl': self.cl.eta(self.t0, thi)}
        for k, c in self.laws.items():
            if c is not self.cl: rep[k] = c.eta(self.t0, thi)
        return rep


def tri_name(x):
    return 'true' if x is True else ('false' if x is False else 'undecided')


def u_eval(R, lab, reg, stage):
    e = Ev2(R, lab, reg)
    res = dict(region=reg, label=lab, regime=R, stats=e.st, grid=[])
    for eps in GRID:
        a = e.evaluate(eps)
        d1 = e.evaluate3(eps, 1.0); d10 = e.evaluate3(eps, ACCEPT); d0 = e.evaluate3(eps, 0.0)
        a['admitted3'] = tri_name(d1['adm']); a['accepted3'] = tri_name(d10['adm'])
        a['three_valued'] = {'D5a': {k: (tri_name(v) if v in (True, False, None) else v) for k, v in d1.items()},
                             'accept': {k: (tri_name(v) if v in (True, False, None) else v) for k, v in d10.items()}}
        a['consistency_eta0'] = (d0['adm'] is True) == bool(a['admitted'])
        a['eta_report'] = e.eta_report(eps)
        res['grid'].append(a)
    res['T1_window_tf'], res['D28_window_t0'] = e.tf_window()
    if stage == 'scan':
        res['intervals'] = e.interval()
    return res


def run(unit, stage='grid', per_oct=PB_PER_OCT):
    p = unit.split(':')
    pk = p[0] in ('cl', 'law')
    fn = fname(unit, '.pkl' if pk else '.json')
    prev = None
    if os.path.exists(fn):
        if not pk:
            if stage == 'grid' or 'intervals' in json.load(open(fn)):
                print('skip', unit); return
        else:
            prev = pickle.load(open(fn, 'rb'))
            if prev.get('stage') in (stage, 'scan') or ('skipped' in prev and stage == 'grid'):
                print('skip', unit); return
            if 'skipped' in prev: prev = None          # scan stage: the wider range may not be empty
    t0 = time.time(); c0 = time.process_time()
    with curve_rule():
        res = _run(p, stage, per_oct, prev)
    sec = time.time() - t0; cpu = time.process_time() - c0
    _write(res, fn, pk, stage, sec, cpu)
    print('done', unit, 'sec %.1f cpu %.1f' % (sec, cpu), flush=True)


def _run(p, stage, per_oct, prev):
    if p[0] == 'stats': res = u_stats(p[1], p[2], p[3])
    elif p[0] == 'cl': res = u_cl(p[1], stage, per_oct, prev)
    elif p[0] == 'law': res = u_law(p[1], p[2], p[3], ':'.join(p[4:]), stage, per_oct, prev)
    elif p[0] == 'eval': res = u_eval(p[1], p[2], p[3], stage)
    else: raise ValueError(':'.join(p))
    return res


def _write(res, fn, pk, stage, sec, cpu):
    tmp = fn + '.tmp'
    res['cpu_sec'] = res.get('cpu_sec', 0.0) + cpu
    if pk:
        res['stage'] = stage; res['unit_sec'] = res.get('unit_sec', 0.0) + sec
        pickle.dump(res, open(tmp, 'wb'))
    else:
        res['unit_sec'] = sec; json.dump(res, open(tmp, 'w'), indent=1, default=lambda x: None if x is None else float(x))
    os.replace(tmp, fn)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('unit'); ap.add_argument('--out')
    ap.add_argument('--stage', default='grid'); ap.add_argument('--pb-per-oct', type=int, default=PB_PER_OCT)
    a = ap.parse_args()
    if a.out: OUT = a.out
    RU0.OUT = OUT
    os.makedirs(OUT, exist_ok=True)
    run(a.unit, a.stage, a.pb_per_oct)
