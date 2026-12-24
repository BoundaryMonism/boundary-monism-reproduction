"""The 41 rows and the evaluation of the small ones (every region, every clause). The toggle and regulator rows are in
large.py, the rows of the two objects in two_objects.py. Own return and interaction are read per label value."""
import math, itertools
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from . import evaluate as CL, constructions as CN
from ..spins import engine as E
from ..textbook import engine as tb
from ..grain import grain as GR
from ..disjoint import run as DJ
from ..dense import criterion as C

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
EXTRA = {'F1': [0.08, 0.12], 'F2': [0.07]}
TEXTBOOK = ['TB-A1', 'TB-A2', 'TB-A2b', 'TB-A3', 'TB-A4', 'TB-H1']
SLAVING = ['TB-S1F', 'TB-S1D', 'TB-S2F', 'TB-S2D']
GRAIN = ['GR-4-3', 'GR-4-0.5', 'GR-6-3', 'GR-6-0.5']
BIT = ['UE-0.5', 'UE-0.01', 'UE-0.0005']
CONSTRUCTIONS = ['F1', 'F2', 'F4-L1', 'F4-L2', 'SC-L1', 'SC-L2', 'V1', 'V2']
TWO_OBJECTS = ['TO-%s-%s' % (s, l) for s in ('F1', 'F2', 'M') for l in ('ballcoh', 'bowlcoh', 'well')]
TOGGLE = ['TG-R1-LU', 'TG-R1-LO', 'TG-R2-LU', 'TG-R2-LO']
REGULATOR = ['RG-design', 'RG-err', 'RG-oracle']
ROWS = TEXTBOOK + SLAVING + GRAIN + BIT + CONSTRUCTIONS + TWO_OBJECTS + TOGGLE + REGULATOR


def _leaks(curve, ts):
    if getattr(curve, 'never', False): return np.zeros((2, len(ts)))
    return np.exp(np.array([s(np.log(ts)) for s in curve.sp]))


def _spins(ch, parts, core, corearg, lab, eps, regions=None):
    res = {str(e): {} for e in eps}
    for reg in (regions or E.regions_for(list(parts), corearg)):
        ev = E.RegionEval(ch, lab, parts, reg, corearg)
        st = dict(t0=ev.t0, mass_pi=ev.mass_pi, Dk=ev.win['D_k'], mass_r=ev.mass_r, Pe=ev.Pe, TV=ev.TV, Env=ev.B['Env'], par=ev.B['par'], splits=ev.splits)
        def leak(k, ts, ev=ev): return _leaks(ev.laws[('cut',) + k[1] if k[0] == 'cut' else k]['P1'], ts)
        for e in eps:
            r = CL.evaluate(st, leak, ev.cv('cl', 'P1').tau_hi(e), e); r['Dk'] = st['Dk']
            res[str(e)]['+'.join(reg)] = r
    E._CURVES.clear()
    return res


def _textbook(name):
    cv = tb.make_curves([name], log=lambda *a: None)
    cs = tb.build_case(name); res = {str(e): {} for e in GRID}
    for reg in tb.REGIONS[name]:
        ev = tb.RegionEval(cs, reg, cv[name], 'P1')
        st = dict(t0=ev.t0, mass_pi=ev.mass_pi, Dk=ev.win['D_k'], mass_r=ev.mass_r, Pe=ev.Pe, TV=ev.TV, Env=ev.B['Env'], par=ev.B['par'], splits=[0] if ev.multipart else [])
        def leak(k, ts, ev=ev): return _leaks({'cl': ev.cl, 'r': ev.r}[k] if isinstance(k, str) else ev.cut if k[0] == 'cut' else ev.FL[k[1]], ts)
        for e in GRID:
            r = CL.evaluate(st, leak, ev.cl.tau_hi(e), e); r['Dk'] = st['Dk']
            res[str(e)]['+'.join(reg)] = r
    return res


def _slaving(name):
    """The slaving chains' laws (1,800 states) propagated by the toggle's implicit propagator: dense squaring is slow at
    this size and explicit stepping too stiff in the second regime."""
    import scipy.sparse as sp
    from ..toggle import prop2 as P2
    cs = tb.build_case(name); res = {str(e): {} for e in GRID}; thi = None

    def curve(bl):
        p = P2.pa_law([(sp.csr_matrix(G), a, b) for G, a, b in bl], 1e-3, 1e6); ts = p['ts']; L = np.maximum(p['L'], 1e-300)
        return [CubicSpline(np.log(ts), np.log(L[a])) for a in (0, 1)], ts, L
    at = lambda c, ts: np.exp([s(np.log(ts)) for s in c[0]])
    for reg in tb.REGIONS[name]:
        B = tb.build_region(cs, reg); q = C.qsd_check(B); t0 = q['t_mix'] if q['t_mix'] > 0 else q['t_min']; mem = {}
        def leak(k, ts):
            if k not in mem:
                if k == 'cl' or (not B['Env'] and k[0] != 'cut'): bl = tb.full_blocks(cs['Q'], B)
                elif k == 'r': bl = tb.full_blocks(B['Qr'], B)
                elif k[0] == 'F': bl = tb.flaw_blocks(B, k[1])
                else: bl = tb.full_blocks(tb.cut_law(cs, reg), B)
                mem[k] = curve(bl)
            return at(mem[k], ts)
        if thi is None:                       # the actual law's band tops, the same for every region
            leak('cl', np.array([1.0])); _, ts, L = mem['cl']; thi = {}; f = lambda x: math.log(at(mem['cl'], [math.exp(x)]).max())
            for e in GRID:
                i = int(np.argmax(L.max(0) > e)); thi[e] = math.exp(brentq(lambda x: f(x) - math.log(e), math.log(ts[i - 1]), math.log(ts[i]), xtol=1e-13))
        Fs = [F for k in range(len(B['Env']) + 1) for F in itertools.combinations(B['Env'], k)]
        TV = {F: tb.C.tv_gate(B, F) for F in Fs}; pe, mr = tb.pe(B, B['pir'])
        st = dict(t0=t0, mass_pi=float(min(cs['pi'][cs['lab'] == a].sum() for a in (0, 1))), Dk=tb.window(B)['D_k'], mass_r=mr, Pe=pe, TV=TV, Env=B['Env'], par=B['par'], splits=[0] if len(reg) > 1 else [])
        for e in GRID:
            r = CL.evaluate(st, leak, thi[e], e); r['Dk'] = st['Dk']; res[str(e)]['+'.join(reg)] = r
    return res


def small(row):
    """{eps: {region: evaluation}} of a row other than the two objects', the toggle's and the regulator's."""
    if row in TEXTBOOK: return _textbook(row[3:])
    if row in SLAVING: return _slaving(row[3:])
    if row in GRAIN:
        _, N, bJ = row.split('-'); ch = GR.grain_chain(int(N), float(bJ)); lab = E.label_array(ch, GR.sign_label(ch['atoms']))
        return _spins(ch, {a: [a] for a in ch['atoms']}, None, ch['atoms'][0], lab, GRID, [tuple(ch['atoms'])])
    if row in BIT:
        ch = DJ.ue(float(row[3:])); parts = {'U': ['u1', 'u2', 'u3'], 'E': ['E']}
        lab = (sum(ch['c'][a] for a in parts['U']) >= 2).astype(int)           # majority of the triangle
        return _spins(ch, parts, 'U', 'U', lab, GRID)
    ch, lab, core, parts = CN.chain_of(row)
    return _spins(ch, parts, core, core, lab, GRID + EXTRA.get(row, []))
