"""Every clause of the criterion for one region at one tolerance, evaluated without short circuits, and the selection
with one clause removed.

Clauses: ND non-degeneracy; BE the band's lower edge (tau_hi >= t0); PL a placement at tau_hi; FL the floor; OR own
return on every sampled span from t0 to tau_hi; IN interaction on the spans of the band; CT the copy test. SEL is the
selection rule (a selected region has no admitted proper sub-region).

Removals: ND, FL, OR, IN, CT drop that condition. BE no longer asks t0 <= tau_hi; where t0 > tau_hi the single span
tau_hi stands for the empty span set. PL asks for no placement, and interaction is then read on every span from t0;
PLtop is the variant that reads it at tau_hi alone. BAND removes BE and PL together. SEL returns every admitted region.

Arguments of evaluate(): st holds t0, mass_pi (the smaller label mass), mass_r and Pe (under the replaced law), TV (per
frozen set), Env, par (parents) and splits (keys of the cut laws); leak(key, ts) gives the (2, n) label leaks of the law
'cl' (actual), 'r' (replaced), ('F', F), ('frz', F) or ('cut', s)."""
import math
import numpy as np

from ..dense import criterion as C

REMOVALS = ['ND', 'BE', 'PL', 'PLtop', 'BAND', 'FL', 'OR', 'IN', 'CT', 'SEL']
CLAUSES = ('ND', 'BE', 'PL', 'FL', 'OR', 'IN', 'CT')


def spans(thi, t0, eps):
    """The candidate spans of the criterion; tau_hi alone where the set is empty."""
    return np.array([thi] if thi < t0 else C.span_grid(thi, t0, eps))


def lead(ok):
    """First index of the run of True values that ends the sequence; None when the last value is False."""
    if not ok[-1]: return None
    i = len(ok) - 1
    while i > 0 and ok[i - 1]: i -= 1
    return i


def evaluate(st, leak, thi, eps):
    tol = math.log1p(eps); out = dict(eps=eps, tau_hi=float(thi), t0=float(st['t0']))
    c = dict(ND=bool(st['mass_pi'] > eps), FL=bool(np.isfinite(st['Dk']) and st['Dk'] > math.log(2) + 1e-9),
             CT=not (min(st['mass_r']) > eps and st['Pe'] <= eps))
    if not (math.isfinite(thi) and thi > 0):
        c.update(BE=False, PL=False, OR=None, IN=None, INfull=None, INtop=None); out.update(c); out['notau'] = True; return out
    c['BE'] = bool(thi >= st['t0'])
    g = spans(thi, st['t0'], eps); n = len(g)
    dv = lambda k: -np.log(np.maximum(leak(k, g), 1e-300)); D = lambda k: dv(k).min(0)
    vcl, vr = dv('cl'), dv('r'); Dr = vr.min(0)
    dl = (vcl - vr).max(0); c['OR'] = bool(dl.max() <= tol); out['dlaw'] = [float(dl.min()), float(dl.max())]
    Env = tuple(st['Env']); plat = np.abs((Dr - Dr[-1]) - (math.log(thi) - np.log(g))) <= tol
    best = None; tops = {}
    for F, tv in st['TV'].items():
        gap = D(('F', F)) - Dr; ok = np.abs(gap) <= tol; tops['+'.join(F) or '-'] = float(gap[-1])
        partial = 0 < len(F) < len(Env)
        need = ok[-1] or (tv <= eps)
        frz = np.ones(n, bool)
        if partial and need: frz = np.abs(D(('frz', F)) - Dr) <= tol
        elif F and len(F) == len(Env): frz = ok
        for kind, o in (('a', ok & frz), ('b', plat & frz if tv <= eps else None)):
            if o is None: continue
            i = lead(o)
            if i is None: continue
            rank = (g[i], len([a for a in F if a in st['par']]), 0 if kind == 'b' else 1, len(F))
            if best is None or rank < best[0]: best = (rank, kind, F, i)
    c['PL'] = best is not None; out['gaps_top'] = tops; out['TV0'] = st['TV'][()]; out['Pe'] = st['Pe']
    if best: out.update(placement=best[1], F=list(best[2]), conditions=[a for a in best[2] if a in st['par']], tau_lo=float(g[best[3]]))
    if st['splits']:
        dd = np.min([(vcl - dv(('cut', s))).max(0) for s in st['splits']], axis=0)
        c['INfull'] = bool(dd.min() >= tol); c['INtop'] = bool(dd[-1] >= tol)
        c['IN'] = bool(dd[best[3]:].min() >= tol) if best else c['INfull']
        out['delta'] = [float(dd.min()), float(dd[-1])]
    else: c['IN'] = c['INfull'] = c['INtop'] = True
    out.update(c); return out


def failing(r, removed=()):
    """The clauses of one evaluation that fail, with the named removals applied."""
    need = {k: r[k] for k in CLAUSES}
    if 'PL' in removed or 'BAND' in removed: need['IN'] = r['INfull']
    if 'PLtop' in removed: need['IN'] = r['INtop']
    drop = set()
    for x in removed: drop |= set({'PLtop': ['PL'], 'BAND': ['BE', 'PL'], 'SEL': []}.get(x, [x]))
    return [k for k, v in need.items() if k not in drop and not v]


def admitted(r, removed=()):
    return not r.get('notau') and not failing(r, removed)


def select(cells, removed=()):
    """cells {region tuple: evaluation} at one tolerance -> the selected regions (sorted lists of parts)."""
    adm = [r for r, v in cells.items() if admitted(v, removed)]
    if 'SEL' in removed: return sorted(sorted(r) for r in adm)
    return sorted(sorted(r) for r in adm if not any(set(q) < set(r) for q in adm))
