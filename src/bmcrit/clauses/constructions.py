"""The constructions with overlapping regions: six-site paths with a barrier between two wells (label: which well),
and binary or three-level helpers that read a core and modulate its barrier. F1 and F2: one core with two helpers (F2
also has a helper of the opposite sign). F4: two cores sharing one binary helper. SC: two cores sharing a three-level
record. V1 and V2: one core with one helper."""
import math

from ..spins import engine as E


def _sat(name, h, kind='helper'):
    return dict(name=name, kind=kind, h=h, gam=1.0, perr=0.02)


ONE_CORE = {
    'F1': dict(k0=0.0005, k1=0.002, sats=[_sat('A', 0.08), _sat('B', 0.08)]),
    'F2': dict(k0=0.001, k1=0.001, sats=[_sat('A', 0.08), _sat('B', 0.08), _sat('O', 0.04, 'anti')]),
    'V1': dict(k0=1.0, k1=1.0, sats=[_sat('A', 0.1)]),
    'V2': dict(k0=0.001, k1=0.001, sats=[_sat('A', 0.02)]),
}
SHARED_RECORD = dict(k=(0.00340586, 0.00387546), levels=3, h=0.315924, gam=15.969, perr=0.0500507, s2=0.975355)


def one_core(name):
    """Core K on sites 0..5, label [K >= 3], hops at rate 1 and the barrier hop 2-3 at k0 (out of 0) and k1 (out of 1),
    times e^-h for each helper agreeing with the label and e^h otherwise (the reverse for a helper of kind 'anti').
    A helper moves to the label at gam and away at gam * perr."""
    p = ONE_CORE[name]; sats = p['sats']
    atoms = ['K'] + [s['name'] for s in sats]; sizes = dict(K=6, **{s['name']: 2 for s in sats})

    def mv(d):
        out = []; x = d['K']; L = int(x >= 3)
        for y in (x - 1, x + 1):
            if not 0 <= y < 6: continue
            if {x, y} == {2, 3}:
                r = p['k0'] if x == 2 else p['k1']
                for s in sats:
                    sign = -1.0 if s['kind'] == 'helper' else 1.0
                    r *= math.exp(sign * s['h']) if d[s['name']] == L else math.exp(-sign * s['h'])
            else:
                r = 1.0
            nd = dict(d); nd['K'] = y; out.append((nd, r))
        for s in sats:
            nm = s['name']
            r = s['gam'] if d[nm] != L else s['gam'] * s['perr']
            nd = dict(d); nd[nm] = 1 - d[nm]; out.append((nd, r))
        return out
    return E.make_chain(name, atoms, sizes, mv, p)


def shared_helper():
    """F4: two cores and one binary helper H that rises while either core is at the barrier."""
    k, h, gam, pe = 0.002, 0.3, 5.0, 0.05

    def mv(d):
        out = []
        for K in ('K1', 'K2'):
            x = d[K]
            for y in (x - 1, x + 1):
                if not 0 <= y < 6: continue
                r = k * math.exp(-h if d['H'] == 1 else h) if {x, y} == {2, 3} else 1.0
                nd = dict(d); nd[K] = y; out.append((nd, r))
        dg = d['K1'] in (2, 3) or d['K2'] in (2, 3)
        nd = dict(d); nd['H'] = 1 - d['H']
        out.append((nd, gam * ((1 if dg else pe) if d['H'] == 0 else (pe if dg else 1))))
        return out
    return E.make_chain('F4', ['K1', 'K2', 'H'], dict(K1=6, K2=6, H=2), mv, {})


def shared_record():
    """SC: two cores and one three-level record H that steps up while a core is at the barrier and down otherwise."""
    p = SHARED_RECORD; lv = p['levels']

    def mv(d):
        out = []
        phi = 2.0 * d['H'] / (lv - 1) - 1.0
        for j, K in ((0, 'K1'), (1, 'K2')):
            x = d[K]
            for y in (x - 1, x + 1):
                if not 0 <= y < 6: continue
                r = p['k'][j] * math.exp(-p['h'] * phi) if {x, y} == {2, 3} else 1.0
                nd = dict(d); nd[K] = y; out.append((nd, r))
        u = p['perr'] + (1 - p['perr']) * max(float(d['K1'] in (2, 3)), p['s2'] * float(d['K2'] in (2, 3)))
        if d['H'] < lv - 1:
            nd = dict(d); nd['H'] = d['H'] + 1; out.append((nd, p['gam'] * u))
        if d['H'] > 0:
            nd = dict(d); nd['H'] = d['H'] - 1; out.append((nd, p['gam'] * (1 - u)))
        return out
    return E.make_chain('SC', ['K1', 'K2', 'H'], dict(K1=6, K2=6, H=lv), mv, p)


def chain_of(row):
    """(chain, label array, core part, declared parts) of a construction's row."""
    base, _, side = row.partition('-')
    if base in ONE_CORE:
        ch, core = one_core(base), 'K'
    else:
        ch, core = (shared_helper() if base == 'F4' else shared_record()), {'L1': 'K1', 'L2': 'K2'}[side]
    lab = E.label_array(ch, lambda d: int(d[core] >= 3))
    return ch, lab, core, {a: [a] for a in ch['atoms']}
