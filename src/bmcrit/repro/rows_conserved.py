"""Checks for the criterion paper's Appendix F (exactly conserved labels). Recomputes the cases (quick: the interlock
and the shielded guard), compares them with the stored outputs, and compares every number, table entry and verdict the
appendix prints for them."""
import json, math
import numpy as np

from .common import Claims, load_json
from .supplements import _equal
from ..conserved import run as R, models as M
from ..conserved.criterion import evaluate, direct, longrun, Region, sector_laws
from ..conserved.crosscheck import crosscheck
from ..conserved.residual import residuals, asymmetric

QUICK = ['interlock', 'guard_shielded']


def _plain(x): return json.loads(json.dumps(x, default=float))


def _moves(ch):
    """(from state, to state, rate) for every transition of the chain"""
    r, c = np.nonzero(ch.Q - np.diag(np.diag(ch.Q)))
    return [(ch.states[i], ch.states[j], ch.Q[i, j]) for i, j in zip(r, c)]


def _leaky(mk, d, S, eps):
    ch = mk(d); pi = longrun(ch.Q, np.ones(ch.N) / ch.N)
    return evaluate(ch, S, eps, pi=pi)


def conserved(log=print, quick=False):
    """Criterion paper Appendix F: the direct statement, the nearly conserved limit and the computed cases."""
    C = Claims('criterion: exactly conserved labels')
    stored = {}
    for f in R.FILES: stored.update(load_json('criterion', 'conserved', f))
    X = load_json('criterion', 'conserved', 'crosscheck.json')
    AR = load_json('criterion', 'conserved', 'asymmetric_residual.json')
    A, Z = AR['asymmetric'], AR['residual']

    # ---- recomputation
    names = QUICK if quick else list(R.CASES)
    pairs = []
    for nm in names:
        out = {}; R.run(nm, R.CASES[nm], out); log('  recomputed case %s' % nm)
        pairs.append((nm, {'rows': _plain(out[nm])}, {'rows': stored[nm]}))
    _equal(C, 'recomputed cases equal the stored ones: %d cases' % len(names), 'Appendix F.4',
           [(n, a['rows'], b['rows']) for n, a, b in pairs])
    _equal(C, 'recomputed engine cross-check equals the stored one', 'Appendix F.4',
           [('crosscheck', _plain(crosscheck(log=lambda *a: None)), X)])
    _equal(C, 'recomputed breaking rates and asymmetric switch equal the stored ones', 'Appendix F.3, F.4',
           [('residual', _plain(residuals()), Z), ('asymmetric', _plain(asymmetric()), A)])

    def yes(claim, where, ok, got=None, paper=True, how='stored'):
        C.add(claim, where, bool(ok) if got is None else got, paper, ok, how)

    eps = R.EPS
    low = [e for e in eps if e <= 0.3]
    small = ['0.01', '0.001', '0.0001']
    rows = lambda case, d, reg: stored[case]['leaky'][d]['rows'][reg]
    drows = lambda case, reg: stored[case]['direct'][reg]
    at = lambda rr, e: next(r for r in rr if r['eps'] == e)

    # ---- F.1 to F.3
    where = 'Appendix F.1, F.3'
    for nm, s in stored.items():
        yes('%s: the breaking is symmetric, w* is the default declaration (1/2, 1/2)' % nm, where,
            all(round(w, 6) == 0.5 for w in s['w_star']), got=[round(w, 6) for w in s['w_star']], paper=[0.5, 0.5])

    where = 'Appendix F.2, interaction ceiling'
    flux = at(drows('interlock', 'x+y'), 0.4)['cut_flux']['x|y']
    C.num('long-run leak of each value under the cut that randomizes the label', where, flux / 0.5, '0.5', 'stored')
    C.num('clause 5 with equal weights reads 1/4 >= (1+eps) eps/2: the flux', where, flux, '0.25', 'stored')
    C.num('ceiling: the root of (1+eps) eps/2 = flux', where, (-1 + math.sqrt(1 + 8 * flux)) / 2, '0.366', 'stored')
    w = stored['interlock']['w_star']
    below, above = direct(M.interlock(0.0), [0, 1], [0.365, 0.367], w)
    yes('clause 5 holds at eps = 0.365 and fails at 0.367', where, below['interaction'] and not above['interaction'],
        how='recomputed')

    # ---- F.4 preamble
    where = 'Appendix F.4'
    chains = {'interlock': M.interlock, 'follower': M.follower, 'guard': lambda d: M.guard(d, 1.0),
              'stuck door': M.stuck_door}
    yes('small chains computed', where, len(chains) == 4 and len(R.CASES) == 5, got=len(chains), paper=4, how='recomputed')
    C.add('region-tolerance verdicts compared with the engine', where, len(X['rows']), 18, len(X['rows']) == 18, 'stored')
    yes('all compared at d = 1e-3', where, all(r['case'].endswith('d=1e-3') for r in X['rows']))
    yes('the dense implementation agrees with the engine on every verdict', where,
        X['agree'] and all(r['engine'] == r['dense'] for r in X['rows']))
    diffs = [abs(r[a][i] - r[b]) for r in X['rows'] for a, b, i in
             [('engine_dlaw', 'dense_dlaw_max', 1), ('engine_delta', 'dense_delta_min', 0)]
             if r[a] is not None and r[b] is not None]
    yes('exponents equal to within about 1e-12 (order of magnitude of the largest difference)', where,
        math.floor(math.log10(max(diffs))) <= -12, got='%.1e' % max(diffs), paper='about 1e-12')
    yes('tolerances', where, R.EPS == [0.02, 0.05, 0.1, 0.2, 0.3, 0.4] and
        all([r['eps'] for r in rr] == R.EPS for s in stored.values() for rr in s['direct'].values()), got=R.EPS,
        paper=[0.02, 0.05, 0.1, 0.2, 0.3, 0.4])
    yes('breaking sizes', where, R.DS == [1e-1, 1e-2, 1e-3, 1e-4] and
        all(sorted(map(float, s['leaky'])) == sorted(R.DS) for s in stored.values()), got=R.DS,
        paper=[1e-1, 1e-2, 1e-3, 1e-4])
    ok = True
    for mk in chains.values():
        ch = mk(0.0)
        ok &= ch.sizes[0] == 4 and ch.names[0] == 'x' and all(ch.lab[i] == int(s[0] >= 2) for i, s in enumerate(ch.states))
        n = len(ch.sizes)      # every atom its own part: the full region has every two-way split of its atoms
        ok &= len(Region(ch, list(range(n)), np.ones(ch.N) / ch.N).cut_laws()) == 2 ** (n - 1) - 1
    yes('the label is the walker\'s half of four sites (1 when x >= 2), every atom its own part', where, ok, how='recomputed')

    # ---- Table F1
    where = 'Appendix F.4, Table F1'
    every = lambda s: {e: s for e in eps}
    upto = lambda top, s, rest=(): {e: s if e <= top else list(rest) for e in eps}
    table = [('Interlock', 'interlock', upto(0.3, ['x+y']), upto(0.3, ['x+y'])),
             ('Follower of a conserved switch', 'follower', upto(0.3, ['h+x']), upto(0.3, ['h+x'])),
             ('Guard, neutral breaking', 'guard_neutral', every(['x']), every(['x'])),
             ('Guard, shielded breaking', 'guard_shielded', every(['x']), upto(0.2, ['g+x'], ['x'])),
             ('Stuck door', 'stuck_door', every(['x']), upto(0.3, ['x+y']))]
    for label, nm, want_direct, want_limit in table:
        got = {e: stored[nm]['direct_selected'][str(e)] for e in eps}
        yes('%s: selection under Definition F3 at every tolerance' % label, where, got == want_direct,
            got=str(got), paper=str(want_direct))
        got = {d: {e: stored[nm]['leaky'][d]['selected'][str(e)] for e in eps} for d in small}
        yes('%s: selection in the limit (every d <= 1e-2) at every tolerance' % label, where,
            all(got[d] == want_limit for d in small), got=str(got['0.0001']), paper=str(want_limit))

    # ---- interlock
    where = 'Appendix F.4, interlock'
    ch0, chd = M.interlock(0.0), M.interlock(1e-3)
    mv = _moves(ch0)
    cross = [(s, t) for s, t, _ in _moves(chd) if {s[0], t[0]} == {1, 2}]
    yes('a walker on four sites, crossing between sites 1 and 2 only through the open door', where,
        ch0.sizes == [4, 2, 2] and cross and all(s[1] == 1 for s, t in cross), how='recomputed')
    yes('it steps onto site 1 or 2 from outside only while the door is shut', where,
        all(s[1] == 0 for s, t, _ in mv if s[0] in (0, 3) and t[0] in (1, 2)), how='recomputed')
    yes('the door opens only while the walker is away from both sites', where,
        all(s[0] in (0, 3) for s, t, _ in mv if s[1] == 0 and t[1] == 1), how='recomputed')
    yes('the walker never crosses: two closed classes, the label conserved', where,
        all((s[0] >= 2) == (t[0] >= 2) for s, t, _ in mv if s[1] == 0), how='recomputed')
    opened = [r for s, t, r in _moves(chd) if s[1] == 0 and t[1] == 1 and s[0] in (1, 2)]
    yes('the breaking opens the door beside the walker at rate d', where,
        opened and all(math.isclose(r, 1e-3) for r in opened), how='recomputed')
    for d, want in [('0.01', '3.04'), ('0.001', '5.32'), ('0.0001', '7.62')]:
        yes('{x} fails own return at every tolerance, d = %s' % d, where,
            all(r['why'] == 'own return' for r in rows('interlock', d, 'x')))
        C.num('{x}: max Delta_law at d = %s' % d, where, max(r['dlaw_max'] for r in rows('interlock', d, 'x')), want,
              'stored')
    for e, want in [(0.05, '2.3026'), (0.4, '0.2231')]:
        r = at(rows('interlock', '0.0001', 'x+y'), e)
        C.num('{x, y}: interaction gap at the top at eps = %g (limit)' % e, where, r['delta_top'], want, 'stored')
        f = at(drows('interlock', 'x+y'), e)['cut_flux']['x|y']
        C.num('{x, y}: the same gap as clause 5 gives it at eps = %g' % e, where,
              math.log(f / (e * min(stored['interlock']['w_star']))), want, 'stored')
    C.num('ln 10', where, math.log(10), '2.3026', 'recomputed')
    yes('the gap at eps = 0.4 is below ln 1.4: {x, y} fails interaction there', where,
        at(rows('interlock', '0.0001', 'x+y'), 0.4)['delta_top'] < math.log(1.4) and
        at(rows('interlock', '0.0001', 'x+y'), 0.4)['why'] == 'interaction')
    yes('{x, y, t} fails interaction at every tolerance: the cut that separates the tilt leaves the label conserved', where,
        all(r['why'] == 'interaction' and r['cut_flux']['x+y|t'] < 1e-12 for r in drows('interlock', 'x+y+t')) and
        all(r['why'] == 'interaction' for d in small for r in rows('interlock', d, 'x+y+t')))
    yes('Definition F3 names no fixed condition for {x, y}', where,
        all(r['conditions'] == [] for r in drows('interlock', 'x+y')))
    yes('in the limit the tilt is named at eps = 0.05 and 0.1 (and at no other), the band opening at t0', where,
        all([r['eps'] for r in rows('interlock', d, 'x+y') if r['conditions'] == ['t']] == [0.05, 0.1] and
            all(r['band'][0] == r['t0'] and r['F'] == ['t'] for r in rows('interlock', d, 'x+y') if r['conditions'])
            for d in small))

    # ---- follower
    where = 'Appendix F.4, follower'
    mv = _moves(M.follower(1e-3))
    yes('the walker crosses up only while the switch is up, down only while it is down; the switch flips at rate d', where,
        all((s[1] == 1) if t[0] == 2 else (s[1] == 0) for s, t, _ in mv if {s[0], t[0]} == {1, 2}) and
        all(math.isclose(r, 1e-3) for s, t, r in mv if s[1] != t[1]), how='recomputed')
    yes('both statements exclude {x} at every tolerance', where,
        all(not r['admitted'] for r in drows('follower', 'x')) and
        all(not r['admitted'] for d in small for r in rows('follower', d, 'x')))
    yes('Definition F3: the switch is a fixed condition of {x} for eps <= 0.3', where,
        all(at(drows('follower', 'x'), e)['conditions'] == ['h'] for e in low))
    C.num('Definition F3: the copy test\'s P_e for {x}', where, max(r['P_e'] for r in drows('follower', 'x')), '0', 'stored',
          tol=1e-12)
    yes('in the limit the band of {x} is empty for eps <= 0.3', where,
        all(at(rows('follower', d, 'x'), e)['why'] == 'no placement at tau_hi' for d in small for e in low))
    ch = M.follower(0.0)
    pi = sum(wa * p for wa, p in zip(stored['follower']['w_star'], sector_laws(ch)))
    rg = Region(ch, [0], pi); qr = rg.replaced(); pir = longrun(qr, pi)
    keep = float(rg.F_keeps(rg.F_law([1], qr, pir), [1e3]).min())     # P(label kept) over a long span, both values
    yes('the law with the switch frozen never leaks', where, abs(1 - keep) < 1e-9, how='recomputed')
    C.num('asymmetric switch (flips up at d, down at 3d): w*_0', where, A['w_star'][0], '0.75', 'stored')
    C.num('asymmetric switch: w*_1', where, A['w_star'][1], '0.25', 'stored')
    g = at(A['direct'], 0.05)['top_gap']
    C.num('asymmetric switch: clause 5 gap at the top at eps = 0.05', where, g, '2.7081', 'stored')
    C.num('ln 15', where, math.log(15), '2.7081', 'recomputed')
    lim = {d: at(v['rows'], 0.05)['delta_top'] for d, v in A['leaky'].items()}
    C.num('asymmetric switch: the limit\'s gap at the top at d = 1e-4', where, lim['0.0001'], '2.7081', 'stored')
    yes('the limit converges to the clause 5 gap', where,
        abs(lim['0.01'] - g) > abs(lim['0.001'] - g) > abs(lim['0.0001'] - g))

    # ---- guard
    where = 'Appendix F.4, guard'
    g0 = M.guard(0.0, 1.0)
    yes('the walker never crosses at d = 0', where, not any({s[0], t[0]} == {1, 2} for s, t, _ in _moves(g0)),
        how='recomputed')
    on = {s[0]: r for s, t, r in _moves(g0) if s[1] == 0 and t[1] == 1}
    yes('the guard switches on mostly while the walker stands at site 1 or 2', where,
        min(on[1], on[2]) > 10 * max(on[0], on[3]), how='recomputed')
    k = {(s[1]): r for s, t, r in _moves(M.guard(1e-3, 0.05)) if s[0] == 1 and t[0] == 2}
    kn = [r for s, t, r in _moves(M.guard(1e-3, 1.0)) if {s[0], t[0]} == {1, 2}]
    yes('neutral breaking: the walker crosses at rate d whatever the guard does', where,
        len(kn) == 4 and all(math.isclose(r, 1e-3) for r in kn), how='recomputed')
    C.num('shielded breaking: factor by which the crossing rate drops with the guard on', where, k[0] / k[1], '20', 'recomputed')
    yes('neutral breaking: cutting the guard leaves the label conserved', where,
        all(r['cut_flux']['x|g'] == 0 for r in drows('guard_neutral', 'x+g')))
    C.num('neutral breaking: residual gap of the cut', where, Z['guard_neutral']['gap_cut'], '0', 'stored', tol=1e-9)
    z = Z['guard_shielded']
    C.num('shielded breaking: breaking rate under Q', where, z['kappa'][0], '0.127', 'stored')
    C.num('shielded breaking: breaking rate under the replaced law of {x}', where, z['kappa_replaced'][0], '0.153', 'stored')
    C.num('own return\'s residual gap', where, z['gap_replaced'], '0.19', 'stored')
    C.num('ln(0.153/0.127) from the printed rates', where, math.log(0.153 / 0.127), '0.19', 'recomputed')
    top = max(r['dlaw_max'] for r in rows('guard_shielded', '0.0001', 'x'))
    C.num('the tolerance below which {x} fails own return in the limit: exp(max Delta_law) - 1 at d = 1e-4', where,
          math.expm1(top), '0.21', 'stored')
    lo, hi = _leaky(lambda d: M.guard(d, 0.05), 1e-4, [0], [0.205, 0.21])
    yes('{x} fails own return at eps = 0.205 and passes at 0.21 (d = 1e-4)', where,
        not lo['own_return'] and hi['own_return'], how='recomputed')
    yes('{x} fails own return in the limit at every computed eps < 0.21, and passes above', where,
        all(r['own_return'] == (r['eps'] > 0.21) for d in small for r in rows('guard_shielded', d, 'x')))
    C.num('cutting the guard raises the breaking rate by e^x: x', where, z['gap_cut'], '0.49', 'stored')
    yes('{x, g} passes interaction in the limit for eps <= 0.2', where,
        all(r['interaction'] for d in small for r in rows('guard_shielded', d, 'x+g') if r['eps'] <= 0.2))

    # ---- stuck door
    where = 'Appendix F.4, stuck door'
    s0, sd = M.stuck_door(0.0), M.stuck_door(1e-3)
    cross = [(s, t) for s, t, _ in _moves(sd) if {s[0], t[0]} == {1, 2}]
    yes('the walker crosses only through an open door', where, cross and all(s[1] == 1 for s, t in cross), how='recomputed')
    opening = [(s, r) for s, t, r in _moves(sd) if s[1] == 0 and t[1] == 1]
    yes('the door never opens at d = 0; at d > 0 it opens at rate d, only with the walker at site 0 or 3', where,
        not any(s[1] == 0 and t[1] == 1 for s, t, _ in _moves(s0)) and
        sorted({s[0] for s, r in opening}) == [0, 3] and all(math.isclose(r, 1e-3) for s, r in opening), how='recomputed')
    yes('Definition F3 admits {x} at every tolerance', where, all(r['admitted'] for r in drows('stuck_door', 'x')))
    yes('Definition F3: the cut of {x, y} leaves the label conserved, {x, y} fails interaction', where,
        all(r['why'] == 'interaction' and r['cut_flux']['x|y'] == 0 for r in drows('stuck_door', 'x+y')))
    z = Z['stuck_door']
    C.num('breaking rate under Q', where, z['kappa'][0], '0.109', 'stored')
    C.num('breaking rate without the door\'s reaction', where, z['kappa_replaced'][0], '0.163', 'stored')
    C.num('own return\'s residual gap', where, z['gap_replaced'], '0.405', 'stored')
    C.num('ln 1.5', where, math.log(1.5), '0.405', 'recomputed')
    C.num('the residual gap is ln 1.5: ratio of the breaking rates', where, z['kappa_replaced'][0] / z['kappa'][0], '1.5',
          'stored', tol=1e-4)
    for d, want in [('0.001', '0.401'), ('0.0001', '0.404')]:
        C.num('max Delta_law of {x} at d = %s' % d, where, max(r['dlaw_max'] for r in rows('stuck_door', d, 'x')), want,
              'stored')
    yes('above ln(1+eps) at every computed tolerance: {x} fails own return', where,
        z['gap_replaced'] > math.log(1 + max(eps)) and
        all(r['why'] == 'own return' for d in small for r in rows('stuck_door', d, 'x')))
    C.num('cutting the door raises the breaking rate by e^x: x', where, z['gap_cut'], '2.44', 'stored')
    lo, hi = _leaky(M.stuck_door, 1e-4, [0, 1], [0.36, 0.37])
    yes('{x, y} passes interaction up to the ceiling (every computed eps <= 0.3, and 0.36 but not 0.37)', where,
        all(r['interaction'] == (r['eps'] <= 0.3) for d in small for r in rows('stuck_door', d, 'x+y'))
        and lo['interaction'] and not hi['interaction'], how='recomputed')
    return C
