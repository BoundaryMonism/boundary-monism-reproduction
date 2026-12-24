"""Reproduction checks for the criterion paper (A Dynamical Criterion for Individuation in Markov Chains).

textbook()   Table 4: the textbook cases' verdicts, admission intervals, placements and agreement with the expected
             answers. The barrier and Hasselmann chains are propagated and evaluated afresh; the slaving chains (1,800
             states, about an hour of propagation each) are evaluated afresh from their stored propagations, with one
             direct propagation checking the stored curves.
regulator()  Section 8.7 and Appendix E: the selection among the 64 regions containing B in the regulator and its two
             variants, and Table E1. A subset of regions is recomputed from the chain; the rest is read from the stored
             unit outputs, which the recomputed subset also checks.
"""
import math, time
import numpy as np

from . import rows_edges
from .common import Claims, load_json, stored_units, selections
from ..paths import outputs
from .. import regress
from . import rows_criterion_b

GRID5 = [0.01, 0.02, 0.05, 0.1, 0.2]

# Table 4 as printed: case, row label, region, admitted on the grid, interval, placement and fixed conditions
# (one pair for every grid tolerance, or a dict by tolerance)
A_ = ('a', ['B'])
TABLE4 = [
    ('A1', 'Barrier, slow', 'X', GRID5, [0.005, 0.499], A_),
    ('A2', 'Barrier, intermediate, gamma = sqrt(mu+ mu-)', 'X', GRID5, [0.005, 0.499], A_),
    ('A2b', 'Barrier, intermediate, gamma = mu-/4', 'X', GRID5, [0.005, 0.499], A_),
    ('A3', 'Barrier, resonant', 'X', GRID5, [0.005, 0.499],
     {0.01: ('b', []), 0.02: ('b', []), 0.05: A_, 0.1: A_, 0.2: A_}),
    ('A4', 'Barrier, average barrier', 'X', GRID5, [0.005, 0.499],
     {0.01: ('b', []), 0.02: ('a', []), 0.05: ('a', []), 0.1: ('a', []), 0.2: ('a', [])}),
    ('H1', 'Hasselmann', 'Y', GRID5, [0.0071, 0.499], ('b', [])),
    ('S1F', 'Slaving, driver flips within the label time; follower alone', 'F', [], None, None),
    ('S1F', 'Slaving, driver flips within the label time; follower with driver', 'F+D', GRID5, [0.0079, 0.366], None),
    ('S1D', 'Slaving, driver flips within the label time; driver', 'D', GRID5, [0.0054, 0.499], ('a', [])),
    ('S2F', 'Slaving, fast follower; follower alone', 'F', [], None, None),
    ('S2F', 'Slaving, fast follower; follower with driver', 'F+D', GRID5, [0.005, 0.366], None),
    ('S2D', 'Slaving, fast follower; driver', 'D', GRID5, [0.005, 0.499], ('a', [])),
]
AGREE = {'A1': 10, 'A2': 0, 'A2b': 0, 'A3': 10, 'A4': 10, 'H1': 10, 'S1F': 13, 'S1D': 10, 'S2F': 15, 'S2D': 10}
CASES = ['A1', 'A2', 'A2b', 'A3', 'A4', 'H1', 'S1F', 'S1D', 'S2F', 'S2D']
FRESH = ['A1', 'A2', 'A2b', 'A3', 'A4', 'H1']           # propagated here
STORED_PROP = ['S1F', 'S1D', 'S2F', 'S2D']             # evaluated here from stored propagations


def score(case, ev):
    """Agreement with the expected answers at the five grid tolerances: each scored region's admission and the case's
    selection (the scoring rule of Section 8.2). ev: run_eval output."""
    from ..textbook import cases as K
    regs = ev['regions']; sc = {'+'.join(k): v for k, v in K.SCORED[case].items()}
    adm = {r: [g['admitted'] for g in d['grid']] for r, d in regs.items()}
    exp = {}
    for r, rule in sc.items():
        if rule == 'T1': exp[r] = [(g['tau_hi'] >= regs[r]['window']['t_f']) and (regs[r]['mass_pi'] > g['eps']) for g in regs[r]['grid']]
        elif rule in ('T2', 'T3'): exp[r] = [False] * 5
    n = agree = 0
    for r in exp:
        for i in range(5): n += 1; agree += exp[r][i] == adm[r][i]
    names = list(regs); core = names[0]
    for i in range(5):
        a = [r for r in names if adm[r][i]]
        s = [r for r in a if not any(set(o.split('+')) < set(r.split('+')) for o in a)]
        n += 1
        if case.startswith('S') and case.endswith('F'): agree += s == (['F+D'] if exp['F+D'][i] else [])
        else: agree += (core in s) == exp[core][i]
    return agree, n


def _drop_p3(ev):
    for d in ev['regions'].values():
        for g in d['grid']: g.pop('p3', None)
    return ev


def textbook(log=print, quick=False):
    from ..textbook import engine as T
    C = Claims('criterion: textbook cases'); evs = {}
    fresh = ['A1'] if quick else FRESH; from_curves = [] if quick else STORED_PROP
    t = time.time(); cv = T.make_curves(fresh, log=lambda *a: None)
    for n in fresh: evs[n] = T.run_eval(n, cv[n], p3=False, log=lambda *a: None)
    log('  propagated and evaluated %s (%.0f s)' % (', '.join(fresh), time.time() - t))
    for n in CASES:
        if n not in fresh + from_curves: evs[n] = load_json('criterion', 'textbook', 'eval_%s.json' % n)
    t = time.time()
    for n in from_curves:
        evs[n] = T.run_eval(n, T.load_curves(outputs('criterion', 'textbook', 'curves_%s.npz' % n)), p3=False, log=lambda *a: None)
    if from_curves: log('  evaluated the slaving cases from stored propagations (%.0f s)' % (time.time() - t))
    # the recomputed evaluations against the stored ones
    worst = dict(n=0, max_rel=0.0, ok=True, verdicts=True)
    for n in fresh + from_curves:
        a, b = _drop_p3(dict(evs[n])), _drop_p3(load_json('criterion', 'textbook', 'eval_%s.json' % n))
        r = regress.compare(a, b, keys=('regions',))
        worst['n'] += r['n']; worst['max_rel'] = max(worst['max_rel'], r['max_rel']); worst['ok'] &= r['pass']
        worst['verdicts'] &= not r['mismatch'] and regress.verdicts_equal(a['regions'], b['regions'])
    known = None if regress.strict() or not worst['verdicts'] else \
        'values differ beyond 1e-9 outside the stored runs\' machine (%s); every verdict is equal' % regress.env_note()
    C.add('recomputed textbook verdicts and values (%s) equal the stored run (%d values)' % (', '.join(fresh + from_curves), worst['n']), 'Table 4 (source run)',
          'max rel diff %.1e' % worst['max_rel'], '< 1e-9', worst['ok'], 'recomputed', known=known)
    # one direct propagation of a slaving chain against its stored curve
    if quick: return _table4(C, evs, quick)
    t = time.time(); cs = T.build_case('S1F'); B = T.build_region(cs, ('F', 'D'))
    curves = T.load_curves(outputs('criterion', 'textbook', 'curves_S1F.npz'))
    cl = T.Curve(*curves['cl']['P1']); th = cl.tau_hi(0.05)
    d_direct = -math.log(max(T.direct_leaks(T.full_blocks(cs['Q'], B), th)))
    dev = abs(cl.D(th) - d_direct) / math.log(1.05)
    C.add('slaving chain: stored closure exponent at tau_hi(0.05) against a direct propagation', 'Appendix D',
          'difference %.1e of ln(1+eps)' % dev, '< 1e-6', dev < 1e-6, 'recomputed (%.0f s)' % (time.time() - t))
    return _table4(C, evs, quick)


def _table4(C, evs, quick):
    how = lambda case: 'stored' if quick and case != 'A1' else 'recomputed'
    # Table 4 rows
    for case, label, reg, grid, interval, place in TABLE4:
        ev = evs[case]['regions'][reg]
        got = [g['eps'] for g in ev['grid'] if g['admitted']]
        C.add('%s: {%s} admitted at' % (label, ', '.join(reg.split('+'))), 'Table 4', _grid_txt(got), _grid_txt(grid),
              got == grid, how(case))
        if interval:
            segs = ev['intervals_P1']
            ok = len(segs) == 1 and all(round(x, _dec(p)) == p for x, p in zip(segs[0], interval))
            C.add('%s: admission interval' % label, 'Table 4', '[%.4g, %.4g)' % tuple(segs[0]) if len(segs) == 1 else segs,
                  '[%s, %s)' % tuple(interval), ok, how(case))
        elif reg in ('F',):
            C.add('%s: admission interval' % label, 'Table 4', ev['intervals_P1'] or 'none', 'none', not ev['intervals_P1'], how(case))
        if place:
            pl = {g['eps']: (g.get('placement'), g.get('conditions')) for g in ev['grid'] if g['admitted']}
            want = place if isinstance(place, dict) else {e: place for e in grid}
            ok = all(pl.get(e) == (p, c) for e, (p, c) in want.items())
            C.add('%s: placement; fixed conditions' % label, 'Table 4', _pl_txt(pl), _pl_txt(want), ok, how(case))
    tot = 0
    for case in CASES:
        a, n = score(case, evs[case]); tot += a
        C.add('agreement with expected answers, %s' % case, 'Table 4', '%d of %d' % (a, n), '%d of %d' % (AGREE[case], n),
              a == AGREE[case], how(case))
    C.add('total agreement', 'Section 8.2; Table 4', '%d of 110' % tot, '88 of 110', tot == 88, 'stored' if quick else 'recomputed')
    rows_edges.textbook(C, quick)
    from . import rows_criterion_a; rows_criterion_a.textbook(C, quick, evs)
    return C


def _dec(p):
    s = repr(p); return len(s.split('.')[1]) if '.' in s else 0


def _grid_txt(g):
    if g == GRID5: return 'all five'
    return ', '.join('%g' % e for e in g) if g else 'none'


def _pl_txt(pl):
    out = []
    for e in sorted(pl):
        p, c = pl[e]; out.append('%g:(%s)%s' % (e, p, ','.join(c) if c else '-'))
    return ' '.join(out)


# ---------------------------------------------------------------------------------------------- the regulator
ARMS = {'design': 'regulator', 'err_lo': 'error-size variant', 'oracle': 'oracle variant'}
EPS3 = [0.01, 0.05, 0.1]
CANON = ['B', 'R', 'Y', 'Sg', 'I', 'D', 'C']
SIZES = dict(B=10, R=9, Y=5, Sg=3, I=2, D=9, C=2)
SELECTED = {'design': 'B+R+Y+Sg', 'err_lo': 'B+R+Y', 'oracle': 'B+R+Y'}
# Table E1 as printed (codes at 0.01 / 0.05 / 0.1); D is the disturbance W
E1 = {
    'B': ('OR OR OR', 'OR OR OR', 'OR OR OR'), 'B+D': ('BE OR OR',) * 3, 'B+R': ('OR OR OR',) * 3, 'B+Sg': ('OR OR OR',) * 3,
    'B+Y': ('OR OR OR',) * 3, 'B+R+D': ('BE OR OR',) * 3, 'B+R+Sg': ('OR OR OR', 'BE OR OR', 'OR OR OR'),
    'B+R+Y': ('OR OR OR', 'sel sel sel', 'sel sel sel'), 'B+Sg+D': ('BE OR OR',) * 3, 'B+Y+D': ('BE OR OR',) * 3,
    'B+Y+Sg': ('OR OR OR',) * 3, 'B+R+Sg+D': ('BE OR OR',) * 3, 'B+R+Y+D': ('BE OR OR', 'BE IN IN', 'BE IN IN'),
    'B+R+Y+Sg': ('sel sel sel', 'BE adm adm', 'adm adm adm'), 'B+Y+Sg+D': ('BE OR OR',) * 3,
    'B+R+Y+Sg+D': ('BE IN IN', 'BE adm IN', 'BE IN IN'),
}
RECOMPUTE = ['loopv2:design:B+R+Y+Sg+I', 'regfull:design:B+R+Sg+D']
SMALL_IC = 1500        # regions holding I or C whose projected chain has at most this many states are recomputed


def all_regions():
    rest = ['R', 'Y', 'Sg', 'I', 'D', 'C']
    return ['+'.join(['B'] + [p for k, p in enumerate(rest) if (m >> k) & 1]) for m in range(64)]


def canon(reg): return '+'.join(p for p in CANON if p in reg.split('+'))


def nstates(reg): return int(np.prod([SIZES[p] for p in reg.split('+')]))


def regulator(log=print, quick=False):
    from .. import units
    C = Claims('criterion: regulator')
    U = stored_units('criterion', 'regulator')
    # recompute a subset (design arm, one chain and one stationary law)
    t = time.time(); ch = units.stationary_for(units.setup('loopv2', 'design'))
    log('  built the regulator chain and its stationary law (%.0f s)' % (time.time() - t))
    ic = [r for r in all_regions() if ('I' in r or 'C' in r) and nstates(r) <= SMALL_IC]
    n_val = 0; worst = 0.0; t0w = 0.0; bad = []
    for u in ([] if quick else RECOMPUTE):
        t = time.time(); r = units.run_unit(u, chain=ch, log=lambda *a: None)
        cmp = regress.compare(r, U[u.replace(':', '_')]); worst = max(worst, cmp['max_rel']); n_val += cmp['n']
        t0w = max(t0w, cmp.get('t0_max_rel', 0.0))
        if not cmp['pass']: bad.append(u)
        log('  recomputed %s (%.0f s): %s' % (u, time.time() - t, 'matches stored' if cmp['pass'] else cmp))
    t = time.time()
    for reg in ic:
        r = units.run_unit('regfull:design:' + reg, chain=ch, log=lambda *a: None)
        st = load_json('criterion', 'regulator', 'region_set', 'design.region.%s.json' % canon(reg))['rows']
        keys = ('eps', 'admitted', 'why', 'tau_hi', 't0')
        cmp = regress.compare({'rows': [{k: x.get(k) for k in keys} for x in r['rows']['CR2']]},
                              {'rows': [{k: x.get(k) for k in keys} for x in st]})
        worst = max(worst, cmp['max_rel']); n_val += cmp['n']; t0w = max(t0w, cmp.get('t0_max_rel', 0.0))
        if not cmp['pass']: bad.append(reg)
    log('  recomputed %d regions holding I or C (%.0f s)' % (len(ic), time.time() - t))
    C.add('recomputed regions equal the stored outputs (%d units and %d regions holding I or C, %d values)'
          % (0 if quick else len(RECOMPUTE), len(ic), n_val), 'Section 8.7; Table E1',
          'max rel diff %.1e (lower edges t0: %.1e)%s' % (worst, t0w, (' FAIL ' + ', '.join(bad)) if bad else ''),
          '< 1e-9 (t0: < 1e-6)', not bad, 'recomputed')
    # every region containing B, per arm, from the stored outputs
    for arm, nm in ARMS.items():
        rows = {}
        for k, v in U.items():
            for fam in ('loopv2', 'regfull'):
                pre = '%s_%s_' % (fam, arm)
                if k.startswith(pre) and not k[len(pre):].startswith(('noisy', 'clear')):
                    rows[canon(k[len(pre):])] = v['rows']['CR2']
        n_crit = len(rows); n_band = 0; missing = []; bound_ok = True
        for reg in all_regions():
            c = canon(reg)
            if c in rows: continue
            try:
                st = load_json('criterion', 'regulator', 'region_set', '%s.region.%s.json' % (arm, c))['rows']
            except FileNotFoundError:
                missing.append(c); continue
            # the band is read alike under both readings; these regions are excluded by tau_hi < t0
            rows[c] = st; n_band += 1
            bound_ok &= all(x['why'] == 'tau_hi < t0' and x['t0'] >= 1000 * (1 - regress.REL_T0) for x in st)   # to the eigensolver's accuracy
        sel = selections(rows, EPS3)
        # the regions not computed hold I or C and contain the arm's selection, which is admitted at every eps
        cover = all(('I' in m or 'C' in m) and set(SELECTED[arm].split('+')) <= set(m.split('+')) for m in missing)
        # n_band regions from the full region set, plus {B, R, Y, Sigma, I} among the criterion's units
        n_ic = n_band + 1
        bound_ok &= all(x['why'] == 'tau_hi < t0' for x in rows['B+R+Y+Sg+I'])
        C.add('%s: regions holding I or C excluded by tau_hi < t0 with t0 >= 1000' % nm, 'Section 8.7; Appendix E.3',
              '%d computed and excluded; %d decided by the bound' % (n_ic, len(missing)),
              '45 computed and excluded; 3 decided by the bound', bound_ok and len(missing) == 3 and cover and n_ic == 45, 'stored')
        want = {e: [SELECTED[arm]] for e in EPS3}
        C.add('%s: selection among the 64 regions containing B' % nm, 'Section 8.7; Figure 7b',
              '; '.join('%g: %s' % (e, _regs(sel[e])) for e in EPS3), '; '.join('%g: %s' % (e, _regs(want[e])) for e in EPS3),
              sel == want and len(rows) + len(missing) == 64, 'stored')
        # Table E1
        ok = True; diffs = []
        for i, (reg, codes) in enumerate(E1.items()):
            got = ' '.join(_code(x, reg, sel) for x in rows[reg])
            want_ = codes[list(ARMS).index(arm)]
            if got != want_: ok = False; diffs.append('%s %s vs %s' % (reg, got, want_))
        C.add('%s: Table E1 column (16 regions x 3 tolerances)' % nm, 'Table E1', 'all equal' if ok else '; '.join(diffs),
              'as printed', ok, 'stored')
    # numbers for the selected region and the error-size variant
    d = {r['eps']: r for r in U['loopv2_design_B+R+Y+Sg']['rows']['CR2']}
    for e, thi in zip(EPS3, ('5.20', '28.16', '60.26')):
        C.num('regulator: band top tau_hi at eps = %g' % e, 'Appendix E.1', d[e]['tau_hi'], thi, 'stored')
    C.num('regulator {B, R, Y, Sigma}: lower edge t0', 'Appendix E.2', d[0.05]['t0'], '2.902', 'stored')
    for e, a, b in zip(EPS3, ('0.0007', '0.0104', '0.0287'), ('3.56', '3.21', '2.80')):
        C.num('regulator {B, R, Y, Sigma}: largest Delta_law at eps = %g' % e, 'Section 8.7; Appendix E.2', d[e]['dlaw'][1], a, 'stored')
        C.add('regulator {B, R, Y, Sigma}: smallest interaction gap at eps = %g' % e, 'Section 8.7; Appendix E.2',
              round(d[e]['delta'][0], 4), 'at least ' + b, round(d[e]['delta'][0], 2) == float(b), 'stored')
    conds = {e: (d[e]['placement'], sorted(d[e]['conditions'])) for e in EPS3}
    want = {0.01: ('a', ['C', 'D', 'I']), 0.05: ('a', ['D', 'I']), 0.1: ('a', ['D'])}
    C.add('regulator {B, R, Y, Sigma}: placement and frozen parents', 'Appendix E.2', str(conds), str(want), conds == want, 'stored')
    e2 = {r['eps']: r for r in U['loopv2_err_lo_B+R+Y']['rows']['CR2']}
    for e, a in zip(EPS3, ('0.0025', '0.016', '0.038')):
        C.num('error-size variant {B, R, Y}: largest Delta_law at eps = %g' % e, 'Section 8.7; Appendix E.2', e2[e]['dlaw'][1], a, 'stored')
    w5 = {r['eps']: r for r in U['regfull_err_lo_B+R+Y+Sg+D']['rows']['CR2']}[0.05]
    C.num('error-size variant {B, R, Y, Sigma, W}: interaction gap at eps = 0.05', 'Appendix E.3', w5['delta'][0], '0.0513', 'stored')
    w4 = {r['eps']: r for r in U['regfull_err_lo_B+R+Y+D']['rows']['CR2']}[0.05]
    C.num('error-size variant {B, R, Y, W}: interaction fails by', 'Appendix E.3', math.log(1.05) - w4['delta'][0], '0.0095', 'stored')
    rows_criterion_b.regulator(C, quick)
    return C


def _regs(rs): return ', '.join('{' + ', '.join(_PN.get(p, p) for p in r.split('+')) + '}' for r in rs) or 'none'


_PN = {'Sg': 'Sigma', 'D': 'W'}


def _code(x, reg, sel):
    if x.get('admitted'): return 'sel' if reg in sel[x['eps']] else 'adm'
    w = x.get('why')
    return {'own return': 'OR', 'interaction': 'IN'}.get(w, 'BE' if w in ('tau_hi < t0', 'no candidate range', 'no placement at tau_hi') else w)
