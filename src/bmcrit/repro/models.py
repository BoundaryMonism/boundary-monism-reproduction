"""Reproduction checks for the criterion paper's other model families: the holder cases (Sections 3, 4.4, 5, 7 and
Table C1), the designed cases (Table 2, Figure 3b), the ferromagnetic grain (Section 8.3), the toggle switch (Section
8.4), the two objects in a bowl (Section 8.5), the disjointness constructions (Section 8.6), the minimal subject model
under the per-value reading, and both papers' figures.

Each check recomputes what is cheap from the chains and reads the rest from the stored outputs, which the recomputed
part also checks. quick=True recomputes a smaller part (for continuous integration)."""
import os, math, json, glob, time, hashlib
import numpy as np

from . import rows_edges, rows_second
from .common import Claims, load_json
from ..paths import outputs, run_dir
from .. import regress

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]


def _rnd(x, d):
    return None if x is None else round(float(x), d)


def _cmp_all(C, what, where, pairs, how):
    """pairs: list of (new, stored) dicts compared under regress.compare's rule"""
    n = 0; worst = 0.0; bad = []
    for name, new, st in pairs:
        c = regress.compare({'a': new}, {'a': st}, keys=('a',)); n += c['n']; worst = max(worst, c['max_rel'])
        if not c['pass']: bad.append('%s %s' % (name, c['mismatch'][:2]))
    known = None
    if bad and not regress.strict() and all(regress.verdicts_equal(new, st) for _, new, st in pairs):
        known = 'values differ beyond 1e-9 outside the stored runs\' machine (%s); every admission and selection is equal' % regress.env_note()
    C.add('%s (%d values)' % (what, n), where, 'max rel diff %.1e%s' % (worst, ('; FAIL ' + '; '.join(bad)) if bad else ''),
          '< 1e-9', not bad, how, known=known)


# ---------------------------------------------------------------------------------------------- holder cases
C1_ROWS = [  # case, TV0, placement; band, P_e, field removal at top, grid
    ('fixed bowl', '0', ('F', [], [0.128, 622.8]), '0.500', '0', ['admitted'] * 5),
    ('strong tilt 1e-6', '0.996', (None, (2.752, -2.303), None), '0.0018', '2.303', ['band'] * 5),
    ('strong tilt 1e-3', '0.496', (None, (0.090, 1.572), None), '0.252', '-1.572', ['band'] * 5),
    ('strong tilt 30', '4e-6', ('L', [], [24.59, 326.5]), '0.500', '-0.420', ['admitted'] * 5),
    ('strong tilt 3000', '2e-8', ('F', [], [0.104, 503.3]), '0.500', '-0.005', ['admitted'] * 5),
    ('weak tilt 1e-6', '0.316', ('F', ['t'], [0.126, 661.3]), '0.342', '0.059', ['admitted'] * 5),
    ('two-tilt', '0.2929', ('L', ['t'], [53.79, 343.49]), '0.3535', '-0.369', ['admitted'] * 5),
    ('trap 1e-6', '1.000', (None, (18.26, -2.303), None), '0.000', '2.303', ['band'] * 5),
    ('trap 1e-3', '1.000', (None, (11.36, -2.303), None), '0.000', '2.303', ['band'] * 5),
    ('fixed trap', None, None, None, None, ['degenerate'] * 5),
    ('flame fixed', '0', ('F', [], [1.635, 9.115]), '0.141', '0', ['tau_hi < edge', 'admitted', 'admitted', 'admitted', 'degenerate']),
    ('flame supply', '0.0053', ('L', [], [3.06, 8.52]), '0.065', '0.274', ['tau_hi < edge', 'own return', 'own return', 'degenerate', 'degenerate']),
    ('bound pair', '0', ('L', [], [4.945, 5.820]), '0.375', '0', ['tau_hi < edge', 'tau_hi < edge', 'admitted', 'admitted', 'admitted']),
]
QUICK_HOLDERS = ['fixed bowl', 'strong tilt 30', 'flame supply', 'bound pair']


def _num_ok(got, paper):
    """got matches a printed value: same digits after rounding; 'Ne-k' forms compare the leading digit and exponent"""
    if got is None: return False
    if 'e' in paper:
        m, ex = paper.split('e'); return abs(got) > 0 and round(got / 10 ** int(ex)) == int(m)
    d = len(paper.split('.')[1]) if '.' in paper else 0
    return round(got, d) == round(float(paper), d) or (float(paper) == 0 and abs(got) < 10 ** -(d + 3))


def holders(log=print, quick=False):
    from ..dense import stable
    C = Claims('criterion: holder cases')
    names = QUICK_HOLDERS if quick else None
    t = time.time(); r = stable.regenerate(names, log=lambda *a: None)
    log('  regenerated %d holder cases in 80-digit arithmetic (%.0f s)' % (len(names or stable.CASES), time.time() - t))
    st = load_json('criterion', 'holders', 'records.json')
    keep = lambda recs: [x for x in recs if names is None or x['case'] in names]
    _cmp_all(C, 'regenerated holder records equal the stored run', 'Table C1 (source run)',
             [('records', keep(r['records']), keep(st))], 'recomputed')
    if not quick:
        _cmp_all(C, 'Figure 2 curves and the 120-digit check equal the stored run', 'Figure 2; Appendix D.1',
                 [('curves', r['curves'], load_json('criterion', 'holders', 'curves.json')),
                  ('meta', r['meta'], load_json('criterion', 'holders', 'precision_check.json'))], 'recomputed')
    recs = st                                   # every row below is read from the stored records, which the above checks
    by = {(x['case'], x['eps']): x for x in recs}
    for case, tv, pl, pe, fr, grid in C1_ROWS:
        how = 'recomputed' if (names is None or case in names) else 'stored'
        x = by[(case, 0.05)]
        got = [_verdict(by[(case, e)]) for e in GRID]
        C.add('%s: verdicts at the five grid tolerances' % case, 'Table C1', ' / '.join(got), ' / '.join(grid), got == grid, how)
        if tv is None: continue
        C.add('%s: TV of the parents (no frozen set)' % case, 'Table C1', '%.3g' % x['TV0'], tv, _num_ok(x['TV0'], tv), how)
        C.add('%s: P_e under pi_r' % case, 'Table C1', '%.4g' % x['P_e'], pe, _num_ok(x['P_e'], pe), how)
        C.add('%s: field removal at the top' % case, 'Table C1', '%.4g' % x['field_removal_top'], fr, _num_ok(x['field_removal_top'], fr), how)
        kind, F, band = pl
        if kind is None:
            fz, av = F; gt = x['gaps_top']; fk = [k for k in gt if k != '-'][0]
            ok = x['band'] is None and _num_ok(gt[fk], '%.3f' % fz if fz < 10 else '%.2f' % fz) and _num_ok(gt['-'], '%.3f' % av)
            C.add('%s: no placement (frozen and averaged misses at the top)' % case, 'Table C1',
                  'band %s; frozen %.4g, averaged %.4g' % (x['band'], gt[fk], gt['-']), 'none; frozen %s, averaged %s' % F, ok, how)
        else:
            okb = x['band'] is not None and all(_num_ok(a, '%s' % b) for a, b in zip(x['band'], band))
            okp = x['placement'] == kind and x['conditions'] == F
            C.add('%s: placement; band' % case, 'Table C1', '(%s)%s; [%.4g, %.4g]' % (
                'a' if x['placement'] == 'F' else 'b', ',' + ','.join(x['conditions']) if x['conditions'] else '', *x['band']),
                '(%s)%s; [%s, %s]' % ('a' if kind == 'F' else 'b', ',' + ','.join(F) if F else '', *band), okb and okp, how)
    # max Delta_law: zero for every case but the flame drawing its supply, read per value
    z = all(abs(by[(c, 0.05)]['dlaw'][1]) < 1e-9 for c, *_ in C1_ROWS if c not in ('fixed trap', 'flame supply'))
    C.add('max Delta_law is 0 for every holder case except the flame drawing its supply', 'Table C1', 'yes' if z else 'no', 'yes', z, 'stored')
    fl = load_json('criterion', 'per-value-evaluation', 'local.flame.json')['flame_loop']['dlaw']['0.05']['CR2'][1]
    C.num('flame drawing its supply: max Delta_law (per value, eps = 0.05)', 'Table C1; Section 5.1', fl, '0.320', 'stored')
    tt = by[('two-tilt', 0.05)]['TVF']['t']
    C.add('two-tilt ball: gate with the slow tilt frozen', 'Appendix C.1', '%.2g' % tt, '4.6e-06', round(tt, 7) == 4.6e-6, 'stored')
    b = by[('strong tilt 1e-6', 0.05)]['tau_hi']
    C.add('strong slow tilt: tau_hi at eps = 0.05', 'Section 4.4', '%.3g' % b, '5.0e4', round(b, -3) == 50000, 'stored')
    fq = by[('fixed bowl', 0.05)]['full']; tex = min(1 / v['l1'] for v in fq)
    C.add('fixed bowl: mean exit time', 'Section 3', '%.3g' % tex, 'about 1.1e4', round(tex, -3) == 11000, 'stored')
    g = by[('weak tilt 1e-6', 0.05)]['gaps_top']['t']
    C.add('weak slow tilt: frozen-law gap at the top', 'Section 4.4', '%.1g' % g, '8e-5', _num_ok(abs(g), '8e-5'), 'stored')
    g = by[('strong tilt 30', 0.05)]['gaps_top']
    C.add('fast tilt: misses of the averaged and frozen laws at the top', 'Section 4.4', '%.2f, %.2f' % (g['-'], g['t']),
          '0.42, -1.56', (round(g['-'], 2), round(g['t'], 2)) == (0.42, -1.56), 'stored')
    from . import rows_criterion_a; rows_criterion_a.holders(C, quick)
    return C


def _verdict(x):
    v = x['verdict']
    return 'band' if v == 'no placement at tau_hi' else v


# ---------------------------------------------------------------------------------------------- designed cases
TABLE2 = [('Slaved unit', 'M4_slaved', 'u1 u2 u3', '0.0226', '0.0379', '0.60', [0.0226, 0.0379]),
          ('Follower of a driver block', 'N2_follower', 'u1 u2 u3', '0.0325', '0.0336', '0.97', [0.0325, 0.0336]),
          ('Weak follower of a driver block', 'N2b_follower_weak', 'u1 u2 u3', '0.1257', '0.1213', '1.04', None)]
FIG3B = [('Fed three-spin unit', 'M4_fed_rs2', 'u1 u2 u3', [[0.005, 0.499]]), ('Unit in a reacting loop', 'M4_loop', 'u1 u2 u3', []),
         ('Slaved unit', 'M4_slaved', 'u1 u2 u3', [[0.0226, 0.0379]]), ('Follower of a moving block', 'M3_follower', 'm1 m2', []),
         ('Four-spin holder block', 'M3_follower', 'h1 h2 h3 h4', [[0.0090, 0.4935]]),
         ('Independent four-spin block', 'M2_Jp0', 'a1 a2 a3 a4', [[0.0090, 0.4935]]),
         ('Recorder, reacting environment', 'A2', 'B', []), ('Six-spin block', 'P1_blocks', 'a1 a2 a3 a4 a5 a6', [[0.005, 0.499]]),
         ('Three-spin block', 'P1_blocks', 'b1 b2 b3', [[0.1209, 0.499]]), ('Modulated three-spin unit', 'P2_modulated', 'u1 u2 u3', [[0.0065, 0.499]]),
         ('Five-spin loop', 'N1_loop', 'u1 u2 u3 u4 u5', []), ('Follower, driver block', 'N2_follower', 'u1 u2 u3', [[0.0325, 0.0336]]),
         ('Weak follower, driver block', 'N2b_follower_weak', 'u1 u2 u3', [])]


def designed(log=print, quick=False):
    from ..dense import criterion as DC, rows as R
    C = Claims('criterion: designed cases')
    st = {(x['case'], x['region']): x for x in load_json('criterion', 'designed', 'rows.json')}
    rows = [r for r in R.ROWS if (r[1], r[2]) in {(c, g) for _, c, g, *_ in TABLE2}] if quick else None
    t = time.time(); new = DC.run_designed(intervals=True, rows=rows)
    log('  recomputed %d designed rows with admission intervals (%.0f s)' % (len(new), time.time() - t))
    _cmp_all(C, 'recomputed designed rows equal the stored run', 'Table 2; Appendix C.2 (source run)',
             [(x['case'], x, st[(x['case'], x['region'])]) for x in new], 'recomputed')
    for name, case, reg, ee, pe, ratio, iv in TABLE2:
        x = st[(case, reg)]; p = x['by_eps'][2]['P_e']           # P_e under pi_r (eps-independent)
        C.num('%s: entry tolerance e^{-D_cl(t0)}' % name, 'Table 2', x['eps_entry'], ee, 'recomputed')
        C.num('%s: P_e under pi_r' % name, 'Table 2', p, pe, 'recomputed')
        C.num('%s: ratio' % name, 'Table 2', x['eps_entry'] / p, ratio, 'recomputed')
        got = x['admission_intervals']
        ok = (not got) if iv is None else (len(got) == 1 and [round(a, 4) for a in got[0]] == iv)
        C.add('%s: admitted on' % name, 'Table 2', '[%.4f, %.4f)' % tuple(got[0]) if got else 'never',
              '[%s, %s)' % tuple(iv) if iv else 'never', ok, 'recomputed')
    if not quick:
        bad = []
        for name, case, reg, iv in FIG3B:
            got = [[round(a, 4), round(b, 4)] for a, b in st[(case, reg)]['admission_intervals']]
            if got != iv: bad.append('%s %s vs %s' % (name, got, iv))
        C.add('Figure 3b: designed rows\' admission intervals equal the plotted bars (13 rows)', 'Figure 3b',
              'all equal' if not bad else '; '.join(bad), 'as plotted', not bad, 'recomputed')
    from . import rows_criterion_a; rows_criterion_a.designed(C, quick)
    return C


# ---------------------------------------------------------------------------------------------- grain
def grain(log=print, quick=False):
    from ..grain import grain as G, analytic_cw as A
    from ..spins import engine as E
    C = Claims('criterion: ferromagnetic grain')
    spot = ['G_N4_J3', 'U_N4'] if quick else ['G_N4_J3', 'G_N6_J3', 'G_N6_J1', 'U_N6', 'X_N4']
    pairs = []; t = time.time()
    for n in spot:
        r = E.jsonable(G.run_arm(n)); r.pop('_outdir', None); E._CURVES.clear()
        pairs.append((n, r['items'], load_json('criterion', 'grain', 'arm_%s.json' % n)['items']))
    log('  recomputed grain arms %s (%.0f s)' % (', '.join(spot), time.time() - t))
    _cmp_all(C, 'recomputed grain arms equal the stored run', 'Section 8.3 (source run)', pairs, 'recomputed')
    arms = {}
    for p in glob.glob(outputs('criterion', 'grain', 'arm_*.json')):
        d = json.load(open(p)); arms[d['arm']] = d
    M = lambda n: arms[n]['items']['grain|M']
    for J, b in ((1.5, '0.115'), (2.0, '0.327'), (3.0, '0.809')):
        C.num('mean-field barrier per spin at beta J = %g' % J, 'Section 8.3', A.g_mf(J)[1], b, 'recomputed')
    xs, ys = [], []
    for J in (1.5, 2.0, 3.0):
        for N in (4, 6, 8, 10):
            n = 'G_N%d_J%g' % (N, J)
            xs.append(A.quantities(N, J)['barrier']); ys.append(M(n)['summary']['window']['D_k'])
    C.num('pooled slope of the gap degree on the barrier (N = 4 to 10, beta J = 1.5, 2, 3)', 'Section 8.3; Figure 4a',
          float(np.polyfit(xs, ys, 1)[0]), '0.862', 'stored')
    ratios = []
    for n, d in arms.items():
        if not n.startswith('G_') or ':' in n or d['params']['J'] < 1.5 or 'grain|M' not in d['items']: continue
        em = M(n)['eps_min_scan']
        if em and em > 0.005 * 1.0001: ratios.append(em / math.exp(-M(n)['summary']['window']['D_k']))
    C.add('finest admitted tolerance over e^{-d_k}, where above the scan floor', 'Section 8.3; Figure 4b',
          '%.2f to %.2f (%d grains)' % (min(ratios), max(ratios), len(ratios)), '0.54 to 0.78',
          round(min(ratios), 2) == 0.54 and round(max(ratios), 2) == 0.78, 'stored')
    worst = max(abs(c['got'] / c['want'] - 1) for a in ('analytic_1', 'analytic_2', 'analytic_3')
                for c in load_json('criterion', 'grain', a + '.json')['checks'] if 't_L' in c['name'])
    C.add('label-mode relaxation time against the exact lumped chain (largest relative difference)', 'Section 8.3',
          '%.1e' % worst, '1.6e-11', '%.1e' % worst == '1.6e-11', 'stored')
    gaps = [min(x[0] for x in M('G_N%d_J3' % N)['delta_per_split']['0.01'].values()) for N in (4, 10)]
    C.add('weakest split\'s interaction gap at the band\'s lower edge, beta J = 3, N = 4 and 10', 'Section 8.3',
          '%.2f, %.2f' % tuple(gaps), '2.00, 1.38', [round(g, 2) for g in gaps] == [2.00, 1.38], 'stored')
    # composition: the whole grain admitted wherever its band opens; no proper subset admitted; nothing for J <= 0.5
    whole_ok = True; subs_adm = []; weak_adm = []; cnt = {}
    for n, d in arms.items():
        J = d['params'].get('J')
        for key, it in d['items'].items():
            for e in GRID:
                v = it['grid'][str(e)]
                if key == 'grain|M' and n.startswith('G_') and J >= 1.5 and v.get('band') and not v['admitted']: whole_ok = False
                if key == 'grain|M' and n.startswith('G_') and J <= 0.5 and v['admitted']: weak_adm.append((n, e))
                if key.startswith('sub'):
                    if v['admitted']: subs_adm.append((n, key, e))
                    if J >= 1.5:                      # ordered grains
                        c = 'own return' if 'own return' in v['why'] else ('band' if v['why'] == 'tau_hi < t0' else v['why'])
                        cnt[c] = cnt.get(c, 0) + 1
    C.add('beta J >= 1.5: the whole grain is admitted wherever its band opens', 'Section 8.3', 'yes' if whole_ok else 'no', 'yes', whole_ok, 'stored')
    C.add('no proper subset admitted at a grid tolerance', 'Section 8.3', '%d admitted' % len(subs_adm), 'none', not subs_adm, 'stored')
    C.add('ordered grains (beta J >= 1.5): subsets excluded by own return and by an empty band (grid verdicts)', 'Section 8.3',
          '%d own return, %d empty band' % (cnt.get('own return', 0), cnt.get('band', 0)), '140 own return, 130 empty band',
          (cnt.get('own return'), cnt.get('band')) == (140, 130), 'stored')
    C.add('beta J in {0.1, 0.5}: nothing admitted', 'Section 8.3', '%d admitted' % len(weak_adm), 'none', not weak_adm, 'stored')
    dk0 = [arms['U_N%d' % N]['items']['grain|M']['summary']['window']['D_k'] for N in (2, 4, 6, 8, 10)]
    C.add('coupling removed: gap degree ln 2 exactly', 'Section 8.3', '%.15f' % max(abs(x - math.log(2)) for x in dk0) + ' off',
          'ln 2', max(abs(x - math.log(2)) for x in dk0) < 1e-12, 'stored')
    return C


def _mf_barrier(A, J):
    return A.g_mf(J)


# ---------------------------------------------------------------------------------------------- toggle switch
def toggle(log=print, quick=False):
    from ..toggle import score as S, rerun, tail
    from ..toggle.compat import curve_rule
    C = Claims('criterion: toggle switch')
    t = time.time(); pairs = []
    for R, lab, reg in ([('R2', 'LU', 'U')] if quick else [('R2', 'LU', 'U'), ('R1', 'LO', 'OU+U+V'), ('R1', 'LU', 'U+V+OU+OV')]):
        with curve_rule():
            new = json.loads(json.dumps(rerun.u_stats(R, lab, reg), default=float))
        pairs.append(('%s %s %s' % (R, lab, reg), new, load_json('criterion', 'toggle', 'stats_%s_%s_%s.json' % (R, lab, reg))))
    log('  recomputed %d region statistics (%.0f s)' % (len(pairs), time.time() - t))
    # R1's regions have nearly degenerate fast operator modes; their eigenvalues come from an iterative eigensolver
    # with a random start, so the statistics vary by a few 1e-6 relative from run to run; the verdicts are equal
    worst = 0.0; bad = []; n = 0
    for name, a_, b_ in pairs:
        c = regress.compare({'s': a_}, {'s': b_}, keys=('s',)); n += c['n']; worst = max(worst, c['max_rel'])
        if c['mismatch'] or c['max_rel'] > 1e-4: bad.append(name)
    C.add('recomputed region statistics equal the stored run (%d values)' % n, 'Section 8.4 (source run)',
          'max rel diff %.1e%s' % (worst, ('; FAIL ' + ', '.join(bad)) if bad else ''), '< 1e-4, verdicts equal (iterative eigensolver)', not bad, 'recomputed')
    t = time.time(); tl = tail.masses()
    log('  recomputed the stationary laws of R1 and R2 (%.0f s)' % (time.time() - t))
    for R, cap, t70 in (('R1', '7.8e-9', '9.9e-6'), ('R2', '6.5e-10', '9.6e-7')):
        C.add('%s: stationary mass at the copy-number cap' % R, 'Section 8.4; Appendix D.4', '%.1e' % tl[R]['mass_at_cap'],
              cap, '%.1e' % tl[R]['mass_at_cap'] == '%.1e' % float(cap), 'recomputed')
        C.add('%s: stationary mass at 70 copies or more' % R, 'Appendix D.4', '%.1e' % tl[R]['mass_70_or_more'],
              t70, '%.1e' % tl[R]['mass_70_or_more'] == '%.1e' % float(t70), 'recomputed')
    u = S.score(outputs('criterion', 'toggle'))
    cnt = lambda lab: (sum(x['agree'] for x in u if x['label'] in lab), sum(1 for x in u if x['label'] in lab))
    for lab, paper, where in ((('LU', 'LO'), '122 of 140', 'Section 8.4'), (('LU',), '48 of 60', 'Section 8.4'),
                              (('LO',), '74 of 80', 'Section 8.4'), (('L1',), '8 of 20', 'Appendix C.4'),
                              (('L1', 'LU', 'LO'), '130 of 160', 'Appendix C.4')):
        a, n = cnt(lab); C.add('scored verdicts agreeing with the expected answers, %s' % '+'.join(lab), where, '%d of %d' % (a, n), paper,
                               '%d of %d' % (a, n) == paper, 'stored')
    sel = {}
    for f in glob.glob(outputs('criterion', 'toggle', 'eval_R*_L[UO]_*.json')):
        d = json.load(open(f))
        for g in d['grid']:
            if g['admitted']: sel.setdefault((d['regime'], d['label'], g['eps']), []).append(d['region'])
    def minimal(rs): return sorted(r for r in rs if not any(set(o.split('+')) < set(r.split('+')) for o in rs))
    got = {k: minimal(v) for k, v in sel.items()}
    want = {**{('R1', 'LU', e): ['U+V+OU+OV'] for e in GRID}, **{('R1', 'LO', e): ['U+V+OU+OV'] for e in (0.05, 0.1, 0.2)},
            ('R2', 'LU', 0.2): ['U+V+OU+OV']}
    norm = {k: ['+'.join(sorted(r.split('+'))) for r in v] for k, v in got.items()}
    wn = {k: ['+'.join(sorted(r.split('+'))) for r in v] for k, v in want.items()}
    C.add('selections under L_U and L_O (the whole switch where any)', 'Section 8.4; Figure 5b',
          '; '.join('%s %s %g' % k for k in sorted(norm)), '; '.join('%s %s %g' % k for k in sorted(wn)), norm == wn, 'stored')
    margins = []; other = []
    for f in glob.glob(outputs('criterion', 'toggle', 'eval_R*_L[UO]_*.json')):
        d = json.load(open(f))
        if len(d['region'].split('+')) == 4: continue
        for g in d['grid']:
            k = (d['regime'], d['label'], g['eps'])
            if wn.get(k) and 'own return' in g['why'] and g.get('dlaw'):
                margins.append(g['dlaw'][1] - math.log(1 + g['eps']))
            elif wn.get(k): other.append((d['regime'], d['label'], '+'.join(sorted(d['region'].split('+'))), g['eps'], g['why'].split(';')[0].split(' (')[0]))
    C.add('proper sub-regions containing the core fail own return where the whole switch is selected, by',
          'Section 8.4', '%.2f to %.1f nats (%d)' % (min(margins), max(margins), len(margins)), '1.08 to about 10 nats',
          round(min(margins), 2) == 1.08 and 9 <= max(margins) <= 11, 'stored')
    empty = [('R1', 'LO', r, e, 'tau_hi < t0') for r in ('OU+V', 'OU+OV+V') for e in (0.05, 0.1)]
    C.add('the proper sub-regions there not excluded by own return: {O_U, V} and {O_U, V, O_V} under L_O in R1 at 0.05 and 0.1, by an empty band',
          'Section 8.4', '; '.join('%s %g %s' % (r, e, w) for _, _, r, e, w in sorted(other)),
          '; '.join('%s %g %s' % (r, e, w) for _, _, r, e, w in sorted(empty)), sorted(other) == sorted(empty), 'stored')
    from . import rows_criterion_a; rows_criterion_a.toggle(C, quick)
    return C


# ---------------------------------------------------------------------------------------------- two objects
def two_objects(log=print, quick=False):
    from ..two_objects import evaluate as V, predictions as PR
    from .. import units
    C = Claims('criterion: two objects in a bowl')
    names = sorted(os.path.basename(f)[5:-5] for f in glob.glob(outputs('criterion', 'two-objects', 'eval_*.json')))
    ev = {n: load_json('criterion', 'two-objects', 'eval_%s.json' % n) for n in names}
    t = time.time(); pairs = []
    for n in (['F1_well'] if quick else names):
        r = json.loads(json.dumps(V.run_case(n), default=float))
        pairs.append((n, {k: r[k] for k in ('grid', 'intervals', 'static')}, {k: ev[n][k] for k in ('grid', 'intervals', 'static')}))
    log('  re-evaluated %d cases from the stored propagations (%.0f s)' % (len(pairs), time.time() - t))
    _cmp_all(C, 'verdicts, selections and intervals re-evaluated from the stored propagations equal the stored run',
             'Section 8.5 (source run)', pairs, 'recomputed from stored propagations')
    t = time.time(); spots = ['F1_well'] if quick else ['F1_well', 'M_ballcoh']; pairs = []
    for s in spots:
        a, b = s.split('_')
        pairs.append((s, units.run_bb(a, b, name='bb_' + s)['regions'], load_json('criterion', 'two-objects', 'units', 'bb_%s.json' % s)['regions']))
    log('  propagated the chain afresh for %s (%.0f s)' % (', '.join(spots), time.time() - t))
    _cmp_all(C, 'fresh propagations of the actual, replaced and cut laws equal the stored ones (per-value re-decision)',
             'Section 8.5', pairs, 'recomputed')
    sc = PR.score(ev)
    C.add('selections matching the predictions (labels x settings x grid tolerances)', 'Section 8.5',
          '%d of %d' % (sc['sel_hits'], sc['cells']), '45 of 45', (sc['sel_hits'], sc['cells']) == (45, 45), 'stored')
    C.add('named fixed conditions matching the predictions', 'Section 8.5', '%d of %d' % (sc['cond_hits'], sc['cond_n']),
          '36 of 45', (sc['cond_hits'], sc['cond_n']) == (36, 45), 'stored')
    C.add('admission intervals matching the predictions', 'Section 8.5', '%d of %d' % (sc['int_hits'], sc['int_n']),
          '8 of 9', (sc['int_hits'], sc['int_n']) == (8, 9), 'stored')
    C.add('no selected region holds both pairs', 'Section 8.5', '%d' % len(sc['both']), 'none', not sc['both'], 'stored')
    mt = [g['selected'] for g in ev['M_well']['grid'].values()]
    C.add('moving tilt: the ball\'s place with the tilt is selected', 'Section 8.5', str(mt[0]), "['X+T'] at every tolerance",
          all(s == ['X+T'] for s in mt), 'stored')
    return C


# ---------------------------------------------------------------------------------------------- disjointness
def disjointness(log=print, quick=False):
    from ..disjoint import run as D
    from ..spins import engine as E
    C = Claims('criterion: disjointness')
    st = {a: load_json('criterion', 'disjointness', 'arm_%s.json' % a) for a in D.ARMS}
    t = time.time()
    r = E.jsonable(D.run_arm('VD_2.2', D.ARMS['VD_2.2'], not quick, write=False)); E._CURVES.clear()
    pairs = [('VD_2.2', {k: r[k] for k in r if k in ('primary', 'sweep')}, {k: st['VD_2.2'][k] for k in r if k in ('primary', 'sweep')})]
    if not quick:
        r = E.jsonable(D.run_arm('UE_0.0005', D.ARMS['UE_0.0005'], False, write=False, eps_list=E.GRID)); E._CURVES.clear()
        g = {x['eps']: x for x in st['UE_0.0005']['primary']['by_eps']}
        pairs.append(('UE_0.0005 grid', [x for x in r['primary']['by_eps']], [g[e] for e in E.GRID]))
    log('  recomputed %d disjointness arms (%.0f s)' % (len(pairs), time.time() - t))
    _cmp_all(C, 'recomputed constructions equal the stored run', 'Section 8.6 (source run)', pairs, 'recomputed')
    tri = True; unions = True
    for a in ('UE_0.5', 'UE_0.01', 'UE_0.0005'):
        for x in st[a]['primary']['by_eps']:
            regs = {s[1] for s in x['selected']}
            if regs - {'U'}: tri = False                  # part U is the triangle {u1, u2, u3}
            if any('E' in s[1].split('+') for s in x['selected']): unions = False
    C.add('triangle beside an unrelated bit: the triangle is the only region selected (every eps and label)', 'Section 8.6',
          'yes' if tri else 'no', 'yes', tri, 'stored')
    C.add('no union of the triangle with the bit is selected', 'Section 8.6', 'yes' if unions else 'no', 'yes', unions, 'stored')
    ov = []
    for d in st['UE_0.0005'].get('sweep', []):
        for x in d.get('by_eps', []):
            if x['overlaps']: ov.append(x['eps'])
    C.add('bit fused into a part with one triangle spin, slowest bit: overlapping selections at eps', 'Section 8.6; Figure 6b',
          '%.3f to %.3f' % (min(ov), max(ov)) if ov else 'none', '0.062 to 0.249',
          bool(ov) and (round(min(ov), 3), round(max(ov), 3)) == (0.062, 0.249), 'stored')
    vd = all(not x['selected'] for a in ('VD_2.2', 'VD_30', 'VD_200') for x in st[a]['primary']['by_eps'])
    C.add('three free spins: nothing selected', 'Section 8.6', 'none' if vd else 'some', 'none', vd, 'stored')
    return C


# ---------------------------------------------------------------------------------------------- minimal subject model
def subject_toy(log=print, quick=False):
    C = Claims('criterion: minimal subject model under the per-value reading')
    U = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(outputs('criterion', 'subject-toy', 'units', '*.json'))}
    same = True; n = 0
    for u, d in U.items():
        for e, x in d['decisions']['CR'].items():
            y = d['decisions']['CR2'][e]; n += 1
            if any(x.get(k) != y.get(k) for k in ('own_return', 'interaction')): same = False
        for e, x in d['regression_CR_vs_stored'].items():
            for a, b in ((x['dlaw_stored'], x['dlaw_CR']), (x['delta_stored'], x['delta_CR'])):
                if a is not None and b is not None and np.max(np.abs(np.array(a) - np.array(b))) > 1e-6: same = False
    C.add('own return and interaction unchanged under the per-value reading; earlier values reproduced (%d decisions)' % n,
          'per-value evaluation', 'unchanged' if same else 'changed', 'unchanged', same, 'stored')
    if not quick:
        from ..subject_toy import model as toy9
        here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'subject_toy')
        P = dict(toy9.BASE, **json.load(open(os.path.join(here, 'design.json'))))
        t = time.time(); Q, G, ex = toy9.build(P, 'track'); pi = toy9.stationary(Q)
        pi = pi[0] if isinstance(pi, tuple) else pi
        log('  recomputed the minimal subject model\'s stationary law (%.0f s)' % (time.time() - t))
        st = np.load(outputs('criterion', 'subject-toy', 'inputs', 'pi_toy.npy')); d = float(np.abs(pi - st).sum())
        C.add('stationary law of the minimal subject model (the per-value units\' input) equals the stored one', 'per-value evaluation',
              'L1 difference %.1e' % d, '< 1e-9', d < 1e-9, 'recomputed')
    return C


# ---------------------------------------------------------------------------------------------- figures
def _pixels(path):
    import matplotlib.image as mi
    return mi.imread(path)


def figures(log=print, quick=False, papers=('criterion', 'self_record')):
    """Every figure redrawn from the stored outputs. PASS when the plotted content (axis limits, coordinates of every
    line, marker, patch and arrow, every text) equals the published figure's; the PNG's pixels are also compared, and
    they are identical where the matplotlib build matches the one that drew the published images."""
    from ..figures.__main__ import draw
    C = Claims('figures')
    ref = load_json('figures', 'pixels.json'); cont = load_json('figures', 'content.json')
    for paper in papers:
        out = run_dir(os.path.join('figures', paper)); t = time.time(); fp = {}
        files = draw(paper, out, fp)
        log('  drew %d %s figures (%.0f s)' % (len(files), paper, time.time() - t))
        for f in files:
            b = os.path.basename(f); px = _pixels(f)
            same_px = hashlib.sha256(np.ascontiguousarray(px).tobytes()).hexdigest() == ref[paper][b]['sha256']
            same_c = fp.get(b) == cont[paper][b]
            got = 'pixel-identical' if same_px else ('same content; pixels differ (renderer build)' if same_c else 'content differs')
            C.add('%s, %s' % (paper.replace('_', '-'), b[:-4]), 'Figure %s' % b[3], got, 'the published image', same_c, 'recomputed')
    return C


# ---------------------------------------------------------------------------------------------- Appendix D
def numerics(log=print, quick=False):
    """Appendix D: closure-curve monotonicity, floor sensitivity and the designed cases' band-top ratio recomputed
    from the stored outputs (and, in the full run, from the holder and designed chains); Table D2, the lower-edge
    controls, the span cap and the second engine's counts read from the stored outputs of those computations."""
    from .. import numerics as N
    C = Claims('criterion: numerics')
    st = N.stored()
    t = time.time()
    r = N.tables(recompute=not quick, log=log)
    log('  floor and %d closure curves (%.0f s)' % (len(r['monotone']), time.time() - t))
    how = 'recomputed from the stored outputs' if quick else 'recomputed from the stored outputs and the chains'
    # (b) closure curves
    mono = dict(st['monotone']); mono.update(r['monotone'])
    _cmp_all(C, 'closure-curve statistics equal the stored run', 'Appendix D.2 (source run)',
             [(k, r['monotone'][k], st['monotone'][k]) for k in r['monotone']], how)
    bad = [k for k, v in mono.items() if v['rel_largest_rise'] > 1e-6 or any(c > 1 for c in v['crossings'].values())]
    C.add('closure curves with no rise above 1e-6 relative and at most one crossing of each grid level', 'Appendix D.2; Section 3.1',
          '%d of %d' % (len(mono) - len(bad), len(mono)), '93 of 93', len(mono) == 93 and not bad,
          how + ('' if not quick else '; %d holder and designed curves from the stored run' % (len(mono) - len(r['monotone']))))
    # (a) floor
    fl = r['floor']
    same = all(fl[k]['n_admitted'] == st['floor'][k]['n_admitted'] and len(fl[k]['lost_ln4']) == len(st['floor'][k]['lost_ln4'])
               and len(fl[k]['lost_ln10']) == len(st['floor'][k]['lost_ln10']) for k in fl if k != 'disjoint')
    C.add('admissions per family and admissions lost at ln 4 and ln 10 equal the stored run', 'Appendix D.4 (source run)',
          'equal' if same else 'differ', 'equal', same, 'recomputed from the stored outputs')
    l4 = fl['grain']['lost_ln4']
    ok4 = len(l4) == 2 and all(x['case'].endswith('_J1') and x['eps'] == 0.2 for x in l4) and \
        sum(len(f['lost_ln4']) for f in fl.values()) == 2
    C.add('floor ln 4: admissions removed', 'Appendix D.4', '%d (%s)' % (sum(len(f['lost_ln4']) for f in fl.values()),
          ', '.join('%s at %g' % (x['case'], x['eps']) for x in l4)), '2, both grains at beta J = 1 and eps = 0.2', ok4,
          'recomputed from the stored outputs')
    g10 = fl['grain']['lost_ln10']
    okg = len(g10) == 17 and all(int(x['case'].split('_J')[1].replace('p', '.').split('.')[0] or 0) <= 2 for x in g10)
    C.add('floor ln 10: grain admissions removed (beta J <= 2)', 'Appendix D.4', len(g10), 17, okg, 'recomputed from the stored outputs')
    t10 = fl['toggle']['lost_ln10']
    okt = bool(t10) and all(x['case'].startswith('R2') and x['eps'] == 0.2 for x in t10)
    C.add('floor ln 10: toggle switch admissions removed', 'Appendix D.4', sorted({'%s at %g' % (x['case'], x['eps']) for x in t10}),
          'R2 at 0.2 (the selection there)', okt, 'recomputed from the stored outputs')
    others = {k: len(fl[k]['lost_ln10']) for k in ('textbook', 'two objects', 'regulator', 'holders', 'disjoint')}
    C.add('floor ln 10: no admission lost on the textbook cases, two objects, regulator, holder cases, disjointness',
          'Appendix D.4', sum(others.values()), 0, not any(others.values()), 'recomputed from the stored outputs')
    dr = st['floor']['designed rows']
    C.add('floor ln 10: designed cases, admissions removed (the three-spin block at 0.2)', 'Appendix D.4', len(dr['lost_ln10']), 1,
          len(dr['lost_ln10']) == 1, 'stored')
    # (c) designed ratio
    d = r.get('designed') or st['designed']
    if 'designed' in r:
        _cmp_all(C, 'designed-case ratios equal the stored run', 'Section 3.2 (source run)', [('designed', r['designed']['rows'], st['designed']['rows'])], 'recomputed')
    lo, hi = d['ratio_range']
    C.add('designed cases: tau_hi / (t_exit ln(1/(1-eps))) at eps = 0.05', 'Section 3.2', '%.2f to %.2f' % (lo, hi), '0.53 to 2.00',
          (round(lo, 2), round(hi, 2)) == (0.53, 2.00), 'recomputed' if 'designed' in r else 'stored')
    # Table D2
    q = [json.loads(l) for l in open(outputs('criterion', 'numerics', 'qsd_compare.jsonl'))]
    rt = [x['ratio_texit'] for x in q if x.get('ratio_texit')]
    C.add('ratio of projected to full-chain exit time, range', 'Section 3.2; Table D2', '%.3g to %.3g' % (min(rt), max(rt)),
          '0.024 to 1.67', ('%.2g' % min(rt), '%.3g' % max(rt)) == ('0.024', '1.67'), 'stored')
    qr = load_json('criterion', 'numerics', 'qsd_regulator.json')['design']['regions']['B+R+Y+Sg']
    ratios = [1 / x['l1'] / (1 / f['runs'][0]['lam']) for x, f in zip(qr['per_value'], load_json('criterion', 'numerics', 'qsd_regulator.json')['design']['full'])]
    C.add('regulator, selected region: exit-time ratio (broken value; intact value)', 'Table D2',
          '%.2f; %.2f' % (ratios[1], ratios[0]), '1.00; 0.69', ('%.2f' % ratios[1], '%.2f' % ratios[0]) == ('1.00', '0.69'), 'stored')
    # lower-edge controls
    b = load_json('criterion', 'numerics', 't0_control_ball.json')
    adm = lambda case: all(x['adm_full'] for x in b if x['case'] == case)
    emp = lambda case: not any(x['adm_full'] for x in b if x['case'] == case)
    ok = all(adm(c) for c in ('fixed bowl', 'strong tilt 30', 'strong tilt 3000')) and emp('weak tilt 1e-6') and emp('two-tilt')
    t0w = [x['t0_full'] for x in b if x['case'] == 'weak tilt 1e-6'][0]; t0t = [x['t0_full'] for x in b if x['case'] == 'two-tilt'][0]
    C.add('lower edge from the full killed chain: fixed bowl and fast tilts admitted, weak slow tilt and two-tilt ball empty',
          'Appendix D.3', 'yes' if ok else 'no', 'yes', ok, 'stored')
    C.add('full-chain lower edge, weak slow tilt and two-tilt ball', 'Appendix D.3; Section 3.2', '%.2g; %.2g' % (t0w, t0t),
          '1.7e4; 9.7e3', ('%.2g' % t0w, '%.2g' % t0t) == ('1.7e+04', '9.7e+03'), 'stored')
    g = load_json('criterion', 'numerics', 't0_control_grain.json')
    nch = sum(x['adm_proj'] != x['adm_full'] for x in g); nwh = sum(x['why_proj'] != x['why_full'] for x in g)
    C.add('grain subsets under the full-chain lower edge: verdicts, admissions changed, deciding clause changed', 'Appendix D.3',
          [len(g), nch, nwh], [300, 0, 23], [len(g), nch, nwh] == [300, 0, 23], 'stored')
    # span cap
    cs = load_json('criterion', 'numerics', 'cap_sensitivity.json')
    same_v = all(x['cap400']['why'] == x['other']['why'] and x['cap400']['cond'] == x['other']['cond'] for v in cs['diffs'].values() for x in v)
    mv = max(abs(x['other']['band'][0] / x['cap400']['band'][0] - 1) for v in cs['diffs'].values() for x in v)
    got = [len(cs['results']['400']),
           cs['cap_binds_at_400'] if isinstance(cs['cap_binds_at_400'], int) else len(cs['cap_binds_at_400']),
           len(cs['diffs']['200']), len(cs['diffs']['800'])]
    C.add('span cap: evaluations, cap binds at 400, band ends moved at 200 and at 800', 'Appendix D.4', got, [137, 12, 5, 2],
          got == [137, 12, 5, 2], 'stored')
    C.add('span caps 200 and 800: verdicts and fixed conditions unchanged; largest move of a band\'s lower end', 'Appendix D.4',
          'unchanged; %.1f%%' % (100 * mv), 'unchanged; about 3%', same_v and mv < 0.04, 'stored')
    se = load_json('criterion', 'numerics', 'second_engine_counts.json')
    tie = se['carried_disagreements']['tie_rule_undecided']
    C.add('second engine: verdicts and values recomputed; disagreements from tied frozen sets', 'Section 8.9; Appendix D.5',
          [se['carried']['recomputed'], len(tie)], [51, 2], [se['carried']['recomputed'], len(tie)] == [51, 2],
          'stored')
    rows_edges.numerics(C, quick)
    from . import rows_criterion_a; rows_criterion_a.numerics(C, quick)
    rows_second.numerics(C, quick)
    return C


# ---------------------------------------------------------------------------------------------- redundant controllers
def redundancy(log=print, quick=False):
    """Section 8.7's second redundancy model: a plant X held by two integral controllers U1 and U2 (leaky, with equal
    or unequal gains, or pure). Selections from the stored per-region outputs; one region recomputed from the chain
    (two in the full run)."""
    from .. import units
    from .common import stored_units, selections
    C = Claims('criterion: redundant controllers')
    U = stored_units('criterion', 'redundancy')
    todo = ['redund:int.dup:X+U1+U2'] + ([] if quick else ['redund:leak.single:X+D'])
    pairs = []
    for u in todo:
        fam, a, reg = u.split(':'); t = time.time()
        r = units.run_unit(u, chain=units.setup(fam, a), log=lambda *x: None)
        pairs.append((u, r['rows'], U[u.replace(':', '_')]['rows']))
        log('  recomputed %s (%.0f s)' % (u, time.time() - t))
    _cmp_all(C, 'recomputed regions equal the stored outputs', 'Section 8.7 (source run)', pairs, 'recomputed')
    E = [0.01, 0.05, 0.1]
    def sel(arm):
        pre = 'redund_%s_' % arm
        return selections({k[len(pre):]: v['rows']['CR2'] for k, v in U.items() if k.startswith(pre)}, E)
    fmt = lambda s: '; '.join('%g: %s' % (e, '/'.join(s[e]) or 'none') for e in E)
    for arm, what in (('leak.dup', 'two leaky integral controllers, equal gains'), ('leak.asym', 'two leaky integral controllers, unequal gains')):
        s = sel(arm); want = {0.01: s[0.01], 0.05: ['X+U1+U2'], 0.1: ['X+U1+U2']}
        C.add('%s: {X, U1, U2} selected at 0.05 and 0.1' % what, 'Section 8.7', fmt(s), '0.05: X+U1+U2; 0.1: X+U1+U2',
              s[0.05] == ['X+U1+U2'] and s[0.1] == ['X+U1+U2'], 'stored')
        one = [k for k in U if k.startswith('redund_%s_' % arm) and k.split('_')[-1] in ('X+U1', 'X+U2')]
        fails = all(any(x['why'] == 'own return' for x in U[k]['rows']['CR2'] if x['eps'] in (0.05, 0.1)) for k in one)
        C.add('%s: each one-copy region fails own return' % what, 'Section 8.7', 'yes' if fails else 'no', 'yes', fails, 'stored')
    s = sel('int.dup')
    pair = {x['eps']: x for x in U['redund_int.dup_X+U1+U2']['rows']['CR2']}
    ok = not any(s[e] for e in E) and all(pair[e]['why'] == 'tau_hi < t0' for e in E)
    C.add('two pure integral controllers: nothing selected; the pair\'s lower edge lies above tau_hi', 'Section 8.7',
          fmt(s) + '; pair: ' + ', '.join(sorted({pair[e]['why'] for e in E})), 'none; tau_hi < t0', ok, 'stored')
    return C


# ---------------------------------------------------------------------------------------------- Markov blankets
def blankets(log=print, quick=False):
    """Section 9 and Appendix E.5: flow-dependence partitions of the regulator and its error-size variant under three
    translations, and the stationary condition. Recomputed from the chains (the regulator only, in the quick run) and
    compared with the stored outputs."""
    from ..regulator import blankets as BL
    C = Claims('criterion: Markov blankets')
    st = {a: load_json('criterion', 'regulator', 'region_set', '%s.blanket.json' % a)['blanket'] for a in ('design', 'err_lo')}
    pairs = []
    for a in (('design',) if quick else ('design', 'err_lo')):
        t = time.time(); r = BL.run(a, log=lambda *x: None); pairs.append((a, r, st[a]))
        log('  recomputed the %s blanket comparison (%.0f s)' % (a, time.time() - t))
    _cmp_all(C, 'recomputed partitions and conditional informations equal the stored outputs', 'Appendix E.5 (source run)', pairs, 'recomputed')
    d, e = st['design'], st['err_lo']
    key = lambda p: json.dumps(p['roles'], sort_keys=True)
    sd, se = {key(p) for p in d['T1']['partitions']}, {key(p) for p in e['T1']['partitions']}
    C.add('T1: admissible partitions, regulator and error-size variant', 'Section 9; Appendix E.5', [len(sd), len(se)], [94, 138],
          [len(sd), len(se)] == [94, 138], 'stored; regulator recomputed')
    C.add('T1: the regulator\'s partitions are a subset of the variant\'s; partitions admissible only for the variant', 'Appendix E.5',
          '%s; %d' % ('subset' if sd <= se else 'not a subset', len(se - sd)), 'subset; 44', sd <= se and len(se - sd) == 44, 'stored')
    same2 = {key(p) for p in d['T2']['partitions']} == {key(p) for p in e['T2']['partitions']}
    same3 = {key(p) for p in d['T3']['partitions']} == {key(p) for p in e['T3']['partitions']}
    C.add('T2 and T3: both admit the same partitions', 'Appendix E.5', '%d (%s); %d (%s)' % (d['T2']['n'], 'same' if same2 else 'differ',
          d['T3']['n'], 'same' if same3 else 'differ'), '82 (same); 38 (same)', same2 and same3 and (d['T2']['n'], d['T3']['n']) == (82, 38), 'stored')
    mx = [max(p['cmi'] for T in ('T1', 'T2', 'T3') for p in x[T]['partitions']) for x in (d, e)]
    C.add('stationary condition: largest conditional mutual information (nats), regulator and variant', 'Appendix E.5',
          '%.3f; %.3f' % tuple(mx), 'at most 0.003; 0.009', mx[0] <= 0.0035 and mx[1] <= 0.0095 and '%.3f' % mx[1] == '0.009', 'stored')
    allci = all(all(p['ci'].values()) for x in (d, e) for T in ('T1', 'T2', 'T3') for p in x[T]['partitions'])
    C.add('every flow-valid partition meets the stationary condition at each grid eps', 'Section 9; Appendix E.5',
          'yes' if allci else 'no', 'yes', allci, 'stored')
    C.add('T1 graph equals the graph read by hand from the model', 'Appendix E.5 (source run)', d['T1_matches_hand'] and e['T1_matches_hand'],
          True, d['T1_matches_hand'] and e['T1_matches_hand'], 'stored')
    return C
