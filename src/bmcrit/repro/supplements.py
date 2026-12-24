"""Checks for the clause-removal runs, the measured settling times, the PCCA+ splits and the port clocks. Each recomputes
a few values from the chains, compares them with the stored outputs, and then reads every printed number from the stored
outputs."""
import math, os, time

from .common import Claims, load_json, stored_units
from .. import regress

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]


def _equal(C, what, where, pairs):
    """pairs: (name, recomputed, stored); floats under regress.compare's rule, everything else equal"""
    n = 0; worst = 0.0; bad = []
    for name, new, st in pairs:
        c = regress.compare({'a': new}, {'a': st}, keys=('a',)); n += c['n']; worst = max(worst, c['max_rel'])
        if not c['pass']: bad.append('%s %s' % (name, c['mismatch'][:2]))
    known = None
    if bad and not regress.strict() and all(regress.verdicts_equal(new, st) for _, new, st in pairs):
        known = 'values differ beyond 1e-9 outside the stored runs\' machine (%s); every verdict is equal' % regress.env_note()
    C.add('%s (%d values)' % (what, n), where, 'max rel diff %.1e%s' % (worst, ('; FAIL ' + '; '.join(bad)) if bad else ''),
          '< 1e-9', not bad, 'recomputed', known=known)


def _close(C, what, where, pairs, rel):
    """pairs: (name, recomputed number, stored number)"""
    bad = [n for n, x, y in pairs if not abs(x - y) <= rel * max(1.0, abs(y))]
    worst = max(abs(x - y) / max(1.0, abs(y)) for _, x, y in pairs)
    C.add('%s (%d values)' % (what, len(pairs)), where, 'max rel diff %.1e%s' % (worst, ('; FAIL ' + ', '.join(bad)) if bad else ''),
          '< %g' % rel, not bad, 'recomputed')


def _same(C, claim, where, got, paper, how='stored'):
    C.add(claim, where, got, paper, got == paper, how)


# ---------------------------------------------------------------------------------------------- one clause removed
QUICK_ROWS = ['TB-A3', 'UE-0.5', 'GR-4-3', 'F1', 'F2', 'F4-L1', 'SC-L1', 'V2']


def clauses(log=print, quick=False):
    """Criterion paper Section 10: each clause removed in turn on 41 rows."""
    from ..clauses import rows as R, score as S, two_objects as TO
    C = Claims('criterion: one clause removed')
    names = QUICK_ROWS if quick else R.TEXTBOOK + R.SLAVING + R.GRAIN + R.BIT + R.CONSTRUCTIONS + ['TO-F1-well']
    pairs = []
    for row in names:
        t = time.time(); new = TO.cells(row) if row in R.TWO_OBJECTS else R.small(row)
        st = S.stored('cells', row + '.json')
        # 'frozen' is a field of the stored runs that the evaluation here does not return
        st = {e: {r: {k: v for k, v in x.items() if k != 'frozen'} for r, x in y.items()} for e, y in st.items()}
        pairs.append((row, new, st)); log('  recomputed row %s (%.0f s)' % (row, time.time() - t))
    _equal(C, 'recomputed rows equal the stored evaluations: %d rows' % len(names), 'Section 10', pairs)

    s = S.summary(); ch = s['changed']
    where = 'Section 10, clause removal'
    _same(C, 'rows (one chain with one label)', where, len(R.ROWS), 41)
    _same(C, 'rows whose full-criterion selections equal their reference', where, sum(s['gate'].values()), 41)
    for clause, name, want in [('OR', 'own return', 13), ('BE', "the band's lower edge", 4), ('SEL', 'minimality', 4),
                               ('IN', 'interaction', 3), ('ND', 'non-degeneracy', 1), ('FL', 'the floor', 1),
                               ('PL', 'the placement condition', 0), ('CT', 'the copy test', 0)]:
        C.add('rows whose selection changes without %s' % name, where, len(ch[clause]), want, len(ch[clause]) == want, 'stored')
    hidden = S.hidden_pairs('PL', 'CT')
    _same(C, 'rows where placement and the copy test exclude the same region and so hide each other', where, len(hidden), 3)
    return C


# ---------------------------------------------------------------------------------------------- measured settling
QUICK_KEYS = ['holder_fixed_bowl', 'redund_int.single_X+U1']
# regions of large chains that take minutes each; recomputed only with BMCRIT_FULL=1
LONG_KEYS = ['two_both_reg_B+R+Y+Sg+Sg2', 'ports_bog_yblind_B+R+Y', 'ports_sh_B+R+Y', 'ports_aif_B+R+Y',
             'loopv2_oracle_B+R+Y+Sg', 'loopv2_design_B+R+Y+Sg']


def _factors(r):
    return dict(t0=r['t0'], values=[{k: v[k] for k in ('n', 'ta', 'E') if k in v} for v in r['values']])


def _settled(C, pairs):
    n = 0; worst = 0.0; bad = []
    for key, new, st in pairs:
        a, b = _factors(new), _factors(st)
        flat = lambda d: [x for v in d['values'] for x in [v['n'], v['ta']] + [v['E'][f] for f in sorted(v.get('E', {}))]]
        x, y = [a['t0']] + flat(a), [b['t0']] + flat(b); n += len(y)
        d = 0.0 if len(x) == len(y) else math.inf
        d = max([d] + [0.0 if u == v else abs(u - v) / max(1.0, abs(v)) for u, v in zip(x, y)]); worst = max(worst, d)
        if not d <= regress.REL_T0: bad.append(key)
    C.add('recomputed settling measures equal the stored ones: %d regions (%d values)' % (len(pairs), n), 'Section 10',
          'max rel diff %.1e%s' % (worst, ('; FAIL ' + ', '.join(bad)) if bad else ''), '< 1e-6', not bad, 'recomputed')


def settling(log=print, quick=False):
    """Criterion paper Sections 8.7 and 10: the lower edge against the measured settling of the projected chain."""
    from ..settling import rows as R, verdicts as V
    C = Claims('criterion: measured settling')
    m, sel = V.stored()
    every = os.environ.get('BMCRIT_FULL') == '1'
    keys = QUICK_KEYS if quick else [k for k in m if not k.startswith('TG-') and (every or k not in LONG_KEYS)]
    pairs = []
    for k in keys:
        t = time.time(); pairs.append((k, R.measure_row(k), m[k]))
        if time.time() - t > 5: log('  recomputed %s (%.0f s)' % (k, time.time() - t))
    t = time.time()
    bound = R.toggle_bound_operator()
    pairs.append(('toggle, operator bound', dict(t0=bound['ta'], values=[bound]),
                  dict(t0=m['TG-R1_LO']['values'][1]['ta'], values=[m['TG-R1_LO']['values'][1]])))
    if not quick:
        free = R.toggle_value('R1', 'LO', 0)
        pairs.append(('toggle, operator free', dict(t0=free['ta'], values=[free]),
                      dict(t0=m['TG-R1_LO']['values'][0]['ta'], values=[m['TG-R1_LO']['values'][0]])))
        log('  recomputed the toggle switch under L_O in R1 (%.0f s)' % (time.time() - t))
    _settled(C, pairs)

    chosen = [s for s in sel if s['status'] == 'selected']
    # regions of one coordinate: every selection named by a single variable (the toggle's and the grain's are whole chains)
    one = [s for s in chosen if '+' not in s['region'] and s['region'] != 'whole' and s['row'] != 'bound pair']
    worst = max(abs(V.norm_ratio(m[s['key']]) - 1) for s in one)
    C.add('regions of one coordinate: the projected chain is reversible and t0 is the norm\'s settling time (%d selections)' % len(one),
          'Section 10', 'largest departure %.1e' % worst, 'exact', worst < 1e-6 and not any(V.non_reversible(m[s['key']]) for s in one), 'stored')
    nr = [s for s in chosen if V.non_reversible(m[s['key']])]
    other = max(V.norm_ratio(m[s['key']]) for s in nr if s['key'] != 'TG-R1_LO')
    C.num('non-reversible selections: largest norm settling time over t0, the toggle under L_O in R1 apart', 'Section 10', other, '1.6', 'stored')
    C.num('the toggle switch under L_O in R1: norm settling time over t0', 'Section 10', V.norm_ratio(m['TG-R1_LO']), '2.95', 'stored')
    tg = next(s for s in chosen if s['key'] == 'TG-R1_LO'); room = min(tg['tau_hi'].values()) / V.edge(m['TG-R1_LO'], ('E1',))
    C.add('that band has ample room: lowest band top over the norm settling time', 'Section 10', float('%.3g' % room), '> 100',
          room > 100, 'stored')

    one_removed = [('loopv2 err_lo', 'B+R+Y', ['0.01'])]
    for name in ('norm', 'worst state'):
        got = V.moved(m, sel, V.MEASURES[name])
        C.add('settling time by the %s in place of t0: selections removed' % name, 'Section 10; Section 8.7',
              '; '.join('%s {%s} at %s' % (r, g, ', '.join(e)) for r, g, e in got),
              'the error-size variant\'s at 0.01 only', got == one_removed, 'stored')
    U = stored_units('criterion', 'regulator')
    row = next(x for x in U['loopv2_err_lo_B+R+Y']['rows']['CR2'] if x['eps'] == 0.01)
    C.num('error-size variant at 0.01: the band\'s lower end', 'Section 8.7', row['t0'], '2.71', 'stored')
    C.num('error-size variant at 0.01: the band\'s top', 'Section 8.7', row['tau_hi'], '3.05', 'stored')
    norm = V.edge(m['loopv2_err_lo_B+R+Y'], ('E1',))
    C.add('that band closes with the measured settling time in place of t0', 'Section 8.7',
          '%.3f against %.3f' % (norm, row['tau_hi']), 'settling time above the top', norm > row['tau_hi'], 'stored')

    third = [x for x in V.moved(m, sel, V.MEASURES['restricted start']) if x[0] != 'loopv2 err_lo']
    _same(C, 'restricted-start measure: further regions whose bands it would empty', 'Section 10', len(third), 4)
    fr = []
    for r, g, _ in third:
        s = next(s for s in chosen if s['row'] == r and s['region'] == g); meas = m[s['key']]
        d = max((v for v in meas['values'] if v['n'] > 1), key=lambda v: v['ta'] * max(1.0, v['E']['E3']))
        fr.append((d['raw']['T3'] / meas['t0'], d['raw_sym']['T3'] / d['ta_sym'] < d['raw']['T3'] / d['ta']))
    C.add('those starts settle in under half of t0, and the reversible baseline sooner still', 'Section 10',
          'at most %.2f of t0' % max(f for f, _ in fr), 'under half', max(f for f, _ in fr) < 0.5 and all(b for _, b in fr), 'stored')
    return C


# ---------------------------------------------------------------------------------------------- PCCA+
def pcca(log=print, quick=False):
    """Criterion paper Section 9: the two-group PCCA+ split on the slowly tilted ball and the slaving chains."""
    from ..pcca import cases as P
    from ..clauses import score as S
    C = Claims('criterion: PCCA+ splits')
    t = time.time(); new = P.run(criterion=not quick, names=P.SLAVING[:1] if quick else P.SLAVING); st = P.stored()
    log('  recomputed %d chains (%.0f s)' % (len(new), time.time() - t))
    _equal(C, 'recomputed splits and overlaps%s equal the stored ones' % ('' if quick else ', and the criterion on the ball\'s split,'),
           'Section 9', [(k, new[k], {f: st[k][f] for f in new[k]}) for k in new])
    where = 'Section 9, Markov state models'
    d = st['tilt']
    C.num('slowly tilted ball: overlap of the two-group split with the tilt', where, d['tilt'], '1.00', 'stored')
    C.add('slowly tilted ball: overlap of the split with the well label', where, float('%.3g' % d['well']),
          'the split is the tilt, not the well', d['well'] < 0.5, 'stored')
    _same(C, 'slowly tilted ball: the criterion selects no region for the split, at any grid tolerance', where,
          sum(len(v) for v in d['selected'].values()), 0)
    for name in P.SLAVING:
        x = st[name]
        C.add('slaving %s: one split matches the signs of driver and follower' % name, where,
              'overlap %.3f with the driver, %.3f with the follower' % (x['driver'], x['follower']), 'both',
              min(x['driver'], x['follower']) > 0.99, 'stored')
        sel = {lab: S.union(S.selections('TB-%s%s' % (name, lab))['full']) for lab in 'FD'}
        C.add('slaving %s: the two signs\' selected regions differ' % name, where,
              'follower %s, driver %s' % (sel['F'], sel['D']), 'differ', bool(sel['F'] and sel['D']) and sel['F'] != sel['D'], 'stored')
    return C


# ---------------------------------------------------------------------------------------------- port clocks
def port_clocks(log=print, quick=False):
    """Criterion paper Section 8.8 and self-record paper Appendix C.4: the rules' variables with their clocks sped up."""
    from ..portclocks import arms as A, measure as M
    C = Claims('both papers: port clocks')
    where = 'criterion Section 8.8; self-record Appendix C.4'

    # recomputation: the control at 256; in the full run also the stiffest arm, a memory arm and one of its regions
    pairs = []

    def recompute(name):
        b = M.Arm(name); s = M.stored(name, 'screen.json')
        pairs.extend(('%s %s' % (name, '+'.join(p)), b.lower_edge(p), s['t0']['+'.join(p)]) for p in M.SCREEN)
        return b

    def at_top(name, b, eps):
        at = float(b.leak([M.stored(name, 'tau.json')[str(eps)]]).max())
        C.add('%s: the larger leak at the stored band top' % name, where, float('%.9g' % at), eps, abs(at - eps) < 1e-6, 'recomputed')

    t = time.time(); b = recompute('S_own_256'); at_top('S_own_256', b, 0.01)
    log('  recomputed S_own_256 (%.0f s)' % (time.time() - t))
    if not quick:
        t = time.time(); b = recompute('M_rb_256'); at_top('M_rb_256', b, 0.1)
        new = b.region(['B', 'R', 'Y']); old = M.stored('M_rb_256', 'region.B+R+Y.json')
        # the weakest split is an argmin over mirrored splits that tie
        drop = lambda d: {k: [{f: v for f, v in x.items() if f != 'weakest_split'} for x in d['rows'][k]] for k in ('CR', 'CR2')}
        _equal(C, 'recomputed region {B, R, Y} of M_rb_256 equals the stored one', where, [('M_rb_256', drop(new), drop(old))])
        log('  recomputed M_rb_256 (%.0f s)' % (time.time() - t))
        t = time.time(); b = recompute('T_sh_256'); lk = M.stored('T_sh_256', 'leak.json')
        pairs.append(('T_sh_256 leak', b.leak_implicit(lk['t'], lk['steps']), lk['leak']))
        log('  recomputed T_sh_256 (%.0f s)' % (time.time() - t))
    _close(C, 'recomputed lower edges and leaks equal the stored ones', where, pairs, regress.REL_T0)

    def arm(name):
        files = M.stored(name)
        top = ({e: files['tau.json'][str(e)] for e in M.EPS} if 'tau.json' in files else None)
        regions = {f[len('region.'):-len('.json')]: {x['eps']: x for x in d['rows']['CR2']} for f, d in files.items() if f.startswith('region.')}
        held = {r: v for r, v in files['screen.json']['t0'].items() if 'Sg' in r.split('+')}
        return files, top, regions, held

    def is_empty(name, eps):
        """every evaluated region holding the variable has t0 above the band top at eps"""
        files, top, _, held = arm(name)
        if top: return min(held.values()) > top[eps]
        lk = files['leak.json']                     # a leak above 0.1 by span t puts the band top below t at every eps
        return lk['leak'] > 0.1 and min(held.values()) > lk['t']

    def selected(name, eps):
        _, _, regions, _ = arm(name)
        adm = [set(r.split('+')) for r, v in regions.items() if v[eps].get('admitted')]
        return sorted('+'.join(sorted(r)) for r in adm if not any(q < r for q in adm))

    names = {'sh': 'Sage-Husa', 'rb': 'Bogacz, Eq. 55', 'aif': 'Feldman-Friston'}
    for rule, nm in names.items():
        ks = [n for n in A.ARMS if n.startswith('T_%s_' % rule)]
        ok = all(is_empty(n, e) for n in ks for e in M.EPS)
        C.add('%s, clock sped up %s times: every evaluated region holding the variable keeps an empty band'
              % (nm, ', '.join(n.rsplit('_', 1)[1] for n in ks)), where, 'yes' if ok else 'no', 'yes', ok and '256' in ks[-1], 'stored')
        ks = [n for n in A.ARMS if n.startswith('M_%s_' % rule)]
        opened = [(A.parse(n)[2], e) for n in ks for e in M.EPS if not is_empty(n, e)]
        want = [] if rule == 'sh' else [(256, 0.1)]
        C.add('%s, memory shortened: (factor, tolerance) at which a band opens for the variable' % nm, where,
              opened, want, opened == want, 'stored')
        if rule != 'sh':
            n = 'M_%s_256' % rule
            _same(C, '%s, memory shortened 256 times: selected region at 0.1' % nm, where, selected(n, 0.1), ['B+R+Y'])
    inside = [(n, e) for n in A.ARMS if not n.startswith('S') for e in M.EPS
              if any('Sg' in r.split('+') for r in selected(n, e))]
    C.add('the three rules sped up to 256 times, either way: arms where a selected region holds the variable',
          'criterion Section 1 and 8.8', len(inside), 0, not inside, 'stored')

    # the control: the regulator's own Sigma
    _, _, regions, _ = arm('S_own_1')
    fails = all(x['why'] == 'own return' for x in regions['B+R+Y'].values())
    C.add('the regulator\'s {B, R, Y} fails own return', 'self-record Appendix C.4', 'yes' if fails else 'no', 'yes', fails, 'stored')
    empty = {}
    for k in (1, 4, 16, 64, 256):
        _, top, _, held = arm('S_own_%d' % k)
        empty[k] = [e for e in M.EPS if held['B+R+Y+Sg'] > top[e]]
    want = {1: [], 4: [0.01], 16: [0.01], 64: [0.01, 0.05], 256: [0.01, 0.05, 0.1]}
    C.add('the regulator\'s Sigma slowed: tolerances at which the band of {B, R, Y, Sigma} is empty, by factor',
          'self-record Appendix C.4', empty, want, empty == want, 'stored')
    none = [e for e in M.EPS if selected('S_own_256', e)]
    C.add('at 256 times slower no region among those evaluated is selected', 'self-record Appendix C.4',
          len(none), 0, not none and all(is_empty('S_own_256', e) for e in M.EPS), 'stored')
    return C
