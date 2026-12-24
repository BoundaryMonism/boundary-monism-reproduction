"""Reproduction checks for the self-record paper (The Self-Record: A Testable Criterion for Subjects of Experience).

two_setters()  Appendix B.7: direction read per candidate in the regulator with two self-records on one gain, and the
               criterion's selection at eps = 0.05 and 0.1. Direction is recomputed from the stored working laws, two of
               which (the reversed-rule world at lambda = 1 and 0.001, behind the failing candidate's value) are solved
               afresh from the chain; a subset of the selection's regions is recomputed and the rest read from the
               stored unit outputs.
herce()        Section 4.1 and Appendix E.2: the reanalysis of Herce Castanon et al.'s public data, the ratio of
               prior-induced criterion shifts 1.56 (95% CI 1.03-2.47), recomputed from the data.
"""
import os, math, time, json
import numpy as np

from . import rows_edges, rows_fidelity
from .common import Claims, load_json, stored_units, selections
from ..paths import outputs
from .. import regress
from . import rows_criterion_b

EPS3 = [0.01, 0.05, 0.1]
WORLD = {'both_reg': 'two copies of the rule', 'reg_rev': 'reversed second setter'}
RECOMPUTE = ['two:reg_rev:B+Sg+Sg2', 'two:reg_rev:B+Y+Sg+Sg2', 'two:reg_rev:B+R+Sg+Sg2', 'two:both_reg:B+Y+Sg+Sg2']
FRESH_LAWS = ('reg_rev', [1.0, 0.001])


def _laws(arm):
    from ..two_setters import loop2
    d = outputs('self-record', 'two-setters', 'run', arm + '.steps')
    return {lam: json.load(open(os.path.join(d, 'work_lam%g.json' % lam))) for lam in [1.0] + loop2.LAMS}


def two_setters(log=print, quick=False):
    from ..two_setters import loop2
    from .. import units
    C = Claims('self-record: two self-records')
    rng = load_json('self-record', 'two-setters', 'run', 'range_ref.json')
    # the working laws behind the failing candidate, solved afresh
    arm, lams = FRESH_LAWS; laws = _laws(arm); fresh = {}
    if quick: fresh = {lam: laws[lam] for lam in lams}      # quick: the stored working laws
    for lam in ([] if quick else lams):
        t = time.time(); fresh[lam] = loop2.working_law(dict(loop2.ARMS[arm]), lam)
        dj = float(np.max(np.abs(np.array(fresh[lam]['joint']) - np.array(laws[lam]['joint']))))
        log('  solved the %s working law at lambda = %g (%.0f s)' % (WORLD[arm], lam, time.time() - t))
        C.add('%s: working law at lambda = %g (joint law of the two setters) equals the stored one' % (WORLD[arm], lam),
              'Appendix B.7 (source run)', 'max abs diff %.1e' % dj, '< 1e-9', dj < 1e-9, 'recomputed')
    J1, Jl = np.array(fresh[1.0]['joint']), np.array(fresh[0.001]['joint']); Kt = np.array(fresh[1.0]['Kt'])
    kt2 = J1.sum(1) @ Kt; spread = float(kt2.max() - kt2.min())
    wrong = max(-float((Jl.sum(0) - J1.sum(0)) @ kt2), 0.0)
    hw = 'stored' if quick else 'recomputed'
    C.num('reversed second setter: Sigma2 largest wrong-way change (lambda = 0.001)', 'Appendix B.7 table', wrong, '1.77', hw)
    C.num('reversed second setter: Sigma2 spread of gains it can set', 'Appendix B.7 table', spread, '3.55', hw)
    C.num('reversed second setter: Sigma2 wrong-way change over its spread', 'Appendix B.7 table', wrong / spread, '0.50', hw)
    # direction for every candidate, from the working laws
    for arm in ('both_reg', 'reg_rev'):
        laws = _laws(arm)
        d = loop2.L2L3(dict(loop2.ARMS[arm]), laws, rng)
        st = load_json('self-record', 'two-setters', 'run', arm + '.L2L3.json')['L2L3']
        cmp = regress.compare({'d': d}, {'d': st}, keys=('d',))
        C.add('%s: direction values equal the stored run (%d values)' % (WORLD[arm], cmp['n']), 'Appendix B.7 (source run)',
              'max rel diff %.1e' % cmp['max_rel'], '< 1e-9', cmp['pass'], 'recomputed from stored working laws')
        for cand, nm in (('S1', 'Sigma'), ('S2', 'Sigma2'), ('composite', 'the gain read as one setter')):
            if arm == 'both_reg' and cand == 'composite': continue
            v = [d[cand]['eps%g' % e] for e in EPS3]
            got = 'max wrong %.3g; %s' % (v[0]['max_wrong'], '/'.join('holds' if x['L3_pass'] else 'fails' for x in v))
            if arm == 'both_reg' or cand == 'S1':
                paper, ok = '0; holds', all(x['max_wrong'] == 0 and x['L3_pass'] for x in v)
            elif cand == 'S2':
                paper, ok = '1.77; fails', round(v[0]['max_wrong'], 2) == 1.77 and not any(x['L3_pass'] for x in v)
            else:
                lam = max(v[0]['wrong_way'], key=lambda k: v[0]['wrong_way'][k])
                got += ' (lambda = %s)' % lam
                paper, ok = '0.064 (lambda = 10); holds', round(v[0]['max_wrong'], 3) == 0.064 and float(lam) == 10 and all(x['L3_pass'] for x in v)
            C.add('%s: direction of %s' % (WORLD[arm], nm), 'Appendix B.7 table', got, paper, ok, 'recomputed from stored working laws')
        bounds = [d['S1']['eps%g' % e]['L3_bound'] for e in EPS3]
        if arm == 'both_reg':
            C.add('direction bounds per candidate at eps = 0.01, 0.05, 0.1', 'Appendix B.7',
                  ', '.join('%.3g' % b for b in bounds), '0.036, 0.18, 0.36',
                  [round(b, 3 if i == 0 else 2) for i, b in enumerate(bounds)] == [0.036, 0.18, 0.36], 'recomputed from stored working laws')
            cb = [d['composite']['eps%g' % e]['L3_bound'] for e in EPS3]
            C.add('direction bounds for the gain read as one setter', 'Appendix B.7', ', '.join('%.3g' % b for b in cb), '0.071, 0.35, 0.71',
                  [round(b, 3 if i == 0 else 2) for i, b in enumerate(cb)] == [0.071, 0.35, 0.71], 'recomputed from stored working laws')
        # the other conditions (setting, reading, running, holding) on the reference band, from the stored run
        cd = load_json('self-record', 'two-setters', 'run', arm + '.json')
        ok = all(cd['L1'][s]['pass_'] and cd['L4'][s]['pass_'] and all(cd['L5'][s][k]['L5_pass'] for k in cd['L5'][s])
                 and all(cd['L2L3'][s]['eps%g' % e]['L2_pass'] for e in EPS3) for s in ('S1', 'S2'))
        C.add('%s: setting, reading, running and holding hold for both candidates' % WORLD[arm], 'Appendix B.7 table',
              'hold' if ok else 'some fail', 'hold', ok, 'stored')
    # selection
    U = stored_units('self-record', 'two-setters')
    chains = {}; worst = 0.0; bad = []; n = 0
    for u in (RECOMPUTE[:1] if quick else RECOMPUTE):
        fam, a, reg = u.split(':')
        if a not in chains: chains[a] = units.setup(fam, a)
        t = time.time(); r = units.run_unit(u, chain=chains[a], log=lambda *x: None)
        cmp = regress.compare(r, U[u.replace(':', '_')]); worst = max(worst, cmp['max_rel']); n += cmp['n']
        if not cmp['pass']: bad.append(u)
        log('  recomputed %s (%.0f s)' % (u, time.time() - t))
    C.add('recomputed regions equal the stored outputs (%d units, %d values)' % (1 if quick else len(RECOMPUTE), n), 'Appendix B.7 (source run)',
          'max rel diff %.1e%s' % (worst, (' FAIL ' + ', '.join(bad)) if bad else ''), '< 1e-9', not bad, 'recomputed')
    for arm in ('both_reg', 'reg_rev'):
        pre = 'two_%s_' % arm
        rows = {k[len(pre):]: v['rows']['CR2'] for k, v in U.items() if k.startswith(pre)}
        sel = selections(rows, EPS3)
        want = {0.01: [], 0.05: ['B+R+Y+Sg+Sg2'], 0.1: ['B+R+Y+Sg+Sg2']} if arm == 'both_reg' else {e: [] for e in EPS3}
        C.add('%s: selection among %d regions' % (WORLD[arm], len(rows)), 'Appendix B.7; criterion paper Section 8.7',
              '; '.join('%g: %s' % (e, _r(sel[e])) for e in EPS3), '; '.join('%g: %s' % (e, _r(want[e])) for e in EPS3),
              sel == want, 'stored')
        if arm == 'both_reg':
            s = {x['eps']: x for x in rows['B+R+Y+Sg+Sg2']}
            ok = s[0.01]['why'] == 'tau_hi < t0' and all(s[e]['conditions'] == ['C'] for e in (0.05, 0.1))
            C.add('two copies: {B, R, Y, Sigma, Sigma2} band empty at 0.01; fixed condition the regime', 'Appendix B.7',
                  '0.01: %s; conditions %s' % (s[0.01]['why'], s[0.05]['conditions']), 'band empty; the regime', ok, 'stored')
            C.num('two copies: band lower edge', 'Appendix B.7', s[0.05]['band'][0], '17.0', 'stored')
            one = [r for r in rows if not ('Sg' in r.split('+') and 'Sg2' in r.split('+')) and 'I' not in r]
            ok = all(x['why'] == 'own return' for r in one for x in rows[r] if x['eps'] in (0.05, 0.1))
            C.add('two copies: every region with at most one copy fails own return (0.05, 0.1)', 'Appendix B.7',
                  '%d regions, %s' % (len(one), 'all own return' if ok else 'not all'), 'all fail own return', ok, 'stored')
            d5 = min(s[e]['delta'][0] for e in (0.05, 0.1))
            C.add('two copies: interaction gap at 0.05 and 0.1', 'criterion paper Section 8.7', round(d5, 3), 'at least 1.48',
                  round(d5, 2) == 1.48, 'stored')
        else:
            one = [r for r in rows if ('Sg' in r.split('+')) != ('Sg2' in r.split('+'))]
            both = [r for r in rows if 'Sg' in r.split('+') and 'Sg2' in r.split('+')]
            ok = all(x['why'] == 'own return' for r in one for x in rows[r] if x['eps'] in (0.05, 0.1)) and \
                all(x['why'] in ('tau_hi < t0', 'no candidate range', 'no placement at tau_hi') for r in both for x in rows[r])
            C.add('reversed setter: one-setter regions fail own return; two-setter regions have empty bands', 'Appendix B.7',
                  'as stated' if ok else 'differs', 'as stated', ok, 'stored')
    from . import rows_self_record_rows as more; more.two_setters(C, quick)
    rows_criterion_b.two_setters(C, quick)
    return C


def _r(rs): return ', '.join('{' + ', '.join({'Sg': 'Sigma', 'Sg2': 'Sigma2'}.get(p, p) for p in r.split('+')) + '}' for r in rs) or 'none'


def herce(log=print, quick=False):
    from ..herce import fetch, analysis
    C = Claims('self-record: Herce Castanon reanalysis')
    from . import rows_self_record_rows as more; more.herce(C, quick)   # from the stored run: needs no data
    dest = fetch.default_dest(); src = None
    if fetch.verified(dest): src = 'OSF (cached in %s)' % os.path.relpath(dest)
    elif quick:                                          # the quick run uses no network
        fb = os.environ.get('BMCRIT_HERCE_FALLBACK')
        if fb and fetch.verified(fb): dest, src = fb, 'local copy %s' % fb
        else:
            C.add('prior-use ratio and accuracies from the OSF data', 'Section 4.1; Appendix E.2', None, '1.56 (1.03-2.47)', False,
                  'none', skipped='the quick run does not download; run make fetch first, or make check'); return C
    else:
        try:
            if fetch.fetch(dest, log=lambda *a: log('  ' + ' '.join(str(x) for x in a))): src = 'OSF (downloaded)'
        except Exception as ex:
            log('  OSF not reachable: %s' % ex)
        if src is None:
            fb = os.environ.get('BMCRIT_HERCE_FALLBACK')
            if fb and fetch.verified(fb): dest, src = fb, 'local copy %s (OSF not reachable)' % fb
    if src is None:
        C.add('data available', 'Section 4.1', 'not available', 'OSF data', False, 'none'); return C
    log('  data: ' + src)
    r = analysis.prior_use_from_files(dest)
    h = r['human']; how = 'recomputed from ' + src
    C.num('prior-use ratio, low contrast over integration noise (observers)', 'Section 4.1; Appendix E.2', h['Q_group'], '1.56', how)
    C.num('  95% CI lower end', 'Section 4.1; Appendix E.2', h['ci95'][0], '1.03', how)
    C.num('  95% CI upper end', 'Section 4.1; Appendix E.2', h['ci95'][1], '2.47', how)
    C.num('prior-use ratio, noise-blind model', 'Section 4.1; Appendix E.2', r['blind']['Q_group'], '2.17', how)
    C.num('prior-use ratio, calibrated observer', 'Section 4.1; Appendix E.2', r['opt']['Q_group'], '0.99', how)
    for c, p in (('base', '0.83'), ('lc', '0.69'), ('hv', '0.69')):
        C.num('neutral-trial accuracy, %s' % {'base': 'baseline', 'lc': 'low contrast', 'hv': 'high variability'}[c],
              'Section 4.1; Appendix E.2', r['accuracy_exp12'][c], p, how)
    st = load_json('self-record', 'herce', 'results.json')['C2']
    same = all(abs(r[k]['Q_group'] - st[k]['Q_group']) <= 1e-12 * st[k]['Q_group'] and
               np.allclose(r[k]['ci95'], st[k]['ci95'], rtol=1e-12, atol=0) for k in ('human', 'blind', 'opt'))
    C.add('ratios and intervals equal the stored run', 'Appendix E.2 (source run)', 'equal' if same else 'differ', 'equal', same, how)
    return C


# ---------------------------------------------------------------------------------------------- the regulator's loop
def _run(arm): return load_json('self-record', 'regulator', 'run', arm + '.json')


def regulator_conditions(log=print, quick=False):
    """Section 3.1, Appendix B.4 and B.5, Figure 2 and Figure 3b: the five loop conditions on the regulator and its
    controls, from the stored runs; the working law at lambda = 1 and the stationary law are recomputed."""
    from ..regulator import loop
    from .. import linalg as LA
    C = Claims('self-record: the regulator\'s loop conditions')
    d = _run('design'); L = d['L2L3']
    if not quick:
        t = time.time(); w = loop.working_law(dict(loop.ARMS['design']), 1.0)
        log('  solved the regulator\'s working law at lambda = 1 (%.0f s)' % (time.time() - t))
        st = L['laws']['1.0']; dj = float(np.max(np.abs(np.array(w['sigma']) - np.array(st['sigma']))))
        C.add('working law at lambda = 1 (Sigma\'s marginal) equals the stored one', 'Appendix B.6', 'max abs diff %.1e' % dj,
              '< 1e-9', dj < 1e-9, 'recomputed')
        C.num('mean gain at lambda = 1', 'Appendix B.4', w['mean_gain'], '3.561', 'recomputed')
    tv = L['eps0.01']['tv']
    for lam, p in (('0.001', '0.496'), ('0.01', '0.473'), ('0.1', '0.103'), ('0.5', '0.0073'), ('2.0', '0.0021'), ('10.0', '0.021')):
        C.num('reading: TV of Sigma\'s marginal from lambda = 1, lambda = %s' % lam, 'Appendix B.4', tv[lam], p, 'stored')
    for lam, p in (('0.001', '7.061'), ('1.0', '3.561'), ('10.0', '3.411')):
        C.num('direction: mean gain at lambda = %s' % lam, 'Appendix B.4', L['laws'][lam]['mean_gain'], p, 'stored')
    C.add('direction: largest wrong-way change', 'Appendix B.4; Section 3.1', L['eps0.1']['max_wrong'], 0, L['eps0.1']['max_wrong'] == 0, 'stored')
    C.num('running: stationary mass where Sigma runs', 'Appendix B.4; Section 3.1', d['L4']['mass_running'], '0.385', 'stored')
    C.num('holding: closure gap with the gain held at 0.01 and 7.07', 'Appendix B.4; Section 3.1', d['L5']['eps0.01']['max_diff'], '1.247', 'stored')
    C.num('label\'s stationary mass', 'Appendix B.2', d['law']['P_broken'], '0.194', 'stored')
    C.add('setting: gains reachable in the closed class', 'Appendix B.4', d['L1']['gains_in_closed_classes'], '[[0.01, 7.07]]',
          d['L1']['gains_in_closed_classes'] == [[0.01, 7.07]], 'stored')
    orc = _run('oracle')['L2L3']
    C.add('oracle variant: largest TV of Sigma\'s marginal (reading fails)', 'Appendix B.4; Section 3.1',
          '%.1e' % orc['invariance']['max_tv_all_lambda'], '8.8e-12', '%.1e' % orc['invariance']['max_tv_all_lambda'] == '8.8e-12', 'stored')
    C.num('oracle variant: running mass', 'Appendix B.4', _run('oracle')['L4']['mass_running'], '0', 'stored')
    for arm, p, nm in (('reversed', '3.51', 'reversed variant'), ('err_hi', '3.50', 'reversed error-size variant')):
        C.num('%s: wrong-way change (direction fails)' % nm, 'Appendix B.4; Section 3.1', _run(arm)['L2L3']['eps0.1']['max_wrong'], p, 'stored')
    e = _run('err_lo')
    C.num('error-size variant: largest TV', 'Appendix B.4', e['L2L3']['eps0.01']['max_tv'], '0.496', 'stored')
    C.num('error-size variant: body broken', 'Appendix B.4; Section 3.1', e['law']['P_broken'], '0.628', 'stored')
    nd = _run('nodiff')['L5']['ref_eps0.01']['max_diff']
    bn = max(v['max_diff'] for k, v in _run('benign')['L5'].items() if k.startswith('ref_eps') and 'max_diff' in v)
    C.add('no-difference and benign worlds: closure gaps (holding fails)', 'Appendix B.4', '%.1e, at most %.1e' % (nd, bn),
          '8.3e-4, at most 3.9e-5', ('%.1e' % nd, '%.1e' % bn) == ('8.3e-04', '3.9e-05'), 'stored')
    br = {}
    for line in open(outputs('self-record', 'regulator', 'analysis', 'need_broken.txt')):
        p = line.split()
        if p and p[0] == 'working': br['two working'] = float(p[1])
        elif p and p[0] == 'held': br['two held %s' % p[1]] = float(p[2])
    for line in open(outputs('self-record', 'regulator', 'analysis', 'oneregime_broken.txt')):
        p = line.split()
        if len(p) >= 3 and p[1] == 'working': br['%s working' % p[0]] = float(p[2])
        elif len(p) >= 4 and p[1] == 'held': br['%s held %s' % (p[0], p[2])] = float(p[3])
    for k, v in (('two working', '0.19'), ('noisy working', '0.29'), ('clear working', '0.04'), ('two held 7.07', '0.59'),
                 ('two held 0.01', '0.62'), ('noisy held 7.07', '0.97'), ('noisy held 0.01', '0.32'), ('clear held 7.07', '0.03'),
                 ('clear held 0.01', '0.85')):
        C.num('fraction of time broken, %s' % k.replace('two', 'two-regime world,').replace('noisy', 'noisy-only world,').replace('clear', 'clear-only world,'),
              'Section 3.3; Figure 3b', br.get(k), v, 'stored')
    # the window of opposed demands (Section 3.3, Appendix D, Figure 3a): recomputed
    from ..figures.self_record import fig3_window as W
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        W.make(td); win = json.load(open(os.path.join(td, 'fig3_window.json')))
    a, b = win['full_variance_window']; c, dd = win['random_walk_window']
    C.add('window of opposed demands (full variance)', 'Section 3.3; Figure 3a', '%.2f to %.2f' % (a, b), '0.19 to 0.86',
          (round(a, 2), round(b, 2)) == (0.19, 0.86), 'recomputed')
    C.add('window, slow-disturbance formula', 'Section 3.3; Figure 3a', '%.2f to %.2f' % (c, dd), '0.20 to 2.24',
          (round(c, 2), round(dd, 2)) == (0.20, 2.24), 'recomputed')
    for arm, sel in (('design_noisy', {0.01: [], 0.05: ['B+R+Y+Sg'], 0.1: ['B+R+Y+Sg']}), ('design_clear', {0.01: ['B+R+Y']})):
        U = {k[len('loopv2_%s_' % arm):]: v['rows']['CR2'] for k, v in stored_units('criterion', 'regulator').items() if k.startswith('loopv2_%s_' % arm)}
        got = selections(U, list(sel))
        C.add('%s: selection' % arm.replace('design_', '').replace('noisy', 'noisy-only world').replace('clear', 'clear-only world'),
              'Appendix B.5', {str(k): v for k, v in got.items()}, {str(k): v for k, v in sel.items()}, got == sel, 'stored')
    from . import rows_self_record_rows as more; more.regulator_conditions(C, quick)
    rows_edges.need_bars(C, quick)
    return C


# ---------------------------------------------------------------------------------------------- published-rule ports
PORTS = [('sh', 'Sage-Husa', {0.01: [], 0.05: ['B+R+Y'], 0.1: ['B+R+Y']}, '0.78'),
         ('rb', 'Bogacz, Eq. 55', {0.01: [], 0.05: [], 0.1: ['B+R+Y']}, '0.72'),
         ('aif', 'Feldman-Friston', {0.01: [], 0.05: [], 0.1: ['B+R+Y']}, '0.74'),
         ('bog', 'Bogacz, Eq. 17', {0.01: [], 0.05: [], 0.1: []}, '0.66'),
         ('bog_yblind', 'Bogacz, Eq. 17, blind to the readings', {0.01: [], 0.05: ['B+R+Y'], 0.1: ['B+R+Y']}, '0.51'),
         ('hgf', 'hierarchical Gaussian filter', {0.01: [], 0.05: [], 0.1: []}, '0.83'),
         ('pd', 'Piray and Daw', {0.01: [], 0.05: [], 0.1: []}, '0.57')]


def ports(log=print, quick=False):
    """Criterion paper Table 5 and Section 8.8; self-record paper Table 2 and Section 3.2: selections under each ported
    rule (per-value reading) and the fraction of time broken; one region recomputed from the chain."""
    from .. import units
    C = Claims('both papers: published learning rules in the regulator')
    U = stored_units('criterion', 'ports')
    if not quick:
        t = time.time(); r = units.run_unit('ports:pd:B+Sg', log=lambda *a: None)
        log('  recomputed ports:pd:B+Sg (%.0f s)' % (time.time() - t))
        c = regress.compare(r, U['ports_pd_B+Sg'])
        C.add('recomputed port region equals the stored output', 'Table 5 (source run)', 'max rel diff %.1e' % c['max_rel'], '< 1e-9', c['pass'], 'recomputed')
    t0s = []
    for arm, nm, want, broken in PORTS:
        rows = {k[len('ports_%s_' % arm):]: v['rows']['CR2'] for k, v in U.items() if k.startswith('ports_%s_' % arm) and not k[len('ports_%s_' % arm):].startswith('yblind')}
        got = selections(rows, [0.01, 0.05, 0.1])
        C.add('%s: selection at 0.01 / 0.05 / 0.1' % nm, 'criterion Table 5; self-record Table 2',
              ' / '.join(_r(got[e]) for e in (0.01, 0.05, 0.1)), ' / '.join(_r(want[e]) for e in (0.01, 0.05, 0.1)), got == want, 'stored')
        rr = load_json('criterion', 'ports', 'run', arm + '.json')
        C.num('%s: fraction of time broken with the rule working' % nm, 'self-record Table 2; criterion Section 8.8', rr['law']['P_broken'], broken, 'stored')
        held = [k for k in rows if 'Sg' in k.split('+')]
        empty = all(x['why'] in ('tau_hi < t0', 'no candidate range', 'degenerate') for k in held for x in rows[k])
        C.add('%s: every region holding the rule\'s variable has an empty band' % nm, 'criterion Table 5; self-record Table 2',
              'yes' if empty else 'no', 'yes', empty, 'stored')
        if arm in ('sh', 'rb', 'aif', 'bog'):
            t0s += [x['t0'] for k in held for x in rows[k] if x.get('t0')]
    C.add('lower edge of the regions holding the rule\'s variable (four rules of Table 5)', 'criterion Section 8.8',
          float('%.6g' % min(t0s)), 'at least 313', min(t0s) >= 313, 'stored')
    every = [x for arm, *_ in PORTS for k, v in U.items() if k.startswith('ports_%s_' % arm) and 'Sg' in k[len('ports_%s_' % arm):].split('+')
             for x in v['rows']['CR2']]
    lo = min(x['t0'] for x in every if x.get('t0') is not None); hi = max(x['tau_hi'] for x in every if x.get('tau_hi') is not None)
    C.add('every rule: least lower edge of a region holding the rule\'s variable', 'self-record Appendix C.4', float('%.6g' % lo), 'at least 210', lo >= 210, 'stored')
    C.add('every rule: largest band top of a region holding the rule\'s variable', 'self-record Appendix C.4', float('%.5g' % hi),
          'at most 121', hi <= 121, 'stored')
    rows_fidelity.ports(C, quick)
    from . import rows_self_record_rows as more; more.ports(C, quick)
    rows_criterion_b.ports(C, quick)
    return C


# ---------------------------------------------------------------------------------------------- active inference
def active_inference(log=print, quick=False):
    """Appendix F: Table F.1 and F.2, from the stored runs; the geometry is recomputed, and one simulated case."""
    from ..active_inference import geometry as G, run_loop as RL
    C = Claims('self-record: deep parametric active inference')
    D = lambda a: load_json('self-record', 'active-inference', 'run', a + '.json')
    if not quick:
        t = time.time(); g = G.main(None); g.pop('sha256', None)
        st = D('geometry'); st.pop('sha256', None)
        c = regress.compare({'a': g}, {'a': st}, keys=('a',))
        log('  recomputed the geometry (%.0f s)' % (time.time() - t))
        C.add('recomputed geometry equals the stored run (%d values)' % c['n'], 'Appendix F.3 (source run)', 'max rel diff %.1e' % c['max_rel'], '< 1e-9', c['pass'], 'recomputed')
        st = D('code_fixed_hi'); cf = st['config']; k = cf['lams'].index(0.5); t = time.time()
        res, per, _ = RL.run_one('code_fixed_hi', 0.5, cf['N'], cf['T'], cf['burn'], cf['seed_base'] + k)
        log('  simulated one case, 4,000 replicas (%.0f s)' % (time.time() - t))
        ok = all(res[x] == st['rows']['0.5'][x] for x in ('gbar', 'bal_acc'))
        C.add('simulation with the precision held high, lambda = 0.5: mean gain and balanced accuracy equal the stored run',
              'Appendix F.2 (source run)', '%.6f, %.6f' % (res['gbar'], res['bal_acc']), 'equal', ok, 'recomputed')
    v = load_json('self-record', 'active-inference', 'run', 'verdicts.json')
    code = v['code']['margins']
    C.num('released code: largest shift in total variation', 'Table F.1', code['max_tv']['tv'], '0.169', 'stored')
    C.num('released code: largest wrong-way change (lambda = 0)', 'Table F.1', code['max_wrong_way']['W'], '0.254', 'stored')
    C.num('released code: running mass at lambda = 0.5', 'Table F.1', code['run_mass']['0.5'][0], '0.204', 'stored')
    for lam, p in (('0.0', '1.32'), ('0.5', '1.57'), ('0.7', '1.62')):
        C.num('released code: mean gain at lambda = %s' % lam, 'Appendix F.2', code['gbar'][lam], p, 'stored')
    verd = [v['code'][k] for k in ('reading@0.01', 'reading@0.05', 'reading@0.1', 'direction@0.01', 'direction@0.05', 'direction@0.1')]
    C.add('released code: reading holds and direction fails at every eps', 'Table F.1', verd, ['holds'] * 3 + ['fails'] * 3,
          verd == ['holds'] * 3 + ['fails'] * 3, 'stored')
    b = v['belief']['margins']
    C.num('expected-precision variant: largest shift in total variation', 'Table F.1', b['max_tv']['tv'], '0.055', 'stored')
    verd = [v['belief'][k] for k in ('reading@0.01', 'reading@0.05', 'reading@0.1')]
    C.add('expected-precision variant: reading holds, holds, fails', 'Table F.1', verd, ['holds', 'holds', 'fails'], verd == ['holds', 'holds', 'fails'], 'stored')
    g = D('geometry')['categorical']
    for s0, rec, post, ratio in (('0.2', '0.164', ('0.033', '0.057', '0.082'), '2.5'), ('0.5', '0.158', ('0.034', '0.068', '0.135'), '4.0')):
        rows = {x['gamma']: x for x in g[s0]}
        recs = [x['d_rec_exact'] for x in g[s0]]
        C.add('s = %s: records\' distance at every gamma from 0.1 to 10' % s0, 'Table F.2', '%.3f to %.3f' % (min(recs), max(recs)), rec,
              round(min(recs), 3) == round(max(recs), 3) == float(rec), 'stored')
        got = [rows[x]['d_post_meandata'] for x in (0.5, 1.0, 2.0)]
        C.add('s = %s: posterior-belief distance at gamma = 0.5 / 1 / 2' % s0, 'Table F.2', ' / '.join('%.3f' % x for x in got), ' / '.join(post),
              [round(x, 3) for x in got] == [float(x) for x in post], 'stored')
        C.num('s = %s: posterior-belief ratio, gamma = 2 over 0.5' % s0, 'Table F.2', got[2] / got[0], ratio, 'stored')
    from . import rows_self_record_rows as more; more.active_inference(C, quick)
    return C


# ---------------------------------------------------------------------------------------------- Appendix E designs
def designs(log=print, quick=False):
    """Appendix E.2: the similarity design's power and trial costs. The Fisher-Rao ratios, the sample sizes from the
    stored standard deviations and the precision check's standard deviations are recomputed; the full run also
    recomputes the threshold's standard deviation and the linked design's fit with location and order terms."""
    from ..designs import similarity as S, power as P
    C = Claims('self-record: designs')
    st = load_json('self-record', 'designs', 'similarity.json')
    t = time.time()
    fr = [S.fisher_rao_ratio(k) for k in (1e-4, 2.0, 5.0)]
    C.num('precision ratio a 10% change in distance needs, nearby pairs', 'Appendix E.2', fr[0], '1.21', 'recomputed')
    C.num('the same, pairs two posterior standard deviations apart (about)', 'Appendix E.2', fr[1], '1.25', 'recomputed', tol=0.005)
    C.num('the same, pairs five posterior standard deviations apart (about)', 'Appendix E.2', fr[2], '1.35', 'recomputed', tol=0.005)
    lk = st['linked_with_location_order_terms']; fb = st['fallback_reference_pair']
    how = 'stored'
    if not quick:
        m, s = S.run_lo(fit_terms=True)
        same = (m, s) == (lk['mean_lnk'], lk['sd_lnk'])
        C.add('linked design with location and order terms: mean and SD of ln k equal the stored run', 'Appendix E.2 (source run)',
              'equal' if same else '%r %r' % (m, s), 'equal', same, 'recomputed'); how = 'recomputed'
    C.num('per-observer SD of ln k, linked design with location and order terms', 'Appendix E.2', lk['sd_lnk'], '0.065', how)
    C.num('mean error of ln k', 'Appendix E.2', lk['mean_lnk'], '0.01', how)
    C.num('per-observer SD of ln k, fallback design', 'Appendix E.2', fb['sd_lnk'], '0.142', 'stored')
    ln11 = math.log(1.1); tot = lambda a, b: float(math.sqrt(a * a + b * b))
    for name, sd, tau, n in (('linked', lk['sd_lnk'], 0.15, 34), ('linked', lk['sd_lnk'], 0.10, 19),
                             ('fallback', fb['sd_lnk'], 0.15, 53), ('fallback', fb['sd_lnk'], 0.10, 38)):
        C.add('observers for 90%% power, %s design, sigma_r = %.2f' % (name, tau), 'Appendix E.2',
              P.n_for(tot(sd, tau), ln11), n, P.n_for(tot(sd, tau), ln11) == n, 'recomputed from the stored SD')
    th = st['threshold_sd_ln']
    if not quick:
        x = S.sd_ln_threshold(140)
        C.add('SD of ln threshold, 140 trials, equals the stored run', 'Appendix E.2 (source run)', x, th['140'], x == th['140'], 'recomputed')
    C.num('SD of ln threshold from 140 trials per condition', 'Appendix E.2', th['140'], '0.095', 'recomputed' if not quick else 'stored')
    sr = round(math.sqrt(2) * th['140'], 3)
    C.num('sigma_r from 140 trials per condition (about)', 'Appendix E.2', sr, '0.13', 'from the stored SD', tol=0.006)
    C.add('observers for 90% power at that sigma_r (about)', 'Appendix E.2', P.n_for(tot(lk['sd_lnk'], sr), ln11), 29,
          P.n_for(tot(lk['sd_lnk'], sr), ln11) == 29, 'recomputed from the stored SDs, sigma_r = sqrt(2) x SD rounded to 0.135')
    C.num('sigma_r from 280 trials per condition (about)', 'Appendix E.2', math.sqrt(2) * th['280'], '0.09', 'stored', tol=0.005)
    pc = st['precision_check']
    for n, paper in (('100', '0.21'), ('200', '0.14'), ('400', '0.10')):
        m, s, _ = S.sd_ln_shift_ratio(int(n))
        C.add('precision check: SD of the log ratio of criterion shifts, %s trials, equals the stored run' % n,
              'Appendix E.2 (source run)', s, pc[n][1], s == pc[n][1], 'recomputed')
        C.num('precision check: SD of the log ratio of criterion shifts, %s biased trials per condition and prior' % n,
              'Appendix E.2', s, paper, 'recomputed')
    rng = load_json('self-record', 'designs', 'mlds_fit.json')['summary']['transparency_ranges']
    C.num('scale range assumed: the low end of the example data\'s fitted ranges (noise units)', 'Appendix E.2', min(rng), '5',
          'stored fit of the example data', tol=0.2)
    log('  designs (%.0f s)' % (time.time() - t))
    from . import rows_self_record_rows as more; more.designs(C, quick)
    rows_edges.similarity_band(C, quick)
    return C
