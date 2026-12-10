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

from .common import Claims, load_json, stored_units, selections
from ..paths import outputs
from .. import regress

EPS3 = [0.01, 0.05, 0.1]
WORLD = {'both_reg': 'two copies of the rule', 'reg_rev': 'reversed second setter'}
RECOMPUTE = ['two:reg_rev:B+Sg+Sg2', 'two:reg_rev:B+Y+Sg+Sg2', 'two:reg_rev:B+R+Sg+Sg2', 'two:both_reg:B+Y+Sg+Sg2']
FRESH_LAWS = ('reg_rev', [1.0, 0.001])


def _laws(arm):
    from ..two_setters import loop2
    d = outputs('self-record', 'two-setters', 'run', arm + '.steps')
    return {lam: json.load(open(os.path.join(d, 'work_lam%g.json' % lam))) for lam in [1.0] + loop2.LAMS}


def two_setters(log=print):
    from ..two_setters import loop2
    from .. import units
    C = Claims('self-record: two self-records')
    rng = load_json('self-record', 'two-setters', 'run', 'range_ref.json')
    # the working laws behind the failing candidate, solved afresh
    arm, lams = FRESH_LAWS; laws = _laws(arm); fresh = {}
    for lam in lams:
        t = time.time(); fresh[lam] = loop2.working_law(dict(loop2.ARMS[arm]), lam)
        dj = float(np.max(np.abs(np.array(fresh[lam]['joint']) - np.array(laws[lam]['joint']))))
        log('  solved the %s working law at lambda = %g (%.0f s)' % (WORLD[arm], lam, time.time() - t))
        C.add('%s: working law at lambda = %g (joint law of the two setters) equals the stored one' % (WORLD[arm], lam),
              'Appendix B.7 (source run)', 'max abs diff %.1e' % dj, '< 1e-9', dj < 1e-9, 'recomputed')
    J1, Jl = np.array(fresh[1.0]['joint']), np.array(fresh[0.001]['joint']); Kt = np.array(fresh[1.0]['Kt'])
    kt2 = J1.sum(1) @ Kt; spread = float(kt2.max() - kt2.min())
    wrong = max(-float((Jl.sum(0) - J1.sum(0)) @ kt2), 0.0)
    C.num('reversed second setter: Sigma2 largest wrong-way change (lambda = 0.001)', 'Appendix B.7 table', wrong, '1.77', 'recomputed')
    C.num('reversed second setter: Sigma2 spread of gains it can set', 'Appendix B.7 table', spread, '3.55', 'recomputed')
    C.num('reversed second setter: Sigma2 wrong-way change over its spread', 'Appendix B.7 table', wrong / spread, '0.50', 'recomputed')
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
    for u in RECOMPUTE:
        fam, a, reg = u.split(':')
        if a not in chains: chains[a] = units.setup(fam, a)
        t = time.time(); r = units.run_unit(u, chain=chains[a], log=lambda *x: None)
        cmp = regress.compare(r, U[u.replace(':', '_')]); worst = max(worst, cmp['max_rel']); n += cmp['n']
        if not cmp['pass']: bad.append(u)
        log('  recomputed %s (%.0f s)' % (u, time.time() - t))
    C.add('recomputed regions equal the stored outputs (%d units, %d values)' % (len(RECOMPUTE), n), 'Appendix B.7 (source run)',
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
    return C


def _r(rs): return ', '.join('{' + ', '.join({'Sg': 'Sigma', 'Sg2': 'Sigma2'}.get(p, p) for p in r.split('+')) + '}' for r in rs) or 'none'


def herce(log=print):
    from ..herce import fetch, analysis
    C = Claims('self-record: Herce Castanon reanalysis')
    dest = fetch.default_dest(); src = None
    if fetch.verified(dest): src = 'OSF (cached in %s)' % os.path.relpath(dest)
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
