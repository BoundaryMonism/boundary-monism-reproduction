"""Further claims of the self-record paper: the numbers of the sentences whose values the checks in self_record.py do
not all compare. One function per check, named as the check; each adds to that check's claims."""
import ast, inspect, json, math, os, tempfile
import numpy as np

from .common import Claims, load_json


def _run(arm): return load_json('self-record', 'regulator', 'run', arm + '.json')


def _held_broken():
    """fraction of time broken in the two-regime world, self-record working and held at each gain"""
    from ..paths import outputs
    br = {}
    for line in open(outputs('self-record', 'regulator', 'analysis', 'need_broken.txt')):
        p = line.split()
        if p and p[0] == 'working': br['working'] = float(p[1])
        elif p and p[0] == 'held': br[float(p[1])] = float(p[2])
    return br


def _same(C, claim, where, got, paper, how, digits):
    """every value of got rounds to the printed value beside it"""
    ok = len(got) == len(paper) and all(round(g, digits) == p for g, p in zip(got, paper))
    C.add(claim, where, [float('%.6g' % g) for g in got], paper, ok, how)


# ---------------------------------------------------------------------------------------------- the regulator's loop
def regulator_conditions(C, quick):
    from ..regulator import loop, model as M
    from ..figures.self_record import fig3_window as W
    d = _run('design'); L = d['L2L3']; spec = loop.ARMS['design']; P = loop.P_of(spec)

    N = int(np.prod(M.sizes_of(P)))
    C.add('states of the regulator\'s chain', 'Section 2.1', [N, d['law']['N']], 48600, N == 48600 == d['law']['N'],
          'recomputed from the model\'s grids; stored run')

    l5 = d['L5']['eps0.1']; tol = l5['max_diff'] - l5['margin']
    C.num('holding: closure gap at the bottom of the band (nats)', 'Section 3.1', l5['max_diff'], '1.25', 'stored')
    C.add('  that gap is read at the band\'s lower edge', 'Section 3.1', l5['at_span'], 'band bottom',
          l5['at_span'] == l5['band'][0], 'stored')
    C.num('  the most the condition allows, exp of which is 1.1', 'Section 3.1', math.exp(tol), '1.1', 'from the stored margin', digits=6)
    C.num('  the most the condition allows (ln 1.1, about)', 'Section 3.1', tol, '0.095', 'from the stored margin')

    wrong = [_run(a)['L2L3']['eps0.1']['max_wrong'] for a in ('reversed', 'err_hi')]
    _same(C, 'reversed and reversed error-size variants: wrong-way change near 3.5', 'Section 3.1', wrong, [3.5, 3.5], 'stored', 1)
    bounds = [_run(a)['L2L3']['eps%g' % e]['L3_bound'] for a in ('reversed', 'err_hi') for e in loop.EPS]
    C.add('  against tolerances of at most 0.71', 'Section 3.1', max(bounds), 0.71,
          round(max(bounds), 2) == 0.71 and all(w > max(bounds) for w in wrong), 'stored')

    br = _held_broken(); eb = _run('err_lo')['law']['P_broken']; held = [br[max(P['Ks'])], br[min(P['Ks'])]]
    C.num('error-size variant: body broken', 'Section 3.1', eb, '0.63', 'stored')
    _same(C, 'body broken at the two constant settings (eager, cautious)', 'Section 3.1', held, [0.59, 0.62], 'stored', 2)
    C.add('  the error-size variant is broken no less often than at either', 'Section 3.1', eb, 'at least %.4f' % max(held),
          eb >= max(held), 'stored')

    C.num('label\'s stationary mass', 'Appendix B.2', d['law']['P_broken'], '0.194', 'stored')
    C.add('the tolerance grid', 'Appendix B.2', list(loop.EPS), [0.01, 0.05, 0.1], list(loop.EPS) == [0.01, 0.05, 0.1], 'code')
    tops = [d['criterion']['tau_hi'][str(e)] for e in loop.EPS]
    _same(C, 'band tops at eps = 0.01, 0.05, 0.1', 'Appendix B.2', tops, [5.20, 28.16, 60.26], 'stored', 2)

    paper = [0.001, 0.01, 0.1, 0.5, 2, 10]
    for e in loop.EPS:
        inr = L['eps%g' % e]['lams_in_range']
        C.add('lambda values the conditions are read over, eps = %g' % e, 'Appendix B.4', inr, paper, inr == paper, 'stored')
    out = [not d['range']['100.0'][str(e)]['in_range'] for e in loop.EPS]
    C.add('lambda = 100 lies outside the family\'s range', 'Appendix B.4', out, [True] * 3,
          all(out) and 100.0 in loop.LAMS, 'stored')

    for arm, world, sel, mtv, paper_tv in (('design_noisy', 'noisy', {0.01: [], 0.05: ['B', 'R', 'Y', 'Sg'], 0.1: ['B', 'R', 'Y', 'Sg']}, 'eps0.05', '0.99'),
                                           ('design_clear', 'clear', {0.01: ['B', 'R', 'Y'], 0.05: [], 0.1: []}, 'eps0.01', '0.042')):
        r = _run(arm); T = r['criterion']['T']
        got = {e: T[str(e)] or [] for e in loop.EPS}
        C.add('%s-only world: the thing at eps = 0.01, 0.05, 0.1' % world, 'Appendix B.5', {str(k): v for k, v in got.items()},
              {str(k): v for k, v in sel.items()}, got == sel, 'stored')
        eps = [e for e in loop.EPS if sel[e]]
        ok = r['L1']['pass_'] and r['L4']['pass_'] and all(r['L2L3']['eps%g' % e]['L2_pass'] and r['L2L3']['eps%g' % e]['L3_pass']
                                                           and r['L5']['eps%g' % e]['L5_pass'] for e in eps)
        C.add('%s-only world: the conditions hold where a thing is selected' % world, 'Appendix B.5', ok, True, ok, 'stored')
        C.num('%s-only world: largest TV of Sigma\'s marginal' % world, 'Appendix B.5', r['L2L3'][mtv]['max_tv'], paper_tv, 'stored')
        if world == 'clear':
            tv = r['L2L3'][mtv]['tv']; lam = float(max(tv, key=tv.get))
            C.add('  that largest TV is from noisier readings (lambda > 1)', 'Appendix B.5', lam, '> 1', lam > 1, 'stored')

    # Appendix D: the fixed-gain regulator with the regulator's parameters
    noisy, clear = [dict(q=P['q'][c], rho=P['rn'][c], a=P['a'][c]) for c in (0, 1)]
    for p, nm, want in ((noisy, 'noisy', (0.002, 20, 0.001)), (clear, 'clear', (1, 0.02, 0.5))):
        got = (p['q'], p['rho'], p['a'])
        C.add('%s regime: q, rho, a' % nm, 'Appendix D.4', list(got), list(want), got == want, 'code')
        C.num('  %s disturbance\'s variance q/(2a)' % nm, 'Appendix D.4', p['q'] / (2 * p['a']), '1', 'code', digits=9)
    V = lambda K, p: p['q'] / (2 * (p['a'] + K)) + K * p['rho'] / 2
    K = [math.sqrt(p['q'] / p['rho']) - p['a'] for p in (noisy, clear)]
    C.num('best gain, noisy regime (about)', 'Appendix D.4', K[0], '0.009', 'recomputed')
    C.num('best gain, clear regime', 'Appendix D.4', K[1], '6.6', 'recomputed')
    C.num('variance at the best gain, noisy regime', 'Appendix D.4', V(K[0], noisy), '0.19', 'recomputed')
    C.num('variance at the best gain, clear regime', 'Appendix D.4', V(K[1], clear), '0.14', 'recomputed')
    with tempfile.TemporaryDirectory() as td:
        W.make(td); win = json.load(open(os.path.join(td, 'fig3_window.json')))
    _same(C, 'survivable intervals disjoint for V_bar from 0.190 to 0.856 (full variance)', 'Appendix D.4',
          win['full_variance_window'], [0.190, 0.856], 'recomputed', 3)
    _same(C, 'slow-disturbance formula: 0.200 to 2.236', 'Appendix D.4', win['random_walk_window'], [0.200, 2.236], 'recomputed', 3)


# ---------------------------------------------------------------------------------------------- published-rule ports
def ports(C, quick):
    from ..ports import rules, rloop
    br = _held_broken()
    three = [load_json('criterion', 'ports', 'run', a + '.json')['law']['P_broken'] for a in ('sh', 'rb', 'aif')]
    _same(C, 'the three positives: body broken, least and most', 'Section 3.2', [min(three), max(three)], [0.72, 0.78], 'stored', 2)
    _same(C, 'body broken at the regulator\'s two constant gains and with its own Sigma', 'Section 3.2',
          [br[7.07], br[0.01], _run('design')['law']['P_broken']], [0.59, 0.62, 0.19], 'stored', 2)

    R = rules.make('hgf'); p = rules.RD['hgf']
    C.num('filter port: believed input noise rho-hat', 'Appendix C.1', p['rhohat'], '0.632', 'code')
    got = [p['omega2'], p['kappa'], p['omega1'], rules.n_levels('hgf')]
    C.add('filter port: omega2, kappa, omega1, levels', 'Appendix C.1', got, [-8, 1, 0, 9], got == [-8, 1, 0, 9], 'code')
    C.num('Piray and Daw\'s learner: particles', 'Appendix C.1', rules.RD['pd']['n_particles'], '100', 'code')
    got = [rules.RD['levels'], rules.n_levels('hgf')]
    C.add('filter port: the two level counts compared for fidelity', 'Appendix C.2', got, [7, 9], got == [7, 9], 'code')
    C.num('filter port: spacing of the volatility-mean levels (nats), 9 levels', 'Appendix C.2',
          float(np.mean(np.abs(np.diff(R.theta)))), '1.64', 'recomputed')

    h = load_json('criterion', 'ports', 'run', 'hgf.json')['L2L3_sim']
    r = load_json('criterion', 'ports', 'run_pd_rerun', 'pd.json')['L2L3_sim']
    kern = load_json('criterion', 'ports', 'run_pd_rerun', 'pd.L2L3.json')['all_lambda']['tv']
    C.num('Piray and Daw: largest TV shift on the kernel', 'Appendix C.2', max(kern.values()), '0.90', 'stored')
    C.num('Piray and Daw: largest TV shift in simulation', 'Appendix C.2', r['eps0.01']['max_tv'], '0.064', 'stored')

    for nm, key, res, nrep, T in (('filter', 'hgf', h, 16, 60000), ('Piray and Daw', 'pd', r, 8, 25000)):
        f = rloop.FALLBACK_SIM[key]
        durs = [sum(x['summary'][c]['T'] for c in ('0', '1')) for x in res['laws'].values()]
        ok = (f['nrep'], f['T_rec']) == (nrep, T) and all(abs(t / (nrep * T) - 1) < 0.01 for t in durs)
        C.add('%s simulation: replicas and time units per lambda' % nm, 'Appendix C.3',
              '%d x %g; stored total time %.4g to %.4g' % (f['nrep'], f['T_rec'], min(durs), max(durs)),
              '%d x %d' % (nrep, T), ok, 'code and stored run')

    e = h['eps0.01']
    for lam, paper in (('0.001', '3.63'), ('100.0', '3.28'), ('10.0', '0.36')):
        C.num('filter: wrong-way change at lambda = %g' % float(lam), 'Appendix C.3', e['wrong_way'][lam], paper, 'stored')
    C.num('  the largest of them is the one at lambda = 0.001', 'Appendix C.3', e['max_wrong'], '3.63', 'stored')
    _same(C, 'filter: tolerances at eps = 0.01, 0.05, 0.1', 'Appendix C.3',
          [h['eps%g' % x]['L3_bound'] for x in (0.01, 0.05, 0.1)], [0.071, 0.353, 0.706], 'stored', 3)
    se = [e['wrong_se'][k] for k in ('0.001', '100.0', '10.0')]
    _same(C, 'filter: standard errors of those changes, least and most', 'Appendix C.3', [min(se), max(se)], [0.02, 0.05], 'stored', 2)

    gains = [x['mean_gain'] for x in r['laws'].values()]
    _same(C, 'Piray and Daw: mean gain over every lambda, least and most', 'Appendix C.3', [min(gains), max(gains)], [6.3, 6.9], 'stored', 1)
    e = r['eps0.01']
    lt = max(e['tv'], key=e['tv'].get); lw = max(e['wrong_way'], key=e['wrong_way'].get)
    C.num('Piray and Daw: largest TV shift', 'Appendix C.3', e['max_tv'], '0.064', 'stored')
    C.num('  its standard error', 'Appendix C.3', e['tv_se'][lt], '0.049', 'stored')
    C.num('Piray and Daw: largest wrong-way change', 'Appendix C.3', e['max_wrong'], '0.45', 'stored')
    C.num('  its standard error', 'Appendix C.3', e['wrong_se'][lw], '0.31', 'stored')


# ---------------------------------------------------------------------------------------------- two self-records
def two_setters(C, quick):
    from ..regulator import model as M
    from ..two_setters import model2 as M2, loop2
    Kt = M2.gain_table('read', M2.U_REG, M2.U_REG, M.params()['Ks'])   # levels (s1, s2); level 0 is eager
    C.num('gain with both setters eager', 'Appendix B.7', float(Kt[0, 0]), '7.07', 'code')
    C.num('gain with both setters cautious', 'Appendix B.7', float(Kt[1, 1]), '0.01', 'code')
    C.num('gain when the setters disagree', 'Appendix B.7', float(Kt[0, 1]), '0.266', 'code')
    for arm in ('both_reg', 'reg_rev'):
        st = load_json('self-record', 'two-setters', 'run', arm + '.json')
        C.num('%s: lower edge of the band the table\'s verdicts are computed on' % arm, 'Appendix B.7', st['ref_band']['t0'], '2.90', 'stored')
        ref = _run('design')['criterion']
        tops = [st['ref_band']['thi'][str(e)] for e in loop2.EPS]
        ok = all(abs(t / ref['tau_hi'][str(e)] - 1) < 1e-6 for t, e in zip(tops, loop2.EPS)) and \
            abs(st['ref_band']['t0'] / _run('design')['L5']['eps0.01']['band'][0] - 1) < 1e-6
        C.add('%s: that band is the single-self-record regulator\'s' % arm, 'Appendix B.7', ok, True, ok, 'stored')


# ---------------------------------------------------------------------------------------------- Herce Castanon et al.
def _level_of_interval():
    """the coverage of the interval prior_use() reports: the share of its own bootstrap ratios lying inside it,
    on made-up per-observer values (needs no data)"""
    from ..herce import analysis
    g = np.random.default_rng(0)
    S = {s: {c: dict(bi=float(g.uniform(0.2, 2)), dprime_neutral=float(g.uniform(0.5, 2))) for c in ('lc', 'hv', 'base')}
         for s in range(1, 41)}
    r = analysis.prior_use({'x': S}, np.random.default_rng(1))['x']
    idx = np.random.default_rng(1).integers(0, 40, (10000, 40))
    num, den = [np.array([S[s][c]['bi'] * S[s][c]['dprime_neutral'] for s in range(1, 41)]) for c in ('lc', 'hv')]
    Q = num[idx].mean(1) / den[idx].mean(1)
    return 100 * float(np.mean((Q >= r['ci95'][0]) & (Q <= r['ci95'][1])))


def herce(C, quick):
    from ..designs import similarity as S
    res = load_json('self-record', 'herce', 'results.json')
    st = res['C2']; g = res['R_acc']['group']['exp12']; where = 'Section 4.1; Appendix E.2'
    for c, nm, p in (('base', 'baseline', 83), ('lc', 'low contrast', 69), ('hv', 'high variability', 69)):
        C.num('neutral-trial accuracy, %s, per cent (stored run)' % nm, where, 100 * g[c], str(p), 'stored')
        C.num('neutral-trial accuracy, %s (stored run)' % nm, where, g[c], '%.2f' % (p / 100), 'stored')
    C.num('prior-use ratio, observers (stored run)', where, st['human']['Q_group'], '1.56', 'stored')
    C.num('  level of its interval, per cent', where, _level_of_interval(), '95', 'recomputed (the package\'s estimator)')
    C.num('  interval, lower end (stored run)', where, st['human']['ci95'][0], '1.03', 'stored')
    C.num('  interval, upper end (stored run)', where, st['human']['ci95'][1], '2.47', 'stored')
    C.num('prior-use ratio, noise-blind model (stored run)', where, st['blind']['Q_group'], '2.17', 'stored')
    C.num('prior-use ratio, calibrated observer (stored run)', where, st['opt']['Q_group'], '0.99', 'stored')
    need = S.fisher_rao_ratio(1e-4)
    C.num('precision ratio the bound requires', where, need, '1.21', 'recomputed')
    C.add('  the observers\' ratio is not shown to exceed it (interval reaches below)', where, st['human']['ci95'][0],
          'below %.4f' % need, st['human']['ci95'][0] < need < st['human']['Q_group'], 'stored')

    per = res['C1']['R_match_per_observer']
    ks = [k for k in range(1, len(per) + 1)
          if all(math.isclose(float(np.quantile(per[:k], q)), res['C1']['R_match_exp12'][n], rel_tol=1e-12)
                 for n, q in (('median', .5), ('q10', .1), ('q75', .75), ('q90', .9)))]
    C.add('observers in the two experiments with a prior cue', 'Appendix E.2', ks, 40, ks == [40],
          'stored (the first k per-observer values that give the stored summary of Experiments 1 and 2)')
    C.num('observers the noise-blind model is fitted to', 'Appendix E.2', len(per), '60', 'stored')
    C.num('median ratio of assigned precisions under that model (about)', 'Appendix E.2', float(np.median(per)), '6', 'stored')


# ---------------------------------------------------------------------------------------------- Appendix E designs
def _planned_observers():
    """N in herce.analysis.stage_appe, the planned number of observers"""
    from ..herce import analysis
    for n in ast.walk(ast.parse(inspect.getsource(analysis.stage_appe))):
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple):
            names = [t.id for t in n.targets[0].elts]
            if 'N' in names:
                v = n.value.elts[names.index('N')]
                return v.value if isinstance(v, ast.Constant) else None


def designs(C, quick):
    from ..designs import similarity as S, power as P
    st = load_json('self-record', 'designs', 'similarity.json')
    change = inspect.signature(S.fisher_rao_ratio).parameters['change'].default
    C.num('equivalence bound on judged distance, per cent', 'Section 4.1', 100 * (change - 1), '10', 'code', digits=6)
    lk = st['linked_with_location_order_terms']['sd_lnk']
    for tau, n in ((0.15, 34), (0.10, 19)):
        row = st['N_tost_90']['linked_with_location_order_terms,tau=%.2f' % tau]
        s = math.sqrt(row['sd_total'] ** 2 - lk ** 2)
        C.num('noise in each observer\'s discrimination ratio, row for %d observers' % n, 'Appendix E.2', s, '%.2f' % tau,
              'from the stored SDs', digits=9)
        C.num('observers for 90%% power at sigma_r = %.2f' % tau, 'Appendix E.2', row['N90'], str(n), 'stored')
        p, q = [P.tost_power(k, row['sd_total'], math.log(change)) for k in (n, n - 1)]
        C.add('  %d observers reach 90%% power and %d do not (10%% bound)' % (n, n - 1), 'Appendix E.2',
              '%.4f, %.4f' % (p, q), '>= 0.90 > ', p >= 0.90 > q, 'recomputed from the stored SD')
    C.num('noise in the ratio, per cent', 'Section 4.1',
          100 * math.sqrt(st['N_tost_90']['linked_with_location_order_terms,tau=0.15']['sd_total'] ** 2 - lk ** 2),
          '15', 'from the stored SDs', digits=6)
    C.num('change in assigned precision a 10% change in distance means, per cent', 'Section 4.1',
          100 * (S.fisher_rao_ratio(1e-4) - 1), '21', 'recomputed')
    C.num('observers planned', 'Section 4.1; Appendix E.2', _planned_observers(), '40', 'code')

    w, x1, x2 = P.make_design(1, 420, np.random.default_rng(0))        # the linked design's trials, as run_lo makes them
    within, cross = 2 * len(w), len(x1)
    stored = [d for d in load_json('self-record', 'designs', 'power.json')['designs'] if d['R'] == 5 and d['cross'] == 420]
    C.num('scaling trials per observer', 'Appendix E.2', within + cross, '840', 'code')
    C.add('  within-condition and cross trials', 'Appendix E.2', [within, cross], [420, 420],
          (within, cross) == (420, 420) and stored[0]['trials'] == 840, 'code; stored run')
    thr = [2 * int(n) for n in ('140', '280') if n in st['threshold_sd_ln']]   # two conditions
    pc = 2 * 2 * 200 if '200' in st['precision_check'] else 0                  # two conditions, two prior directions
    tot = [within + cross + t + pc for t in thr]
    C.add('trials per observer in all (near 2,000)', 'Section 4.1; Appendix E.2', tot, 2000,
          len(tot) == 2 and all(round(t, -3) == 2000 for t in tot), 'code and stored runs')
    m = st['linked_with_location_order_terms']['mean_lnk']
    C.add('  mean error over the bound ln 1.1 (a tenth)', 'Appendix E.2', round(m / math.log(change), 3), 0.1,
          round(m / math.log(change), 1) == 0.1, 'stored')


# ---------------------------------------------------------------------------------------------- active inference
def active_inference(C, quick):
    from ..active_inference import geometry as G
    D = lambda a: load_json('self-record', 'active-inference', 'run', a + '.json')
    v = D('verdicts'); hi, lo = D('code_fixed_hi')['rows'], D('code_fixed_lo')['rows']
    best = {k: max(hi[k]['bal_acc'], lo[k]['bal_acc']) for k in hi}
    adm = [k for k in best if best[k] >= 0.6]
    C.add('noise levels where level 1 reaches balanced accuracy 0.6 at some fixed precision', 'Appendix F.2',
          adm, 'the run\'s range, up to 0.7', adm == v['range'] and max(map(float, adm)) == 0.7, 'recomputed from stored runs')
    C.add('lambda = 0.8 sits on the floor of 0.6', 'Appendix F.2', round(best['0.8'], 5), 0.6,
          round(best['0.8'], 3) == 0.6 and '0.8' not in v['range'], 'stored')

    for a in ('code_fixed_hi', 'code_fixed_lo'):
        rows = D(a)['rows']
        vals = [abs(rows[k][x]) for k in rows for x in ('tv', 'wrong_way', 'run')]
        C.add('precision held (%s): shift, wrong-way change and running mass are exactly zero' % a[-2:], 'Appendix F.2',
              max(vals), 0, max(vals) == 0, 'stored')
    got = [v[a]['reading@0.01'] for a in ('code_surrogate', 'belief_surrogate')]
    C.add('blind replay fails reading at eps = 0.01', 'Appendix F.2', got, ['fails'] * 2, got == ['fails'] * 2, 'stored')

    rows = D('belief')['rows']; rng = v['range']
    _same(C, 'expected-precision variant: the gain stays between 0.75 and 0.85', 'Appendix F.2',
          [min(rows[k]['gmin_visited'] for k in rng), max(rows[k]['gmax_visited'] for k in rng)], [0.75, 0.85], 'stored', 6)
    g = [rows[k]['gbar'] for k in sorted(rng, key=float)]; fall = g[0] - g[-1]
    C.num('  fall of the mean gain with noise', 'Appendix F.2', fall, '0.002', 'stored')
    dK = D('belief')['config']['dK']
    C.add('  that fall as a share of the range of gains, per cent (about a tenth of a percent)', 'Appendix F.2',
          round(100 * fall / dK, 3), 0.1, round(100 * fall / dK, 1) == 0.1, 'stored')

    n = len(G.SEQS); st = D('geometry')['categorical']
    got = sorted({x['n_distinct'] for s in st for x in st[s]})
    C.add('observation sequences enumerated', 'Appendix F.3', [n, got], 1024, n == 1024 and got == [1024], 'code; stored run')
