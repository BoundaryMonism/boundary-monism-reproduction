"""Reproduction checks for the Account: the minimal subject model's moment and specious present (Section 11) and its
quality space under a window boundary (Section 9).

Each check recomputes part of a result from the model code, compares it with the stored outputs, and reads the values
behind the Account's statements from the stored outputs. quick=True recomputes a smaller part."""
import json, math, time

from .common import Claims, load_json
from .models import _cmp_all
from ..paths import outputs

WHERE_M, WHERE_Q = 'Account, Section 11', 'Account, Section 9'
QS = [0.002, 0.0447, 1.0]
LAMS = [0.02, 0.2, 2.0, 6.32, 20.0]
QUICK_ARMS = [(0.002, 20.0, 'F'), (0.002, 20.0, 'H7.07'), (0.002, 20.0, 'H0.01'), (1.0, 0.02, 'H7.07')]
FULL_ARMS = QUICK_ARMS + [(q, lam, 'S') for q, lam in ((0.002, 20.0), (0.002, 0.02), (0.002, 6.32), (1.0, 6.32))]


def _norm(x):
    """as read back from JSON, without the timing of the chain's construction"""
    x = json.loads(json.dumps(x, default=float))
    x.pop('build_sec', None)
    return x


def _run(q, lam):
    return load_json('account', 'moment', 'runs', 'one_lam%g_q%g.json' % (lam, q))['result']


def moment(log=print, quick=False):
    from ..moment import analyze, chain, run
    C = Claims('Account: moment and specious present')
    A = load_json('account', 'moment', 'analysis.json')
    new = _norm(analyze.analyse_runs(outputs('account', 'moment', 'runs')))
    _cmp_all(C, 'criteria recomputed from the stored run files equal the stored evaluation', WHERE_M,
             [(k, new[k], A[k]) for k in sorted(set(new) | set(A))], 'recomputed')
    pairs = []
    for q, lam, arm in (QUICK_ARMS if quick else FULL_ARMS):
        t = time.time(); P = chain.world_params('one', q=q, lam=lam); st = _run(q, lam)
        r = run.sigma_arm(P) if arm == 'S' else run.held_arm(P, lam, st['S']['Kmean'] if arm == 'F' else float(arm[1:]))
        pairs.append(('q=%g noise=%g %s' % (q, lam, arm), _norm(r), _norm(st[arm])))
        log('  recomputed arm %s of the world q = %g, noise %g (%.0f s)' % (arm, q, lam, time.time() - t))
    _cmp_all(C, 'recomputed arms equal the stored runs', WHERE_M, pairs, 'recomputed')

    R = {(q, lam): _run(q, lam)['S'] for q in QS for lam in LAMS}
    tau = {k: v['res']['mom']['tau'] for k, v in R.items()}
    spec = {k: max(v['res']['spR']['sp'], v['res']['spS']['sp']) for k, v in R.items()}
    mem = {k: v['res']['mS']['sp'] for k, v in R.items()}

    def span(claim, values, paper, fmt):
        got = fmt % (min(values), max(values))
        C.add(claim, WHERE_M, got, paper, got == paper, 'stored')

    span('specious present in moments, over the one-regime worlds', [spec[k] / tau[k] for k in R], '2.55 to 2.98', '%.2f to %.2f')
    span('specious present over the memory of the self-record\'s own setting', [spec[k] / mem[k] for k in R],
         '2.6 to 785', '%.1f to %.0f')
    span('memory of the self-record\'s own setting (time units)', [mem[k] for k in R], '0.032 to 0.158', '%.3f to %.3f')
    up = all(x[(q, a)] < x[(q, b)] for x in (tau, spec) for q in QS for a, b in zip(LAMS, LAMS[1:]))
    C.add('noise lengthens the moment and the specious present at every volatility', WHERE_M,
          'yes' if up else 'no', 'yes', up, 'stored')
    lo, hi = (0.002, 0.02), (0.002, 20.0)
    C.num('moment, clearest readings (slow world)', WHERE_M, tau[lo], '0.145', 'stored')
    C.num('moment, noisiest readings (slow world)', WHERE_M, tau[hi], '9.45', 'stored')
    C.num('specious present, clearest readings (slow world)', WHERE_M, spec[lo], '0.406', 'stored')
    C.num('specious present, noisiest readings (slow world)', WHERE_M, spec[hi], '25.2', 'stored')
    for lam, m, s in ((2.0, '-0.304', '-0.381'), (6.32, '-0.377', '-0.437')):
        a, b = (0.002, lam), (1.0, lam)
        C.num('noise %g, slow to fast world: change of ln moment' % lam, WHERE_M, math.log(tau[b] / tau[a]), m, 'stored')
        C.num('noise %g, slow to fast world: change of ln specious present' % lam, WHERE_M,
              math.log(spec[b] / spec[a]), s, 'stored')
    vv = A['C4']['volvol']
    for key, what, paper in (('dln_tau', 'moment', '0.040'), ('dln_sp', 'specious present', '0.095')):
        C.num('switching rate of the volatility: largest change of ln %s (below ln 1.25)' % what, WHERE_M,
              max(abs(r[key]) for r in vv), paper, 'stored')
    C.num('volatility: largest change of ln(specious present / moment) (below ln 1.25)', WHERE_M,
          A['C4']['max_abs_dln_ratio_vol'], '0.077', 'stored')
    got = [A['C1']['PASS'], A['C2a']['PASS'], A['C2b']['PASS'], A['C3']['verdict'], A['C4']['C4_volvol'], A['C4']['C4_sep']]
    C.add('preregistered verdicts: closed form; frozen mean gain; current level; reach of the self-record\'s memory; '
          'switching rate of the volatility; separate movement', WHERE_M, got, [True, False, True, 'FAILS', False, False],
          got == [True, False, True, 'FAILS', False, False], 'stored')
    return C


def quality(log=print, quick=False):
    from ..quality import window, opening
    C = Claims('Account: quality space under a window boundary')
    st = {n: load_json('account', 'quality', n + '.json') for n in ('window', 'opening')}
    pairs = []
    for name, mod in (('window', window), ('opening', opening)):
        new = _norm(mod.run())
        pairs += [('%s %s' % (name, k), new.get(k), st[name].get(k)) for k in sorted(set(new) | set(st[name]))]
    _cmp_all(C, 'recomputed window and opening-state results equal the stored ones', WHERE_Q, pairs, 'recomputed')
    w = st['window']; R = w['R']
    C.num('noise coordinate (ln of R\'s spread): width between the two regimes', WHERE_Q, w['strip_width'], '4.885', 'stored')
    ranks = sorted({v['rank_hard'] for v in w['exp_mixture'].values()})
    C.add('rank of the metric over strain histories for one hard window', WHERE_Q, ranks, [1], ranks == [1], 'stored')
    for g, c, paper, what in (('eager', 'noisy', '2.88 to 5.10', 'eager gain, noisy readings'),
                              ('eager', 'clear', '4.03 to 6.97', 'eager gain, clear readings'),
                              ('cautious', 'noisy', '3.81 to 6.67', 'cautious gain, noisy readings'),
                              ('cautious', 'clear', '47.55 to 73.42', 'cautious gain held, clear readings')):
        v = [x['cells_total_ii'] for x in R[g][c]['by_c'].values()]
        got = '%.2f to %.2f' % (min(v), max(v))
        C.add('cells along the strain coordinate, %s' % what, WHERE_Q, got, paper, got == paper, 'stored')
    d = w['d_share_vs_c']
    for k, paper, what in (('eager/clear', '0.47', 'eager gain, clear readings'),
                           ('cautious/noisy', '0.47', 'cautious gain, noisy readings'),
                           ('eager/noisy', '0.00', 'eager gain, noisy readings')):
        C.num('share of the strain coordinate\'s variance owed to the world\'s disturbance, %s' % what, WHERE_Q,
              d[k]['1'], paper, 'stored')
    return C
