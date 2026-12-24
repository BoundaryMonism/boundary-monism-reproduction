"""Claims for the ports' fidelity (criterion paper, Appendix E.6; self-record paper, Appendix C.2)."""
from .common import load_json
from .. import regress


def ports(C, quick):
    from ..ports import fidelity as F, rules
    where = 'criterion, Appendix E.6; self-record, Appendix C.2'
    st = {(n, L): load_json('criterion', 'ports', 'fidelity', '%s_%d.json' % (n, L)) for n, L in F.RUNS}
    if not quick:
        old = st['hgf', 7]['sim_rule']; new = F.rule_side('hgf', 7)
        new = {c: {k: new[c][k] for k in old[c]} for c in old}        # sim.summarize reports two more fields than the stored run
        r = regress.compare({'a': new}, {'a': old}, keys=('a',))
        C.add('the filter simulated afresh equals the stored run (%d values)' % r['n'], where + ' (source run)', 'max rel diff %.1e' % r['max_rel'],
              '< 1e-9', r['pass'], 'recomputed')
    got = {k: F.passes(F.judge(v['exact'], v['sim_rule'])) for k, v in st.items()}
    show = lambda want: sorted('%s %d' % k for k, v in got.items() if v is want)
    C.add('ports within the tolerances (rule, levels)', where, show(True), ['aif 7', 'bog 9', 'rb 7', 'sh 7'],
          show(True) == ['aif 7', 'bog 9', 'rb 7', 'sh 7'], 'judged from the stored laws and simulations')
    C.add('the filter at 7 and 9 levels', where, 'fails, fails' if not (got['hgf', 7] or got['hgf', 9]) else got, 'fails, fails',
          not (got['hgf', 7] or got['hgf', 9]), 'judged from the stored laws and simulations')
    low = [st['hgf', L]['fidelity'][c]['d_mean_lnK'] for L in (7, 9) for c in ('0', '1')]
    C.add('the filter\'s port sets a lower mean log gain than the rule, both regimes', where, '%.2f to %.2f nats below' % (min(low), max(low)),
          'below', min(low) > 0, 'stored')
    arms = ['sh', 'rb', 'aif', 'bog', 'bog_yblind', 'hgf', 'pd']
    br = [load_json('criterion', 'ports', 'run', a + '.json')['law']['P_broken'] for a in arms]; want = [0.78, 0.72, 0.74, 0.66, 0.51, 0.83, 0.575]
    C.add('time the body is broken under each column of Table E2', 'criterion, Table E2', [round(x, 3) for x in br], want,
          [round(x, 3 if w == 0.575 else 2) for x, w in zip(br, want)] == want, 'stored')
    th = sorted(rules.make('hgf', rd=F.design('hgf', 9)).theta); gap = th[1] - th[0]
    C.num('spacing of the filter\'s levels (9 levels), nats', where, float(gap), '1.64', 'recomputed')
    pd = load_json('criterion', 'ports', 'run_pd_rerun', 'pd.json')
    k, s = (max(pd[x]['all_lambda']['tv'].values()) for x in ('L2L3', 'L2L3_sim'))
    C.num('Piray and Daw: largest shift over every noise level, on the kernel', 'self-record, Appendix C.2', k, '0.90', 'stored')
    C.num('Piray and Daw: largest shift over every noise level, in simulation', 'self-record, Appendix C.2', s, '0.064', 'stored')
