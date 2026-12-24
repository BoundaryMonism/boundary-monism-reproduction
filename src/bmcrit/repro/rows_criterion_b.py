"""Claims for the sentences of the criterion paper (Sections 8.7, 8.8, 10 and Appendix E) whose printed numbers the
checks `regulator`, `two_setters` and `ports` did not already compare."""
import glob, json, math, os

import numpy as np

from ..paths import outputs
from .common import load_json, stored_units, selections

EPS = [0.01, 0.05, 0.1]
S872, E1_, E2_ = 'Section 8.7', 'Appendix E.1', 'Appendix E.2'


def _reg(*p): return load_json('criterion', 'regulator', *p)


def regulator(C, quick):
    from .. import units
    from ..regulator import loop, model as M
    from .criterion import all_regions, canon, nstates, ARMS
    U = stored_units('criterion', 'regulator')
    P = M.params(); inp = _reg('inputs.json')
    ch = units.stationary_for(units.setup('loopv2', 'design'))
    _, _, Q, G, lab, pi, _, _ = ch
    C.num('regulator: states of the chain', S872 + '; Appendix E.1', int(Q.shape[0]), 48600, 'recomputed')
    sel_u = U['loopv2_design_B+R+Y+Sg']
    d = {r['eps']: r for r in sel_u['rows']['CR2']}
    for e, a, b in zip(EPS, ('5.201', '28.158', '60.264'), (['C', 'D', 'I'], ['D', 'I'], ['D'])):
        x = d[e]
        C.num('{B, R, Y, Sigma}: band lower edge at eps = %g' % e, E2_, x['band'][0], '2.902', 'stored')
        C.num('{B, R, Y, Sigma}: band top at eps = %g' % e, E2_, x['band'][1], a, 'stored')
        C.add('{B, R, Y, Sigma}: placement (a) and frozen parents at eps = %g (W is part D)' % e, E2_,
              '%s, %s' % (x['placement'], sorted(x['conditions'])), 'a, %s' % b, x['placement'] == 'a' and sorted(x['conditions']) == b, 'stored')
    C.num('{B, R, Y, Sigma}: band lower edge at eps = 0.05, two decimals', S872, d[0.05]['band'][0], '2.90', 'stored')
    C.num('{B, R, Y, Sigma}: band top at eps = 0.05, two decimals', S872, d[0.05]['band'][1], '28.16', 'stored')
    C.num('{B, R, Y, Sigma}: gap degree d_k', E2_, sel_u['info']['edge']['D_k'], '4.93', 'stored')
    tol = math.log(1 + loop.EPS[1])
    C.num('tolerance as a difference of closure exponents, ln(1 + 0.05)', S872, tol, '0.049', 'recomputed')
    C.add('the grid tolerance read in Section 8.7 is eps = 0.05, a factor 1.05', S872, 1 + loop.EPS[1], '1.05',
          round(1 + loop.EPS[1], 2) == 1.05, 'recomputed')
    e5 = {r['eps']: r for r in U['loopv2_err_lo_B+R+Y']['rows']['CR2']}[0.05]
    C.add('error-size variant {B, R, Y}: Delta_law within the tolerance at eps = 0.05', S872, round(e5['dlaw'][1], 4),
          'at most ln 1.05', e5['dlaw'][1] <= tol, 'stored')

    # every proper sub-region holding B (without B the label is not carried)
    margins = {}
    for sub in ('B', 'B+R', 'B+Y', 'B+Sg', 'B+R+Y', 'B+R+Sg', 'B+Y+Sg'):
        for r in U['loopv2_design_' + sub]['rows']['CR2']:
            margins[sub, r['eps']] = (r['dlaw'][1] - math.log(1 + r['eps']), r['why'])
    lo = min(m for m, _ in margins.values())
    C.add('proper sub-regions of {B, R, Y, Sigma} holding B: least excess of Delta_law over ln(1 + eps)', S872, round(lo, 3),
          'more than 2.7', lo > 2.7 and all(w == 'own return' for _, w in margins.values()), 'stored')

    tops = [t for a in ARMS for t in inp['arms'][a]['tau_hi'].values() if isinstance(t, float) and t > 0.5]
    C.add('largest band top over the three variants', S872, round(max(tops), 3), 'at most 61', max(tops) <= 61, 'stored')

    C.num('regulator: stationary mass of the broken body', E1_, float(pi[lab == 1].sum()), '0.194', 'recomputed')
    C.num('regulator: fraction of time broken', S872, float(pi[lab == 1].sum()), '0.19', 'recomputed')
    m = float(pi[lab == 1].sum())
    C.add('the label is degenerate at eps = 0.2 (mass at most eps)', E1_, round(m, 4), 'at most 0.2', m <= 0.2, 'recomputed')
    C.add('tolerance grid', E1_, str(list(loop.EPS)), '[0.01, 0.05, 0.1]', list(loop.EPS) == [0.01, 0.05, 0.1], 'recomputed')

    err = U['loopv2_err_lo_B+R+Y']
    C.num('error-size variant: rise threshold on |y\'|', 'Appendix E.1', P['ce'], '2.25', 'recomputed')
    C.num('error-size variant: fraction of time broken', 'Appendix E.1', err['P_broken'], '0.628', 'stored')
    C.num('error-size variant: fraction of time broken, two decimals', S872, err['P_broken'], '0.63', 'stored')
    for r, a in zip(err['rows']['CR2'], ('3.05', '16.34', '34.91')):
        C.num('error-size variant: band top at eps = %g' % r['eps'], E1_, r['tau_hi'], a, 'stored')

    tab = loop.oracle_table(log=lambda *a: None)
    C.num('oracle variant: refresh rate of Y', E1_, P['ry'], 200, 'recomputed')
    C.num('oracle variant: fall probability per refresh', E1_, P['qd'], '0.1', 'recomputed')
    C.num('oracle variant: mean rise probability per refresh, noisy regime', E1_, tab[0], '0.531', 'recomputed')
    C.num('oracle variant: mean rise probability per refresh, clear regime (in units of 1e-4)', E1_, tab[1] * 1e4, '1.91', 'recomputed')
    orc = U['loopv2_oracle_B+R+Y']
    C.num('oracle variant: fraction of time broken', E1_, orc['P_broken'], '0.368', 'stored')
    for r, a in zip(orc['rows']['CR2'], ('5.17', '27.99', '60.86')):
        C.num('oracle variant: band top at eps = %g' % r['eps'], E1_, r['tau_hi'], a, 'stored')

    # the diagnostic of {B, R, Y}'s failure (python -m bmcrit.regulator.diagnostic)
    g = _reg('diagnostic.json')
    C.num('{B, R, Y}: closure exponent of the replaced law with I\'s reaction restored, span 5.2', E2_,
          g['D_replaced_I_restored_at_5p2'], '3.214', 'stored')
    C.num('{B, R, Y}: closure exponent of the replaced law, span 5.2', E2_, g['D_replaced_at_5p2'], '3.215', 'stored')
    diff = max(abs(a - b) for a, b in zip(g['D_chain'], g['D_chain_I_averaged']))
    C.add('averaging I\'s moves alone: largest change of the chain\'s closure exponent over %d spans up to 60' % len(g['spans']), E2_,
          round(diff, 4), 'at most 0.029', round(diff, 3) <= 0.029 and max(g['spans']) >= 60 - 1e-9, 'stored')

    clear = {k[len('loopv2_design_clear_'):]: v['rows']['CR2'] for k, v in U.items() if k.startswith('loopv2_design_clear_')}
    s = selections(clear, [0.01])[0.01]
    x = {r['eps']: r for r in clear['B+R+Y']}[0.01]
    C.add('clear regime only: selection at eps = 0.01, placement (b)', E2_, '%s, %s' % (s, x['placement']), "['B+R+Y'], b",
          s == ['B+R+Y'] and x['placement'] == 'b', 'stored')
    C.num('clear regime only: band lower edge at eps = 0.01', E2_, x['band'][0], '1.000', 'stored')
    C.num('clear regime only: band top at eps = 0.01', E2_, x['band'][1], '5.031', 'stored')
    C.num('clear regime only: stationary mass of the broken body', E2_, U['loopv2_design_clear_B+R+Y']['P_broken'], '0.043', 'stored')

    regs = all_regions()
    C.num('regions containing B', 'Appendix E.3', len(regs), 64, 'recomputed')
    C.num('regions containing B and holding I or C', 'Appendix E.3', sum('I' in r or 'C' in r for r in regs), 48, 'recomputed')

    # the regions not computed, per variant
    sizes = set(); counts = []
    for arm in ARMS:
        have = set()
        for k in U:
            for fam in ('loopv2', 'regfull'):
                pre = '%s_%s_' % (fam, arm)
                if k.startswith(pre) and not k[len(pre):].startswith(('noisy', 'clear')): have.add(canon(k[len(pre):]))
        miss = [r for r in regs if canon(r) not in have and
                not os.path.exists(outputs('criterion', 'regulator', 'region_set', '%s.region.%s.json' % (arm, canon(r))))]
        counts.append(len(miss)); sizes |= {nstates(r) for r in miss}
    C.add('regions not computed: their projected state counts (three per variant)', 'Appendix E.3',
          '%s, %s per variant' % (sorted(sizes), counts), '24,300 or 48,600', sorted(sizes) == [24300, 48600] and counts == [3, 3, 3], 'recomputed')

    # regions adding W to a region without C, at eps = 0.01
    t0s = []; whys = set()
    for arm in ARMS:
        found = {}
        for f in glob.glob(outputs('criterion', 'regulator', 'region_set', '%s.region.*.json' % arm)):
            found[canon(f.split('.region.')[1][:-5])] = f
        for k in U:
            if k.startswith('regfull_%s_' % arm): found[canon(k.split(arm + '_', 1)[1])] = None
        for reg, f in found.items():
            p = reg.split('+')
            if 'D' not in p or 'C' in p or 'I' in p: continue
            u = U.get('regfull_%s_%s' % (arm, reg)) or json.load(open(f))
            t0s.append(u['info']['edge']['t_mix'])
            rows = u['rows']['CR2'] if isinstance(u['rows'], dict) else u['rows']
            whys |= {r['why'] for r in rows if r['eps'] == 0.01}
    C.add('regions adding W (no C, no I): excluded at eps = 0.01 by an empty band', 'Appendix E.3', str(sorted(whys)),
          'empty band', bool(whys) and whys <= {'tau_hi < t0', 'no candidate range'}, 'stored')
    C.num('regions adding W: least lower edge', 'Appendix E.3', min(t0s), '4.4', 'stored')
    C.num('regions adding W: greatest lower edge', 'Appendix E.3', max(t0s), '8.6', 'stored')
    top = max(inp['arms'][a]['tau_hi']['0.01'] for a in ARMS)
    C.add('largest band top at eps = 0.01 over the variants', 'Appendix E.3', round(top, 4), 'at most 5.2', round(top, 1) <= 5.2, 'stored')

    w = {r['eps']: r for r in U['regfull_err_lo_B+R+Y+Sg+D']['rows']['CR2']}[0.05]
    C.num('error-size variant {B, R, Y, Sigma, W}: interaction threshold at eps = 0.05', 'Appendix E.3', tol, '0.0488', 'recomputed')
    C.num('error-size variant {B, R, Y, Sigma, W}: interaction passes by', 'Appendix E.3', w['delta'][0] - tol, '0.0025', 'stored')

    # the plain stationary marginal
    Rg = ch[0].Region(Q, G, lab, pi, ['B']); Rg.replaced()
    intact = np.unique(Rg.iS[lab == 0])
    C.num('pi_S: weight on intact states', 'Appendix E.4', float(pi[lab == 0].sum()), '0.81', 'recomputed')
    C.num('c_S: weight on intact states', 'Appendix E.4', float(Rg.cS[intact].sum()), '0.5', 'recomputed')
    cs = lambda arm, reg: {r['eps']: r for r in _reg('region_set', '%s.cspi.%s.json' % (arm, reg))['rows']}
    a = cs('design', 'B+R+Y')
    C.add('regulator {B, R, Y} under pi_S fails own return', 'Appendix E.4', ', '.join(a[e]['why'] for e in EPS), 'own return',
          all(a[e]['why'] == 'own return' for e in EPS), 'stored')
    C.num('regulator {B, R, Y} under pi_S: least Delta_law', 'Appendix E.4', min(a[e]['dlaw'][0] for e in EPS), '0.27', 'stored')
    C.num('regulator {B, R, Y} under pi_S: largest Delta_law', 'Appendix E.4', max(a[e]['dlaw'][1] for e in EPS), '1.20', 'stored')
    b = cs('design', 'B+R+Y+Sg'); mine = {r['eps']: r for r in sel_u['rows']['CR']}
    for e, v in zip(EPS, ('0.0013', '0.0181', '0.0454')):
        C.num('regulator {B, R, Y, Sigma} under pi_S: largest Delta_law at eps = %g' % e, 'Appendix E.4', b[e]['dlaw'][1], v, 'stored')
    for e, under_c, under_pi in ((0.01, '0.0093', '0.0087'), (0.1, '0.0666', '0.0499')):
        C.num('{B, R, Y, Sigma}: own-return margin under c_S at eps = %g' % e, 'Appendix E.4',
              math.log(1 + e) - mine[e]['dlaw'][1], under_c, 'stored')
        C.num('{B, R, Y, Sigma}: own-return margin under pi_S at eps = %g' % e, 'Appendix E.4',
              math.log(1 + e) - b[e]['dlaw'][1], under_pi, 'stored')
    a = cs('err_lo', 'B+R+Y')
    C.num('error-size {B, R, Y} under pi_S: least Delta_law', 'Appendix E.4', min(a[e]['dlaw'][0] for e in EPS), '-0.52', 'stored')
    C.num('error-size {B, R, Y} under pi_S: largest Delta_law', 'Appendix E.4', max(a[e]['dlaw'][1] for e in EPS), '-0.49', 'stored')
    b = cs('err_lo', 'B+R+Y+Sg')
    got = [e for e in EPS if b[e]['admitted']]
    C.add('error-size {B, R, Y, Sigma} under pi_S: tolerances at which it is admitted', 'Appendix E.4', str(got), '[0.05, 0.1]',
          got == [0.05, 0.1], 'stored')


def two_setters(C, quick):
    """python -m bmcrit.two_setters.cut_leaks: spans are the band's lower edge and its tops at eps = 0.05 and 0.1"""
    g = load_json('self-record', 'two-setters', 'cut_leaks.json')
    for off, nm in (('Sg', 'Sigma'), ('Sg2', 'Sigma2')):
        ratios = [c / q for c, q in zip(g['cut_' + off][0], g['chain'][0])]
        C.add('two copies: intact value\'s leak with %s cut off, over the chain\'s, at the band\'s edge and two tops' % nm,
              'criterion paper Section 8.7', ', '.join('%.2f' % x for x in ratios), 'about 4.5 (nearest half)',
              all(round(2 * x) / 2 == 4.5 for x in ratios), 'stored')


def ports(C, quick):
    from ..ports import rules
    U = stored_units('criterion', 'ports')
    run = lambda a: load_json('criterion', 'ports', 'run', a + '.json')
    four = ('sh', 'rb', 'aif', 'bog')
    held = lambda a: [r for k, v in U.items() if k.startswith('ports_%s_' % a) and not k.startswith('ports_bog_yblind_')
                      and 'Sg' in k[len('ports_%s_' % a):].split('+') for r in v['rows']['CR2']]
    top = max(r['tau_hi'] for a in four for r in held(a) if r.get('tau_hi') is not None)
    C.add('four rules of Table 5: largest band top of a region holding the rule\'s variable', 'Section 8.8',
          round(top, 3), 'at most 30', top <= 30, 'stored')
    broken = [run(a)['law']['P_broken'] for a in four]
    C.num('four rules of Table 5: least fraction of time broken', 'Section 8.8', min(broken), '0.66', 'stored')
    C.num('four rules of Table 5: greatest fraction of time broken', 'Section 8.8', max(broken), '0.78', 'stored')
    reg = load_json('criterion', 'regulator', 'units', 'loopv2_design_B+R+Y+Sg.json')
    C.num('fraction of time broken with the self-record', 'Section 8.8', reg['P_broken'], '0.19', 'stored')

    states = {os.path.basename(f): json.load(open(f))['N'] for f in glob.glob(outputs('criterion', 'ports', 'units', '*.json'))}
    C.num('largest computed chain, states', 'Section 10', max(states.values()), 145800, 'stored')
    spins = max(json.load(open(f))['n_states'] for f in glob.glob(outputs('criterion', 'grain', 'arm_*.json'))
                if 'n_states' in json.load(open(f)))
    C.num('most parts: spins of the largest grain (2^n states)', 'Section 10', int(round(math.log2(spins))), 10, 'stored')

    five = ('sh', 'rb', 'aif', 'bog', 'hgf')
    levels = sorted(rules.n_levels(a) for a in five)
    C.num('ports: fewest levels', 'Appendix E.6', levels[0], 7, 'recomputed')
    C.num('ports: most levels', 'Appendix E.6', levels[-1], 9, 'recomputed')
    C.num('ports: smallest gain of every port', 'Appendix E.6', float(min(rules.gains(name=a).min() for a in five)), '0.01', 'recomputed')
    C.num('ports: largest gain of every port', 'Appendix E.6', float(max(rules.gains(name=a).max() for a in five)), '7.07', 'recomputed')
    steps = np.diff(rules.make('hgf').theta)
    C.num('filter port: spacing of the levels of its mean, nats', 'Appendix E.6', float(steps.max()), '1.64', 'recomputed')

    # Table E2
    arms = ('sh', 'rb', 'aif', 'bog', 'bog_yblind', 'hgf', 'pd')
    heads = ('Sage-Husa', 'Eq. 55', 'Feldman-Friston', 'Eq. 17', 'Eq. 17 blind', 'HGF', 'Piray-Daw')
    OR, BE, NP, ad = 'OR', 'BE', 'NP', 'adm'
    def c(s): return s.split()
    E2 = {'B': ['OR OR OR'] * 7,
          'B+R': ['BE OR OR', 'BE BE OR', 'BE BE OR', 'BE OR OR', 'OR OR OR', 'OR OR OR', 'OR OR OR'],
          'B+Y': ['OR OR OR'] * 7,
          'B+Sg': ['BE BE BE'] * 7,
          'B+R+Y': ['BE adm adm', 'BE BE adm', 'BE BE adm', 'BE OR OR', 'NP adm adm', 'NP NP NP', 'NP NP NP'],
          'B+R+Sg': ['BE BE BE'] * 7,
          'B+Y+Sg': ['BE BE BE'] * 7,
          'B+R+Y+Sg': ['BE BE BE'] * 7,
          'B+R+Y+Sg+I': ['BE BE BE'] * 7}
    word = {'own return': OR, 'interaction': 'IN', 'no placement at tau_hi': NP, 'tau_hi < t0': BE, 'no candidate range': BE, 'degenerate': BE}
    for j, (a, h) in enumerate(zip(arms, heads)):
        diffs = []
        for reg_, cells in E2.items():
            rows = {r['eps']: r for r in U['ports_%s_%s' % (a, reg_)]['rows']['CR2']}
            got = [ad if rows[e].get('admitted') else word.get(rows[e]['why'], rows[e]['why']) for e in EPS]
            if got != c(cells[j]): diffs.append('%s %s vs %s' % (reg_, ' '.join(got), cells[j]))
        C.add('%s: Table E2 column (9 regions x 3 tolerances)' % h, 'Table E2', 'all equal' if not diffs else '; '.join(diffs),
              'as printed', not diffs, 'stored')
    for a, h, v in zip(arms, heads, ('0.78', '0.72', '0.74', '0.66', '0.51', '0.83', '0.575')):
        C.num('%s: fraction of time broken' % h, 'Appendix E.6', run(a)['law']['P_broken'], v, 'stored')
