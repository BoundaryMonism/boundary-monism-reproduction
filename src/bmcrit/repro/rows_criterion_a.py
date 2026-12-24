"""Further claims of the criterion paper's checks: the printed numbers of sentences in Sections 3, 4.4, 5, 6, 8.2,
8.4 and Appendices B to D, including Tables D1 and D2."""
import glob, inspect, json, math, os
import numpy as np

from .common import Claims, load_json
from ..paths import outputs

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]


def _json(*p):
    return load_json('criterion', *p)


def _jsonl(*p):
    return [json.loads(l) for l in open(outputs('criterion', *p))]


# ---------------------------------------------------------------------------------------------- textbook
def textbook(C, quick, evs):
    from ..textbook import engine as T
    from .criterion import score, CASES, AGREE
    sc = {n: score(n, evs[n]) for n in CASES}
    agree = sum(a for a, _ in sc.values()); total = sum(n for _, n in sc.values())
    inter = ['A2', 'A2b']
    bad_i = sum(sc[n][1] - sc[n][0] for n in inter)
    how = 'stored' if quick else 'recomputed'
    C.add('agreement, and the disagreements in the two intermediate barrier regimes', 'Introduction; Section 8.2',
          '%d of %d; %d of %d in A2, A2b' % (agree, total, bad_i, total - agree), '88 of 110; 20 of 22',
          (agree, total, bad_i, total - agree) == (88, 110, 20, 22), how)
    ai = sum(sc[n][0] for n in inter); ni = sum(sc[n][1] for n in inter)
    C.add('intermediate regimes agree with none; agreement without them', 'Section 8.2',
          '%d of %d; %d of %d' % (ai, ni, agree - ai, total - ni), '0 of 20; 88 of 90',
          (ai, ni, agree - ai, total - ni) == (0, 20, 88, 90), how)
    full = sum(a == n for a, n in sc.values()); part = sum(0 < a < n for a, n in sc.values())
    C.add('rows of Table 4: all, in full agreement, in partial agreement', 'Section 8.2', [len(sc), full, part], [10, 7, 1],
          [len(sc), full, part] == [10, 7, 1], how)
    X = {n: evs[n]['regions']['X'] for n in inter}
    ok = all(g['admitted'] and g['placement'] == 'a' and g['F'] == ['B'] for n in inter for g in X[n]['grid'])
    C.add('intermediate barrier: verdicts; the well admitted at every tolerance with the barrier frozen', 'Section 8.2',
          '%d verdicts; %s' % (ni, 'admitted, (a) frozen' if ok else 'not all'), '20 verdicts; admitted, (a) frozen',
          ni == 20 and ok, how)
    gaps = [max(abs(g['gaps_top']['B']) for g in X[n]['grid']) for n in inter]
    C.add('intermediate barrier: frozen law against the leak at the band top, largest gap (A2, A2b), nats', 'Section 8.2',
          '%.4f, %.4f' % tuple(gaps), 'within 0.018, 0.036',
          0.017 < gaps[0] <= 0.018 and 0.035 < gaps[1] <= 0.036, how)
    ratios = []; switches = []
    for n in inter:
        cs = T.build_case(n); Q = cs['Q']; lab = cs['lab']; b = cs['c']['B']
        texit = min(1 / np.min(-np.linalg.eigvals(Q[np.ix_(lab == a, lab == a)]).real) for a in (0, 1))
        rate = Q[b[:, None] != b[None, :]].max()
        ratios += [g['tau_hi'] / texit for g in X[n]['grid']]
        switches += [g['tau_hi'] * rate for g in X[n]['grid']]
    C.add('intermediate barrier: band top over the label\'s exit time', 'Section 8.2',
          '%.4f to %.4f' % (min(ratios), max(ratios)), '0.003 to 0.17',
          (round(min(ratios), 3), round(max(ratios), 2)) == (0.003, 0.17), 'recomputed')
    C.add('intermediate barrier: mean number of barrier switches over the band, largest', 'Section 8.2',
          '%.3f' % max(switches), 'at most about 0.2', round(max(switches), 1) == 0.2, 'recomputed')
    s = evs['S1F']['regions']['F+D']; g = s['grid'][0]; tf = s['window']['t_f']
    C.add('follower with driver at eps = 0.01: tau_hi, t0, t_f; admitted although tau_hi < t_f', 'Section 8.2',
          '%.3f, %.3f, %.3f; %s' % (g['tau_hi'], g['t0'], tf, g['admitted']), '0.270, 0.133, 0.302; True',
          (round(g['tau_hi'], 3), round(g['t0'], 3), round(tf, 3)) == (0.270, 0.133, 0.302) and g['eps'] == 0.01
          and g['admitted'] and g['tau_hi'] < tf, how)
    fol = [evs[n]['regions']['F'] for n in ('S1F', 'S2F')]
    tv = min(x['TV0'] for r in fol for x in r['grid'])
    empty = all(x['band'] is None and not x['admitted'] for r in fol for x in r['grid'])
    C.add('follower alone: empty band at every tolerance; the driver distinguishes its values (TV)', 'Section 8.2',
          '%s; %.4f' % ('empty' if empty else 'not empty', tv), 'empty; at least 0.992', empty and tv >= 0.992, how)
    y = evs['H1']['regions']['Y']['grid']
    tv = y[2]['TV0']; av = [x['gaps_top']['-'] for x in y]
    C.add('slow variable: TV of the weather; miss of the averaged law at the top over the grid', 'Section 8.2',
          '%.4f; %.2f to %.2f' % (tv, min(av), max(av)), '0.0006; 0.44 to 0.96',
          (round(tv, 4), round(min(av), 2), round(max(av), 2)) == (0.0006, 0.44, 0.96)
          and all(x['admitted'] and x['placement'] == 'b' for x in y), how)


# ---------------------------------------------------------------------------------------------- holder cases
def _case_params():
    """the arguments each holder case of dense.stable.CASES passes to its chain builder"""
    from ..dense import stable as S
    H = S.H; names = ('case_tilt', 'case_trap', 'case_combo')
    old = {n: getattr(H, n) for n in names}
    try:
        for n in names: setattr(H, n, lambda *a, _n=n: (_n, a))
        got = {k: mk() for k, mk in S.CASES if k.split()[-1] != 'bowl' and k.split()[0] in ('strong', 'weak', 'two-tilt')}
    finally:
        for n, f in old.items(): setattr(H, n, f)
    combo = {k: v.default for k, v in inspect.signature(old['case_combo']).parameters.items()}
    return got, combo


def _pade_gaps():
    """|eigendecomposition - Pade| on D of every law, in ln(1.05), at spans up to and above 1e3; decades of rates"""
    from ..dense import stable as S, criterion as K
    out = {}
    with S.stable_numerics():
        for name, mk in S.CASES:
            if name not in ('strong tilt 1e-6', 'trap 1e-6', 'trap 1e-3'): continue
            K._CACHE.clear(); B = mk()
            off = np.abs(B['Q'] - np.diag(np.diag(B['Q']))); off = off[off > 0]
            res = dict(decades=math.log10(off.max() / off.min()), below=0.0, above=0.0)
            for t in (10, 100, 300, 1000, 3000, 1e4, 5e4):
                d = [abs(K.Dval(B, 'cl', t) - S.D2(B['Q'], B['starts'], B['lab'], t)),
                     abs(K.Dval(B, 'r', t) - S.D2(B['Qr'], B['starts'], B['lab'], t))]
                d += [abs(B['FL'][F].D(t) - S.D2_flaw(B['FL'][F], t)) for F in ((), tuple(B['Env']))]
                k = 'below' if t <= 1000 else 'above'
                res[k] = max(res[k], max(d) / math.log(1.05))
            out[name] = res
        K._CACHE.clear()
    return out


def holders(C, quick):
    from ..dense import stable as S
    by = {(x['case'], x['eps']): x for x in _json('holders', 'records.json')}
    at = lambda c: by[(c, 0.05)]
    pc = _json('holders', 'precision_check.json')

    fb = at('fixed bowl'); m = pc['fixed bowl']; stay = 1 - math.exp(-m['D80'])
    texit = min(1 / v['l1'] for v in fb['full'])
    C.add('fixed bowl at eps = 0.05: settling time; probability of the starting well at tau_hi; exit time; band', 'Section 3',
          '%.3f; %.3f at %.1f; %.3g; [%.3f, %.1f]' % (fb['t0'], stay, m['mpcheck_tau_hi'], texit, *fb['band']),
          '0.13; 0.95 at 622.8; 1.1e4; [0.128, 622.8]',
          (round(fb['t0'], 2), round(stay, 2), round(m['mpcheck_tau_hi'], 1), round(texit, -3), round(fb['band'][0], 3),
           round(fb['band'][1], 1)) == (0.13, 0.95, 622.8, 11000, 0.128, 622.8), 'stored')

    x = at('strong tilt 1e-6'); g = x['gaps_top']
    C.add('strong slow tilt: misses of the frozen and averaged laws at the top; band empty', 'Section 4.4',
          '%.2f, %.2f; %s' % (g['t'], g['-'], x['band']), '2.75, -2.30; None',
          (round(g['t'], 2), round(g['-'], 2)) == (2.75, -2.30) and x['band'] is None, 'stored')

    x = at('strong tilt 30'); g = x['gaps_top']
    C.add('strong fast tilt: TV; misses of the averaged and frozen laws', 'Section 4.4',
          '%.1g; %.2f, %.2f' % (x['TV0'], g['-'], g['t']), '4e-6; 0.42, -1.56',
          '%.0e' % x['TV0'] == '4e-06' and (round(g['-'], 2), round(g['t'], 2)) == (0.42, -1.56), 'stored')
    C.add('strong fast tilt: plateau from; band; label places itself', 'Section 4.4',
          '%.1f; [%.2f, %.1f]; %s' % (x['band'][0], *x['band'], x['placement']), '24.6; [24.59, 326.5]; L',
          (round(x['band'][0], 1), round(x['band'][0], 2), round(x['band'][1], 1)) == (24.6, 24.59, 326.5)
          and x['placement'] == 'L' and not x['conditions'], 'stored')

    d = _json('per-value-evaluation', 'local.flame.json')['flame_loop']['dlaw']['0.05']['CR2']
    C.add('flame drawing its supply: Delta_law from, to, against ln 1.05', 'Section 5.1',
          '%.3f, %.3f; %.4f' % (d[0], d[1], math.log(1.05)), '0.057, 0.320; 0.0488',
          (round(d[0], 3), round(d[1], 3), round(math.log(1.05), 4)) == (0.057, 0.320, 0.0488)
          and at('flame supply')['verdict'] == 'own return', 'stored')

    x = at('weak tilt 1e-6'); fr = x['field_removal_top']
    C.add('weak slow tilt: change of D_cl on removing the tilt, above ln 1.05; P_e', 'Section 7',
          '%.3f; %.3f' % (fr, x['P_e']), '0.059 > ln 1.05; 0.342',
          (round(fr, 3), round(x['P_e'], 3)) == (0.059, 0.342) and fr > math.log(1.05), 'stored')

    h2 = lambda e: -e * math.log(e) - (1 - e) * math.log(1 - e)
    bound = 1 - h2(0.05) / math.log(2)
    C.add('Fano bound on I(L; parents)/H(L) at eps = 0.05, H(L) = ln 2', 'Appendix B', '%.4f' % bound, '0.714',
          round(bound, 3) == 0.714, 'recomputed')

    got, combo = _case_params()
    rates = sorted(a[0] for k, (n, a) in got.items() if k.startswith('strong'))
    strong_h = sorted({a[1] for k, (n, a) in got.items() if k.startswith('strong')})
    weak = got['weak tilt 1e-6'][1]
    C.add('tilt cases: strong h and rates; weak h and rate', 'Appendix C.1',
          'h=%s r=%s; h=%g r=%g' % (strong_h, rates, weak[1], weak[0]), 'h=[3.0] r=[1e-06, 0.001, 30, 3000]; h=0.3 r=1e-06',
          strong_h == [3] and rates == [1e-6, 1e-3, 30, 3000] and weak == (1e-6, 0.3), 'recomputed')
    two = (combo['h_slow'], combo['r_slow'], combo['h_fast'], combo['r_fast'])
    C.add('two-tilt ball: weak h and rate, strong h and rate', 'Appendix C.1', str(two), '(0.3, 1e-06, 3.0, 30.0)',
          got['two-tilt'] == ('case_combo', ()) and two == (0.3, 1e-6, 3, 30), 'recomputed')

    p = _pade_gaps(); s = p['strong tilt 1e-6']; traps = [p['trap 1e-6'], p['trap 1e-3']]
    C.add('Pade against high precision, slow tilt: largest difference up to and above span 1e3, in ln(1.05)', 'Appendix D.1',
          '%.2g; %.2g' % (s['below'], s['above']), 'agrees to about 1e3; several ln(1+eps) above',
          s['below'] < 1 and s['above'] >= 2, 'recomputed')
    C.add('Pade against high precision, moving traps above span 1e3, in ln(1.05)', 'Appendix D.1',
          ', '.join('%.3g nats' % (t['above'] * math.log(1.05)) for t in traps), 'several nats',
          all(t['above'] * math.log(1.05) > 1.5 for t in traps), 'recomputed')
    from ..dense import stable as S2, criterion as K
    dec = []; leak = []
    with S2.stable_numerics():
        for name, mk in S2.CASES:
            if not name.startswith(('fixed', 'strong', 'weak', 'trap', 'two-tilt')): continue
            K._CACHE.clear(); B = mk(); off = np.abs(B['Q'] - np.diag(np.diag(B['Q']))); off = off[off > 0]
            dec.append(math.log10(off.max() / off.min()))
            if name == 'trap 1e-6': leak = [math.exp(-B['FL'][tuple(B['Env'])].D(t)) for t in (10, 1000, 5e4)]
        K._CACHE.clear()
    C.add('stiff holder chains: orders of magnitude spanned by the rates', 'Appendix D.1', '%.1f to %.1f' % (min(dec), max(dec)),
          '17 to 18', (round(min(dec)), round(max(dec))) == (17, 18), 'recomputed')
    C.add('moving trap: leak of the frozen-drive law', 'Appendix D.1', '%.1e' % min(leak), '6e-10', '%.0e' % min(leak) == '6e-10', 'recomputed')

    tops = {c for c, e in by if e == 0.05 and by[(c, e)].get('tau_hi')}
    same = tops == set(pc) and all('%.15g' % v['D80'] == '%.15g' % v['D120'] and v['mpcheck_tau_hi'] == at(c)['tau_hi']
                                   for c, v in pc.items())
    consts = S._regenerate.__code__.co_consts
    C.add('80- and 120-digit computations agree at every band top (%d cases)' % len(pc), 'Appendix D.1',
          '%d digits, %s; %s' % (S.DPS, '120' if 120 in consts else '?', 'equal' if same else 'differ'), '80 digits, 120; equal',
          S.DPS == 80 and 120 in consts and same, 'stored')
    se = load_json('criterion', 'numerics', 'second_engine_counts.json')['regenerated_vs_second_engine']
    C.add('second engine reproduces every holder verdict', 'Appendix D.1', se.split(';')[0],
          'compare_holders.py: 0 verdict differences over %d case-eps cells' % len(by),
          se.split(';')[0].endswith('0 verdict differences over %d case-eps cells' % len(by)),
          'stored')


# ---------------------------------------------------------------------------------------------- designed cases
def designed(C, quick):
    from ..dense import rows as R, criterion as K
    st = {(x['case'], x['region']): x for x in _json('designed', 'rows.json')}
    par = inspect.signature(K.interval).parameters; lo, hi = par['lo'].default, par['hi'].default
    bad = []
    for case, reg in (('M4_slaved', 'u1 u2 u3'), ('N2_follower', 'u1 u2 u3'), ('N2b_follower_weak', 'u1 u2 u3')):
        x = st[(case, reg)]; a, b = max(x['eps_entry'], lo), min(x['by_eps'][2]['P_e'], hi)
        want = [[a, b]] if a < b else []
        got = x['admission_intervals']
        if len(got) != len(want) or any(abs(u - v) > 5e-5 for g, w in zip(got, want) for u, v in zip(g, w)):
            bad.append('%s %s vs %s' % (case, got, want))
    C.add('Table 2 cases: admission intervals on the scan equal [e^{-D_cl(t0)}, P_e)', 'Section 6.2',
          'scan [%g, %g); %s' % (lo, hi, '; '.join(bad) or 'all three equal'), 'scan [0.005, 0.499); equal',
          (lo, hi) == (0.005, 0.499) and not bad, 'stored')
    n = 0
    for _, case, reg, _t in R.ROWS:
        x = st.get((case, reg))
        if x and any(v['eps'] == 0.05 and 'admitted' in v for v in x['by_eps']) and 'admission_intervals' in x \
                and 'eps_entry' in x and os.path.exists(outputs('criterion', 'designed', 'chains', case + '.npz')):
            n += 1
    C.add('designed cases stored with chain, verdict at eps = 0.05, admission interval and entry tolerance', 'Appendix C.2',
          '%d of %d' % (n, len(R.ROWS)), 'all', n == len(R.ROWS), 'stored')


# ---------------------------------------------------------------------------------------------- toggle switch
def _toggle_evals():
    return {os.path.basename(f)[5:-5]: json.load(open(f)) for f in glob.glob(outputs('criterion', 'toggle', 'eval_*.json'))}


def _toggle_deciding(ev):
    """deciding comparisons of admissions (interaction) and of own-return exclusions: (kind, margin, eta, name, eps)"""
    out = []
    for n, d in ev.items():
        for g in d['grid']:
            er = g['eta_report']
            if not er: continue
            eta = lambda k: er[k if k in er else 'cl']['eta']
            cuts = [v['eta'] for k, v in er.items() if k.startswith('cut=')]
            if g['admitted'] and cuts:
                out.append(('admitted', g['inter_margin'], eta('cl') + max(cuts), n, g['eps']))
            if 'own return' in g['why']:
                out.append(('own return', g['dlaw'][1] - math.log(1 + g['eps']), eta('cl') + eta('r'), n, g['eps'],
                            g['why'] == 'own return'))
    return out


def toggle(C, quick):
    ev = _toggle_evals()
    n = sum(len(d['grid']) for d in ev.values())
    und = [(k, g['eps']) for k, d in ev.items() for g in d['grid']
           if not (g['admitted3'] == g['accepted3'] == ('true' if g['admitted'] else 'false'))]
    C.add('grid points; verdicts that the difference of the two propagators leaves unchanged', 'Section 8.4',
          '%d; %d' % (n, n - len(und)), '400; 400', n == 400 and not und, 'stored')
    mirror = {'LU': 'LV', 'LO': 'LOp', 'L1': 'L1m'}; swap = {'U': 'V', 'V': 'U', 'OU': 'OV', 'OV': 'OU'}
    by = {(d['regime'], d['label'], frozenset(d['region'].split('+'))): [g['admitted'] for g in d['grid']] for d in ev.values()}
    pairs = [(v, by.get((r, mirror[l], frozenset(swap[p] for p in s)))) for (r, l, s), v in by.items() if l in mirror]
    C.add('verdicts under the mirror symmetry (%d region pairs)' % len(pairs), 'Section 8.4',
          '%d equal' % sum(a == b for a, b in pairs), 'all equal', len(pairs) == 40 and all(a == b for a, b in pairs), 'stored')
    dec = _toggle_deciding(ev); ratio = min(x[1] / x[2] for x in dec)
    C.add('deciding margin over the propagators\' difference on the same comparison, smallest (%d comparisons)' % len(dec),
          'Section 8.4', '%.1f' % ratio, 'more than 246', 246 < ratio < 247, 'stored')


# ---------------------------------------------------------------------------------------------- Appendix D
def _grid_verdicts(pattern):
    """(verdict record, eps) at the grid tolerances of every arm file matching pattern (grain, disjointness)"""
    out = []

    def walk(o):
        if isinstance(o, dict):
            if 'why' in o and 'margin' in o and o.get('eps') in GRID: out.append(o)
            for v in o.values(): walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)

    for f in sorted(glob.glob(outputs('criterion', *pattern))):
        d = json.load(open(f))
        if 'items' in d:
            for it in d['items'].values():
                for e, g in it['grid'].items(): out.append(dict(g, eps=float(e)))
        else:
            walk(d)
    return out


def _d1(C, family, eta, peta, margin, pmargin, unit='nats'):
    fmt = lambda v: float('%.2g' % v)
    C.add('Table D1, %s: largest eta on a deciding comparison (%s)' % (family, unit), 'Table D1', '%.3g' % eta, peta,
          fmt(eta) == float(peta), 'stored')
    if pmargin is not None:
        C.add('Table D1, %s: smallest deciding margin (nats)' % family, 'Table D1', '%.3g' % margin, pmargin,
              fmt(margin) == float(pmargin), 'stored')


def _table_d1(C):
    recs = _json('holders', 'records.json'); pc = _json('holders', 'precision_check.json')
    C.add('Table D1, holder cases: 80 against 120 digits', 'Table D1',
          'max difference %g' % max(abs(v['D80'] - v['D120']) for v in pc.values()), 'identical',
          all(v['D80'] == v['D120'] for v in pc.values()), 'stored')
    m = min((x for x in recs if isinstance(x.get('margin'), float)), key=lambda x: x['margin'])
    C.add('Table D1, holder cases: smallest deciding margin (nats), case, eps', 'Table D1',
          '%.2g; %s; %g' % (m['margin'], m['case'], m['eps']), '0.0084; strong tilt 1e-3; 0.01',
          ('%.2g' % m['margin'], m['case'], m['eps']) == ('0.0084', 'strong tilt 1e-3', 0.01), 'stored')

    d = _json('designed', 'eta.json')
    _d1(C, 'designed cases', max(x['eta'] for x in d), '5.5e-7', None, None, 'ln(1+eps)')

    eta = []; mar = []
    for f in glob.glob(outputs('criterion', 'textbook', 'eval_*.json')):
        for r in json.load(open(f))['regions'].values():
            for g in r['grid']:
                if g.get('eta') is not None: eta.append(g['eta'])
                mar += [abs(g[k]) for k in ('place_margin', 'own_margin', 'inter_margin') if g.get(k) is not None]
    _d1(C, 'textbook cases', max(eta), '2.3e-6', min(mar), '3.2e-5', 'ln(1+eps)')

    dec = _toggle_deciding(_toggle_evals())
    _d1(C, 'toggle switch', max(x[2] for x in dec), '0.031', min(x[1] for x in dec), '0.041')

    eta = []; mar = []
    for f in glob.glob(outputs('criterion', 'two-objects', 'eval_*.json')):
        for e, g in json.load(open(f))['grid'].items():
            for v in g['eval'].values():
                if v.get('eta') is not None: eta.append(v['eta'])
                mar += [abs(x) for k, x in v['margins'].items() if k != 'held' and x is not None]
    _d1(C, 'two objects', max(eta), '2.4e-7', min(mar), '0.0013', 'ln(1+eps)')

    g = _grid_verdicts(('grain', 'arm_*.json'))
    _d1(C, 'grain', max(x['eta'] for x in g if isinstance(x.get('eta'), float)), '7.3e-8',
        min(x['margin'] for x in g if isinstance(x.get('margin'), float)), '0.0077')
    g = _grid_verdicts(('disjointness', 'arm_*.json'))
    # at an empty band by tau_hi < t0 the stored eta is at t0, where D runs to hundreds of nats
    _d1(C, 'disjointness', max(x['eta'] for x in g if isinstance(x.get('eta'), float) and x['why'] != 'tau_hi < t0'), '7.0e-9',
        min(x['margin'] for x in g if isinstance(x.get('margin'), float)), '0.010')

    eta = []; mar = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ('eta', 'eta_per_value'): eta.append(v)
                else: walk(v)

    for sub in ('units', 'region_set'):
        for f in glob.glob(outputs('criterion', 'regulator', sub, '*.json')):
            d = json.load(open(f))
            if not isinstance(d, dict): continue
            walk(d.get('info'))
            rows = d.get('rows'); rows = rows.get('CR2') if isinstance(rows, dict) else rows
            for x in rows or []:
                tol = math.log(1 + x['eps']); name = os.path.basename(f)[:-5]
                if x.get('dlaw'): mar.append((abs(tol - x['dlaw'][1]), name, x['eps'], 'own return'))
                if x.get('delta'): mar.append((abs(tol - x['delta'][0]), name, x['eps'], 'interaction'))
    m = min(mar)
    _d1(C, 'regulator', max(eta), '5.4e-9', m[0], '0.0025')
    C.add('Table D1, regulator: where the smallest margin falls', 'Table D1', '%s, %s, %g' % (m[1], m[3], m[2]),
          'regfull_err_lo_B+R+Y+Sg+D, interaction, 0.05',
          m[1:] == ('regfull_err_lo_B+R+Y+Sg+D', 0.05, 'interaction'), 'stored')


D2 = [  # row of Table D2: label, printed lower and upper ratio, cases of numerics/qsd_compare.jsonl
    ('whole-chain and cohesion group', '1.00', '1.03',
     ['holder: ' + c for c in ('fixed bowl', 'bound pair', 'flame fixed', 'strong tilt 30', 'strong tilt 3000')] +
     ['row: ' + c for c in ('T4g M3_follower {h1 h2 h3 h4}', 'T4g M2_Jp0 {a1 a2 a3 a4}', 'T4g M2_Jp0 {b1 b2 b3 b4}',
                            'Q1 P1_blocks {a1 a2 a3 a4 a5 a6}', 'Q1 P1_blocks {b1 b2 b3}', 'T4g M3_memory {m1 m2}', 'T4g A5 {B}')] +
     ['textbook: A3 {X}', 'textbook: A4 {X}', 'textbook: S1D {D}', 'textbook: S2D {D}', 'two objects: F1 ballcoh {b1,b2}',
      'two objects: F1 bowlcoh {w1,w2}'] + ['disjoint: UE r_E=%s {U} majority' % r for r in ('0.5', '0.01', '0.0005')]),
    ('slow trap, fed and modulated units group', '0.95', '1.00',
     ['holder: trap 1e-6', 'holder: flame supply', 'row: T4g M4_fed_rs2 {u1 u2 u3}', 'row: Q1 P2_modulated {u1 u2 u3}',
      'row: T4g A2 {B}', 'row: T4g M3_follower {m1 m2}', 'two objects: M well {x,t}']),
    ('weak tilt, loops and followers group', '0.58', '1.67',
     ['holder: ' + c for c in ('weak tilt 1e-6', 'two-tilt', 'strong tilt 1e-6', 'strong tilt 1e-3', 'trap 1e-3')] +
     ['row: ' + c for c in ('T4g M4_loop {u1 u2 u3}', 'Q1 N1_loop {u1 u2 u3 u4 u5}', 'T4g M4_slaved {u1 u2 u3}',
                            'Q1 N2_follower {u1 u2 u3}', 'Q1 N2b_follower_weak {u1 u2 u3}')] + ['textbook: H1 {Y}']),
    ('ball\'s place alone', '0.32', '0.38', ['two objects: F1 well {x}', 'two objects: F2 well {x}']),
    ('switching barrier, slow', '0.024', '0.024', ['textbook: A1 {X}']),
    ('switching barrier, gamma = sqrt(mu+ mu-)', '0.15', '0.15', ['textbook: A2 {X}']),
    ('switching barrier, gamma = mu-/4', '0.28', '0.28', ['textbook: A2b {X}']),
]


def numerics(C, quick):
    # Section 3.2: the lower edge from the full killed chain
    b = _json('numerics', 't0_control_ball.json')
    t0 = [next(x['t0_full'] for x in b if x['case'] == c) for c in ('weak tilt 1e-6', 'two-tilt')]
    C.add('full-chain lower edge on the slowly flipping tilts', 'Section 3.2', '%.2g, %.2g' % tuple(t0), 'about 1e4',
          all(round(math.log10(t)) == 4 for t in t0), 'stored')
    g = _json('numerics', 't0_control_grain.json')
    J = [float(x['arm'].split('_J')[1].split('_')[0]) for x in g]
    nch = sum(x['adm_proj'] != x['adm_full'] for x in g)
    C.add('grain subsets: grid verdicts, admissions changed, beta J from and to', 'Section 3.2',
          [len(g), nch, min(J), max(J)], [300, 0, 1, 3], [len(g), nch, min(J), max(J)] == [300, 0, 1, 3], 'stored')

    # Appendix B: the finest tolerance with a non-empty candidate range against eps*_R
    from .. import numerics as N
    from ..dense import criterion as K
    rows = N.stored()['designed']['rows']
    above = [x['emin_over_epsstar'] for x in rows if x['eps_star'] > 1e-2 and x['emin_over_epsstar']]
    lo = inspect.signature(K.interval).parameters['lo'].default
    cut = 1e-2 in N.designed.__code__.co_consts
    C.add('regions with eps*_R > 1e-2: finest tolerance over eps*_R', 'Appendix B',
          '%.3f to %.3f (%d)' % (min(above), max(above), len(above)), '0.46 to 0.84',
          cut and (round(min(above), 2), round(max(above), 2)) == (0.46, 0.84), 'stored')
    emin = min(x['eps_min_band'] for x in rows if x['eps_star'] > 1e-2)
    C.add('the cut at 1e-2 keeps the compared regions above the scan floor', 'Appendix B',
          'floor %g; smallest %.4f' % (lo, emin), 'floor 0.005; above it', lo == 0.005 and emin > lo, 'stored')
    below = [(x['emin_over_epsstar'], x['eps_min_band']) for x in rows if 0 < x['eps_star'] <= 1e-2]
    r = [v for v, _ in below]; under = sum(e < lo for _, e in below)
    C.add('regions below the cut with a nonzero eps*: number, ratios, fine ends below the scan floor', 'Appendix B',
          '%d; %.2f to %.2f; %d' % (len(below), min(r), max(r), under), '5; 0.64 to 0.96; 4',
          (len(below), round(min(r), 2), round(max(r), 2), under) == (5, 0.64, 0.96, 4), 'stored')

    _table_d1(C)

    q = {x['case']: x['ratio_texit'] for x in _jsonl('numerics', 'qsd_compare.jsonl') if x.get('ratio_texit')}
    for label, a, b_, cases in D2:
        v = [q[c] for c in cases]
        d = len(a.split('.')[1])
        C.add('Table D2, %s (%d cases): ratio range' % (label, len(v)), 'Table D2', '%.3g to %.3g' % (min(v), max(v)),
              '%s to %s' % (a, b_), (round(min(v), d), round(max(v), d)) == (float(a), float(b_)), 'stored')
    left = sorted(set(q) - {c for row in D2 for c in row[3]})
    C.add('Table D2: every compared region falls in a row', 'Table D2', ', '.join(left) or 'all', 'all', not left, 'stored')
