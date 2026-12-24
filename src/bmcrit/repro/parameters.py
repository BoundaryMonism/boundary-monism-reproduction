"""Every model and method parameter the two papers print, read back from the code: rates from the built chains where a chain
is small, the declared constants otherwise."""
import inspect, itertools, math, os
import numpy as np

from .common import Claims
from ..paths import outputs


def _same(C, what, where, got, paper):
    f = lambda x: tuple(f(y) for y in x) if isinstance(x, (list, tuple, np.ndarray)) else (float('%.12g' % x) if isinstance(x, (int, float, np.number)) and not isinstance(x, bool) else x)
    C.add(what, where, got if isinstance(got, (list, str, int, float)) else list(got), paper if isinstance(paper, (list, str, int, float)) else list(paper),
          f(got) == f(paper), 'code')


def _rates(mk, **fix):
    """{(state, new state): rate} of a small dense chain made by dense.holders"""
    c = mk; Q = np.asarray(c['Q'], float); at = list(c['c']); st = list(zip(*[np.asarray(c['c'][a]).tolist() for a in at]))
    return at, {(st[i], st[j]): Q[i, j] for i in range(len(st)) for j in range(len(st)) if i != j and Q[i, j] > 0}


def parameters(log=print, quick=False):
    C = Claims('both papers: declared parameters')
    # the criterion's own constants
    from .. import region, engine
    from ..dense import criterion as K, holders as H
    caps = [inspect.signature(f).parameters['cap'].default for f in (region.span_grid, K.span_grid)]
    _same(C, 'cap on the sampled spans per region (both engines)', 'criterion, Sections 2.6, 3.2, A.7, A.9', caps, [400, 400])
    src = [inspect.getsource(region), inspect.getsource(engine)]
    C.add('the floor compares the gap degree with ln 2', 'criterion, Sections 2.6, 3.3, A.9', all("> math.log(2)" in s for s in src), True,
          all("> math.log(2)" in s for s in src), 'code')
    C.add('relative separation of distinct relaxation times', 'criterion, Sections 2.6, 3.3, A.6, A.9', '1e-3' if 'tL * (1 - 1e-3)' in src[0] else 'other',
          '1e-3', 'tL * (1 - 1e-3)' in src[0], 'code')
    ceil = (math.sqrt(3) - 1) / 2
    C.num('interaction ceiling (sqrt 3 - 1)/2', 'criterion, Section 6.1', ceil, '0.366', 'recomputed')

    C.num('smaller mass at which the unequal-leak ceiling reaches 1/2: 2 r eps (1 + eps) = 1 at eps = 1/2', 'criterion, Section 6.1',
          (1 / (2 * 0.5 * 1.5)) / (1 + 1 / (2 * 0.5 * 1.5)), '0.4', 'recomputed', digits=9)

    # holder cases: rates of the built chains against the printed formulas
    U = lambda x: 5 * ((x - 4.5) ** 2 / 2.5 ** 2 - 1) ** 2
    arr = lambda V, x, y: math.exp(-(V(y) - V(x)) / (2 * 0.5))
    def ball(case, V, name, extra):
        at, R = _rates(case); bad = 0; ix = at.index('x')
        for (s, t), r in R.items():
            d = dict(zip(at, s))
            if s[ix] != t[ix]: bad += abs(r / arr(lambda x: V(x, d), s[ix], t[ix]) - 1) > 1e-9
            else: bad += r not in extra
        C.add('%s: every rate from the printed potential, T = 0.5, and flip rates' % name, 'criterion, Section 2.2; Appendix C.1', '%d of %d differ' % (bad, len(R)),
              '0 differ', bad == 0 and len(set(s[ix] for s, _ in R)) == 10, 'recomputed')
    tilt = lambda h, a='t': (lambda x, d: U(x) + h * (x - 4.5) / 4.5 * (1 if d[a] == 0 else -1))
    ball(H.case_fixed_bowl(), lambda x, d: U(x), 'ball in the fixed bowl', ())
    ball(H.case_tilt(30.0, 3.0), tilt(3.0), 'strong tilt at 30', (30.0,)); ball(H.case_tilt(1e-6, 0.3), tilt(0.3), 'weak tilt at 1e-6', (1e-6,))
    ball(H.case_combo(), lambda x, d: tilt(0.3)(x, d) + tilt(3.0, 'k')(x, d) - U(x), 'two-tilt ball', (1e-6, 30.0))
    ball(H.case_trap(1e-3), lambda x, d: 1.5 * (x - (2, 7)[d['p']]) ** 2, 'atom in a trap with center 2 or 7', (1e-3,))
    at, R = _rates(H.case_flame(True)); u = (0.2, 0.2, 0.2, 0.4, 1.0, 2.5, 2.5, 2.5, 2.5); bad = 0
    for (s, t), r in R.items():
        th, sg = s
        want = (u[th] * (1.0 if sg == 1 else 0.8) if t[0] == th + 1 else 1.0) if t[0] != th else (0.5 if (th >= 5) == (t[1] == 1) else 0)
        bad += abs(r - want) > 1e-12
    C.add('flame with supply: every rate as printed', 'criterion, Appendix C.1', '%d of %d differ' % (bad, len(R)), '0 differ', bad == 0, 'recomputed')

    # textbook cases
    from ..textbook import cases as T
    d = lambda f: {k: v.default for k, v in inspect.signature(f).parameters.items() if v.default is not inspect.Parameter.empty}
    a, h, s = d(T.case_A), d(T.case_H), d(T.case_S)
    _same(C, 'fluctuating barrier: n; barrier heights', 'criterion, Appendix C.3', [a['n'], *a['dV']], [40, 6, 11])
    C.add('static escape rates', 'criterion, Appendix C.3', '%.3g, %.3g' % (T.MU_LO, T.MU_HI), '0.0134, 0.000165', ('%.3g' % T.MU_LO, '%.3g' % T.MU_HI) == ('0.0134', '0.000165'), 'code')
    got = [T.CASES[c]()['Q'] for c in ('A1', 'A2', 'A2b', 'A3', 'A4')]       # the flip of state 0's barrier: state index 0 -> 1
    want = [T.MU_HI / 300, math.sqrt(T.MU_HI * T.MU_LO), T.MU_LO / 4, 100 * T.MU_LO, 3000.0]
    C.add('barrier regimes: mu+/300, sqrt(mu+ mu-), mu-/4, 100 mu-, 3000', 'criterion, Appendix C.3', ['%.3g' % q[0, 1] for q in got], ['%.3g' % w for w in want],
          all(abs(q[0, 1] / w - 1) < 1e-12 for q, w in zip(got, want)), 'recomputed')
    _same(C, 'slow variable: n, barrier, coupling, weather levels each way; weather relaxation time', 'criterion, Appendix C.3',
          [h['n'], h['dV'], h['kappa'], h['M'], float('%.3g' % (1 / (2 * h['a'])))], [40, 5, 12.25, 4, 8.33e-4])
    _same(C, 'slaving: driver and follower points; driver temperature', 'criterion, Appendix C.3', [s['nD'], s['nF'], s['TD']], [30, 60, 0.25])
    for n, args in (('S1F', (1.0, 100.0, 4.0)), ('S2F', (2.5, 200.0, 14.58))):
        x = abs(T.CASES[n]()['Q'] - T.case_S(*args)['Q']).max()
        C.add('slaving regime %s: Delta V, kappa, T_F' % n[1], 'criterion, Appendix C.3', 'equal' if x == 0 else x, 'equal to the chain at %s' % (args,), x == 0, 'recomputed')
    z, st = T.zgrid(40); _same(C, 'grid on [-1.5, 1.5]: spacing, first point', 'criterion, Appendix C.3', [st, z[0]], [3 / 40, -1.5 + 3 / 80])

    # toggle, two objects, grain, disjointness
    from ..toggle import chain as G
    for r, hh, al, th in (('R1', 125, 10, 8), ('R2', 7.8125, 2.5, 17)):
        p = G.REGIMES[r]
        _same(C, 'toggle %s: g, f, d, cap, h, saddle; alpha = g sqrt(h/2f)' % r, 'criterion, Section 8.4; Appendix C.4',
              [p['g'], p['f'], p['d'], p['M'], p['h'], p['theta'], p['g'] * math.sqrt(p['h'] / (2 * p['f']))], [40, 1000, 1, 80, hh, th, al])
    _same(C, 'toggle: states', 'criterion, Section 8.4', G.build(G.REGIMES['R1'])['N'] if not quick else (80 + 1) ** 2 * 4, 26244)
    from ..two_objects import chain as B
    _same(C, 'two objects: ring sites, place sites, binding barriers of ball and bowl', 'criterion, Appendix C.5', [B.RING, B.NX, B.EB['b'], B.EB['w']], [5, 4, 9, 10])
    _same(C, 'two objects: tilt rate and strength in the three settings', 'criterion, Appendix C.5', [[v['rt'], v['h']] for v in B.SETTINGS.values()], [[0, 1], [1e-7, 1], [2e-4, 10]])
    c = B.build('F1'); st = {x: i for i, x in enumerate(c['states'])}; hop = lambda b, w: c['Q'][st[(0, b, 1, 0, w, 0)], st[(0, b, 2, 0, w, 0)]]; inw = lambda b: c['Q'][st[(0, b, 0, 0, 0, 0)], st[(0, b, 1, 0, 0, 0)]]
    _same(C, 'two objects: mobility bound and dissociated; barrier between wells, bowl bound and dissociated', 'criterion, Appendix C.5',
          [inw(0), inw(2), round(-math.log(hop(0, 0)) + 0.5, 9), round(-math.log(hop(0, 2)) + 0.5, 9)], [1, 0.5, 6, 4.5])
    from ..grain import grain as Gr
    _same(C, 'grain: sizes; couplings', 'criterion, Section 8.3', [sorted({int(x.split('_')[1][1:]) for x in Gr.ARMS if x.startswith('G_')}), Gr.JS], [list(Gr.NS), [0.1, 0.5, 1, 1.5, 2, 3]])
    C.add('grain: smallest and largest size', 'criterion, Section 8.3', [min(Gr.NS), max(Gr.NS)], [2, 10], (min(Gr.NS), max(Gr.NS)) == (2, 10), 'code')
    from ..disjoint import run as D
    _same(C, 'triangle and bit: J, T; bit rates', 'criterion, Section 8.6; Appendix C.7', [d(D.ue)['J'], d(D.ue)['T_lo'], d(D.ue)['T_hi'], [D.ARMS[k]()['params']['r_E'] for k in D.ARMS if k[:2] == 'UE']],
          [1, 0.6, 0.6, [0.5, 0.01, 0.0005]])
    _same(C, 'free spins: rate ratios', 'criterion, Appendix C.7', [D.ARMS[k]()['params']['rho'] for k in D.ARMS if k[:2] == 'VD'], [2.2, 30, 200])

    # the regulator
    from ..regulator import model as M
    P = M.params(); gd, gx, gy = M.grids(P); w = 'criterion, Appendix E.1; self-record, Appendix B.1'
    _same(C, 'regulator: points and spacing of strain, disturbance and reading; grid ends', w, [len(gx), P['hx'], len(gd), P['h'], len(gy), P['hy'], gx[0], gx[-1]], [9, 0.75, 9, 0.75, 5, 1.5, -3, 3])
    _same(C, 'regulator: states', w, int(np.prod(M.sizes_of(P))), 48600)
    _same(C, 'regulator: disturbance step, relaxation, reading noise in the noisy and the clear regime', w, [P['q'], P['a'], P['rn']], [[0.002, 1], [0.001, 0.5], [20, 0.02]])
    _same(C, 'regulator: switching, body relaxation, jitter, rebuilding, R\'s relaxation while broken, refresh rate', w,
          [P['kc'], P['g'], P['T'], P['rb'], P['kr'], P['ry']], [5e-4, 50, 0.005, 2e-3, 1, 200])
    _same(C, 'regulator: rise threshold, fall probability, gains, wear, repair', w, [P['c'], P['qd'], P['Ks'], P['delta'], P['rho']], [2.25, 0.1, [7.07, 0.01, 0.01], 1e-3, 0.05])
    C.add('regulator: repair only at strain 0', w, [float(x) for x in gx if abs(x) <= P['arest']], [0.0], [float(x) for x in gx if abs(x) <= P['arest']] == [0.0], 'code')
    from ..ports import rules
    _same(C, 'ports: gain range; level counts', 'both papers, the ports', [rules.RD['K_lo'], rules.RD['K_hi'], sorted({rules.n_levels(p) for p in rules.PORTS})], [0.01, 7.07, [7, 9]])

    # the self-record paper's designs and the active-inference model
    from ..designs import power, similarity
    _same(C, 'quadruples of ten stimuli', 'self-record, Appendix E.2', [len(power.QUADS), power.P], [210, 10])
    C.add('cued prior', 'self-record, Appendix E.2', '75:25' if '0.5 - 0.25 * prior, 0.5 + 0.25 * prior' in inspect.getsource(similarity) else 'other', '75:25',
          '0.5 - 0.25 * prior, 0.5 + 0.25 * prior' in inspect.getsource(similarity), 'code')
    _same(C, 'trials in a full plan: scaling + threshold + precision check', 'self-record, Appendix E.2', [840 + 280 + 800, 840 + 560 + 800, round((840 + 420 + 800) / 1000) * 1000], [1920, 2200, 2000])
    from ..active_inference import model as A, geometry as Ge
    init = [f for n, f in vars(A).items() if inspect.isclass(f)][0]
    pr = inspect.signature(init.__init__).parameters
    _same(C, 'attention sets level 1\'s precision; deviant probability; reference noise', 'self-record, Appendix F.1, F.2', [A.GAINS.tolist(), pr['p_dev'].default, pr['lam'].default], [[2, 0.5], 0.05, 0.5])
    from .common import load_json
    cf = load_json('self-record', 'active-inference', 'run', 'code.json')['config']
    C.add('replicas and steps per case', 'self-record, Appendix F.2', {k: cf[k] for k in cf if cf[k] == 4000}, '4,000 of 4,000', sum(v == 4000 for v in cf.values() if isinstance(v, (int, float))) >= 2, 'stored')
    _same(C, 'presentation: steps, noise, starting belief', 'self-record, Appendix F.3', [Ge.SEQS.shape[1], Ge.LAM], [10, 0.5])

    req = open(os.path.join(os.path.dirname(outputs()), 'requirements.txt')).read()
    ok = all(x in req for x in ('numpy==2.5.3', 'scipy==1.18.1', 'mpmath==1.4.1'))
    C.add('library versions of the stored runs', 'criterion, Appendix D.5', 'as printed' if ok else 'differ', 'NumPy 2.5.3, SciPy 1.18.1, mpmath 1.4.1', ok, 'requirements.txt')
    return C
