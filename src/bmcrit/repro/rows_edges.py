"""Claims for the grid refinement of the textbook cases (Section 8.2) and the lower edge read from the full propagator
(Appendix D.3)."""
import math

from .common import load_json
from .. import regress


def textbook(C, quick):
    from ..textbook import refine as F
    where = 'Section 8.2 (grid refinement)'
    names = F.SMALL + F.SLAVING
    base = {n: load_json('criterion', 'textbook', 'eval_%s.json' % n) for n in names}
    fine = {n: load_json('criterion', 'textbook-refined', 'eval_%s.json' % n) for n in names}
    todo = ['A1'] if quick else F.SMALL
    n = 0; worst = 0.0; same = True; eq = True
    for name, (_, ev) in F.run(todo, log=lambda *a: None).items():
        a, b = _strip(ev), _strip(fine[name])
        r = regress.compare(a, b, keys=('regions',)); n += r['n']; worst = max(worst, r['max_rel'])
        same &= r['pass']; eq &= regress.verdicts_equal(a['regions'], b['regions'])
    C.add('doubled grids recomputed (%s) equal the stored run (%d values)' % (', '.join(todo), n), where + ' (source run)',
          'max rel diff %.1e' % worst, '< 1e-9', same, 'recomputed',
          known=None if regress.strict() or not eq else 'values differ beyond 1e-9 outside the stored runs\' machine (%s); every verdict is equal' % regress.env_note())
    r = F.compare(base, fine)
    C.add('grid verdicts compared, changed; selections compared, changed', where,
          [r['verdicts'], r['verdicts_changed'], r['selections'], r['selections_changed']], [100, 0, 50, 0],
          [r['verdicts'], r['verdicts_changed'], r['selections'], r['selections_changed']] == [100, 0, 50, 0], 'stored')
    C.num('largest move of an admission-interval end (%s {%s})' % r['end_move'][1:3], where, r['end_move'][0], '0.0009', 'stored')
    C.add('largest move of a band top, the slow variable\'s', where, '%.0f%% (%s)' % (100 * r['span_move'][0], r['span_move'][1]),
          '36% (H1)', '%.0f' % (100 * r['span_move'][0]) == '36' and r['span_move'][1] == 'H1', 'stored')


def _strip(ev):
    """without the third propagator's difference, which the refined recomputation leaves out"""
    return dict(regions={k: dict(v, grid=[{q: x for q, x in g.items() if q != 'p3'} for g in v['grid']]) for k, v in ev['regions'].items()})


def numerics(C, quick):
    where = 'Appendix D.3 (lower edge from the full propagator)'
    st = load_json('criterion', 'numerics', 'full_propagator_edge.json')
    if not quick:
        from ..regulator import edge
        new = edge.run(); r = regress.compare({'a': new}, {'a': st}, keys=('a',))
        C.add('lower edges recomputed equal the stored run (%d values)' % r['n'], where, 'max rel diff %.1e' % r['max_rel'], '< 1e-9',
              r['pass'], 'recomputed')
    C.add('regulator {B, R, Y, Sigma}: bands left at eps = 0.01, 0.05, 0.1', where, [k for k, v in st['full'].items() if v is not None] or 'none',
          'none', not any(v is not None for v in st['full'].values()), 'stored')
    C.add('within slices of W, C and I: bands left', where, [k for k, v in st['slices'].items() if v is not None], ['0.1'],
          [k for k, v in st['slices'].items() if v is not None] == ['0.1'], 'stored')
    C.num('within slices, eps = 0.1: lower end', where, st['slices']['0.1'], '22.2', 'stored')
    C.num('within slices, eps = 0.1: upper end', where, st['tau_hi']['0.1'], '60.3', 'stored')


def need_bars(C, quick):
    """Figure 3b's bars: time broken in three worlds with the self-record working and at the two constant gains"""
    from ..paths import outputs
    got = {}
    for f in ('need_broken.txt', 'oneregime_broken.txt'):
        for line in open(outputs('self-record', 'regulator', 'analysis', f)):
            p = line.split()
            if not p or p[0] == 'run': continue
            w = p.pop(0) if p[0] in ('noisy', 'clear') else 'both'
            got[w, 'working' if p[0] == 'working' else p[1]] = round(float(p[1] if p[0] == 'working' else p[2]), 2)
    want = {'both': (0.19, 0.59, 0.62), 'noisy': (0.29, 0.97, 0.32), 'clear': (0.04, 0.03, 0.85)}
    for w, v in want.items():
        x = tuple(got[w, k] for k in ('working', '7.07', '0.01'))
        C.add('time broken, %s: self-record working, eager gain, cautious gain' % {'both': 'both regimes'}.get(w, w + ' regime only'),
              'Figure 3b', list(x), list(v), x == v, 'stored')


def similarity_band(C, quick):
    from ..designs import similarity as S
    import inspect
    b = inspect.signature(S.fisher_rao_ratio).parameters['change'].default
    C.add('the similarity contrast\'s gray band', 'Figure 4', [round(1 / b, 2), round(b, 2)], [0.91, 1.1],
          [round(1 / b, 2), round(b, 2)] == [0.91, 1.1], 'code')
