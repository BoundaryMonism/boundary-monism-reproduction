"""The textbook cases: a fresh propagation and evaluation reproduce the stored ones."""
import json
from bmcrit.textbook import engine as T
from bmcrit.paths import outputs
from bmcrit import regress


def _drop_p3(ev):
    for d in ev['regions'].values():
        for g in d['grid']: g.pop('p3', None)
    return ev


def test_barrier_slow_fresh():
    cv = T.make_curves(['A1'], log=lambda *a: None)
    r = T.run_eval('A1', cv['A1'], p3=False, log=lambda *a: None)
    st = json.load(open(outputs('criterion', 'textbook', 'eval_A1.json')))
    cmp = regress.compare(_drop_p3(r), _drop_p3(st), keys=('regions',))
    if regress.stored_env(): assert cmp['pass'], cmp
    else: assert not cmp['mismatch'] and cmp['max_rel'] < 1e-6, cmp     # another LAPACK build: verdicts equal


def test_label_symmetry():
    """Every textbook label is symmetric: a mirror permutation exchanges the label's values and maps the generator to
    itself, so the per-value reading and the larger-leak reading give the same verdicts."""
    import numpy as np
    from bmcrit.textbook import cases as K
    for nm in K.CASES:
        c = K.CASES[nm](); sizes = c['sizes']; Q = c['Q'].toarray(); lab = np.asarray(c['label'])
        G = np.array(np.unravel_index(np.arange(Q.shape[0]), sizes))
        mir = [a != 'B' for a in c['atoms']]
        Gm = np.array([np.where(m, s - 1 - g, g) for g, s, m in zip(G, sizes, mir)])
        p = np.ravel_multi_index(tuple(Gm), sizes)
        assert np.abs(Q[np.ix_(p, p)] - Q).max() <= 1e-12 * np.abs(Q).max(), nm
        assert (lab[p] == 1 - lab).all(), nm
