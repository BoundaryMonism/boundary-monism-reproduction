"""Clause removal, measured settling, the PCCA+ split and the port clocks: small recomputations against the stored
outputs, and the pieces each rests on."""
import json
import numpy as np
import pytest

from bmcrit import regress


def test_clause_rows_one_core():
    from bmcrit.clauses import rows as R, score as S
    new = R.small('V2'); st = S.stored('cells', 'V2.json')
    st = {e: {r: {k: v for k, v in x.items() if k != 'frozen'} for r, x in y.items()} for e, y in st.items()}
    c = regress.compare({'a': new}, {'a': st}, keys=('a',)); assert c['pass'], c


def test_clause_removal_counts_from_stored_rows():
    from bmcrit.clauses import rows as R, score as S
    s = S.summary()
    assert len(R.ROWS) == 41 and all(s['gate'].values())
    assert {r: len(s['changed'][r]) for r in ('OR', 'BE', 'SEL', 'IN', 'ND', 'FL', 'PL', 'CT')} == \
        dict(OR=13, BE=4, SEL=4, IN=3, ND=1, FL=1, PL=0, CT=0)
    assert len(S.hidden_pairs()) == 3


def test_failing_applies_removals():
    from bmcrit.clauses import evaluate as CL
    r = dict(ND=True, BE=False, PL=False, FL=True, OR=True, IN=True, INfull=False, INtop=True, CT=True)
    assert CL.failing(r) == ['BE', 'PL']
    assert CL.failing(r, ('BE',)) == ['PL']
    assert CL.failing(r, ('BAND',)) == ['IN']
    assert CL.failing(r, ('PLtop',)) == ['BE']


def test_settling_of_a_reversible_chain():
    """On a reversible chain the norm of the killed propagator falls by e in exactly t0 and every excess factor is 1."""
    from bmcrit.settling import measure as M
    n = 6; K = np.zeros((n, n)); i = np.arange(n - 1); K[i, i + 1] = 2.0; K[i + 1, i] = 1.0
    pi = 2.0 ** np.arange(n); pi /= pi.sum()
    np.fill_diagonal(K, -K.sum(1)); K[0, 0] -= 0.1
    w = np.sort(-np.linalg.eigvals(K).real)
    r = M.measure(K, pi)
    assert r['defect'] < 1e-12 and np.isclose(r['ta'], 1 / (w[1] - w[0])) and np.isclose(r['E']['E1'], 1.0, atol=1e-6)


def test_settling_region_matches_stored():
    from bmcrit.settling import rows as R, verdicts as V
    m, _ = V.stored(); r = R.measure_row('redund_int.single_X+U1')
    assert np.isclose(r['t0'], m['redund_int.single_X+U1']['t0'], rtol=regress.REL_T0)


def test_two_group_split():
    """Two weakly joined pairs split into the pairs, and the label naming the pairs overlaps fully."""
    from bmcrit.pcca.split import split, overlap
    Q = np.zeros((4, 4))
    for i, j, r in [(0, 1, 5.0), (2, 3, 5.0), (1, 2, 0.01)]:
        Q[i, j] += r; Q[j, i] += r
    np.fill_diagonal(Q, -Q.sum(1))
    g, rate = split(Q)
    assert g[0] == g[1] != g[2] == g[3] and 0 < rate < 0.02
    assert overlap(g, np.array([0, 0, 1, 1]), np.full(4, 0.25)) == 1.0


def test_pcca_slaving_matches_stored():
    from bmcrit.pcca import cases as P
    new = P.slaving('S1'); st = P.stored()['S1']
    for k in st: assert np.isclose(new[k], st[k], rtol=1e-9), k


def test_port_arm_quotient_is_the_chain():
    """The sign-flip quotient gives the stationary law of the full chain."""
    from bmcrit import linalg as LA
    from bmcrit.portclocks import arms as A
    Q, G, info = A.build('S_own_4')
    q = A.Quotient(G, info['NX'], info['sizes']); p = A.Linalg(q).stationary(Q)[0]
    assert 2 * q.n >= Q.shape[0] > q.n and np.isclose(p.sum(), 1) and LA.residual(Q, p)[1] < 1e-10


def test_port_time_change_at_factor_one_is_the_port():
    from bmcrit.portclocks import arms as A
    from bmcrit.ports import rmodel
    from bmcrit.regulator import model as M
    KER, over = A.port_kernel('sh')
    assert abs(A.build('T_sh_1')[0] - rmodel.build(M.params(over), KER)[0]).max() == 0
    Q4 = A.build('T_sh_4')[0]
    assert np.abs(np.asarray(Q4.sum(1))).max() < 1e-9
