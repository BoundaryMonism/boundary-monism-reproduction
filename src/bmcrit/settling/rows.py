"""The projected chain of every measured region, and its settling. A key is <family>_<case>_<region>, as in the stored
measures (outputs/criterion/settling/measures.json)."""
import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from . import measure as S
from .. import linalg as LA, paths
from ..clauses import constructions as CN
from ..textbook import engine as tb
from ..spins import engine as E

# chains whose stationary law comes from an iterative or sparse solve: states carrying less than 1e-12 of the value's
# mass are dropped before measuring
DROP = ('loopv2', 'redund', 'ports', 'two', 'to_', 'toggle')
_LAWS = {}


def _textbook_like(B):
    M, piS = tb.projected(B)
    labS = np.full(len(B['uS']), -9); labS[B['sidx']] = B['lab']
    return M, piS, labS


def _large(family, arm):
    """(criterion module, Q, G, label, pi) of a large chain, built once"""
    if (family, arm) not in _LAWS:
        if family == 'redund':
            from ..redundancy import run2, crit_r as C
            Q, G, inf = run2.build(arm)
        elif family == 'two':
            from ..two_setters import loop2, crit2 as C
            Q, G, inf = loop2.build(dict(loop2.ARMS[arm]))
        else:
            from ..regulator import loop, crit as C
            if family == 'ports':
                from ..ports import rloop
                rloop.OUTDIR['dir'] = paths.run_dir('settling'); os.makedirs(rloop.OUTDIR['dir'], exist_ok=True)   # rule kernels
                Q, G, inf = rloop.rbuild(dict(rloop.ARMS[arm], name=arm))
            else:
                spec = dict(loop.ARMS[arm])
                if spec['sig'] == 'oracle': spec['pu_table'] = loop.oracle_table(log=lambda *a: None)
                Q, G, inf = loop.build(spec)
        _LAWS[family, arm] = (C, Q, G, inf['lab'], LA.stationary(Q)[0])
    return _LAWS[family, arm]


def projection(key):
    """(M, piS, labS): the dense projected chain of the region, its marginal and the label of its states."""
    family, rest = key.split('_', 1)
    if family == 'holder':
        from ..dense import stable
        name = rest.replace('_', ' ')
        with stable.stable_numerics():
            return _textbook_like(dict(stable.CASES)[name]())
    if family == 'tb':
        case, reg = rest.split('_')
        if case in ('S1', 'S2'): case += 'D' if reg == 'D' else 'F'
        return _textbook_like(tb.build_region(tb.build_case(case), tuple(reg.split('+'))))
    if family == 'grain':
        from ..grain import grain as GR
        N, J = rest.split('_'); ch = GR.grain_chain(int(N), float(J)); lab = E.label_array(ch, GR.sign_label(ch['atoms']))
        reg = tuple(ch['atoms'])
        return _textbook_like(GR.SymRegionEval(ch, lab, GR.parts_of(ch), reg, reg).B)
    if family == 'ue':
        from ..disjoint import run as DJ
        r, reg = rest.split('_'); ch = DJ.ue(float(r)); lab = E.label_array(ch, lambda d: int(d['u1'] + d['u2'] + d['u3'] >= 2))
        return _textbook_like(E.RegionEval(ch, lab, DJ.primary_declaration(ch), tuple(reg.split('+')), 'U').B)
    if family == 'o3':
        row, reg = rest.rsplit('_', 1); ch, lab, core, parts = CN.chain_of(row)
        return _textbook_like(E.RegionEval(ch, lab, parts, tuple(reg.split('+')), core).B)
    if family == 'to':
        from ..two_objects import criterion as BB
        setting, label, reg = rest.split('_'); X = BB.Ctx(setting, label)
        M, piS, labS = BB.projected(X, BB.build_region(X, tuple(reg.split('+'))))
        return M.toarray(), piS, labS
    if family in ('redund', 'loopv2', 'ports', 'two'):
        arm, reg = rest.rsplit('_', 1)
        if family == 'ports' and rest.startswith('bog_yblind'): arm, reg = 'bog_yblind', rest[len('bog_yblind_'):]
        C, Q, G, lab, pi = _large(family, arm)
        M, piS, labS = C.Region(Q, G, lab, pi, reg.split('+')).projected()
        return (M.toarray() if sp.issparse(M) else M), piS, labS
    raise KeyError(key)


def measure_row(key):
    M, piS, labS = projection(key)
    return S.region_measure(M, piS, labS, drop=1e-12 if key.startswith(DROP) else 0.0)


# ------------------------------------------------------------------------------------------------- the toggle switch
def toggle_value(regime, label, a):
    """One label value of the whole toggle switch: the full chain killed on leaving the value, states under 1e-12 of its
    mass dropped. Thousands of states; minutes to tens of minutes."""
    from ..toggle import units as TU
    cs, pi, L = TU.chain_for(regime); Q = cs['Q'].tocsr(); lab = L[label]
    A = np.nonzero(lab == a)[0]; p = pi[A]; k = p > 1e-12 * p.sum(); keep = A[k]; drop = A[~k]
    K = Q[keep][:, keep].toarray(); K[np.diag_indices(len(keep))] += np.asarray(Q[keep][:, drop].sum(1)).ravel()

    def spectrum(M):
        w = np.sort(-sl.eigs(sp.csc_matrix(M), k=6, sigma=1e-4, which='LM', return_eigenvectors=False).real)
        return float(w[0]), float(w[1])

    def kappa2(M, p):
        d = np.sqrt(p); X = sp.csc_matrix(d[:, None] * M / d[None, :])
        w, V = sl.eigs(X, k=6, sigma=1e-4); w2, U = sl.eigs(X.T.tocsc(), k=6, sigma=1e-4)
        j = np.argsort(-w.real)[1]; i = np.argmin(abs(w2 - w[j])); return float(1 / abs(U[:, i] @ V[:, j])), float(abs(w[j].imag))
    r = S.measure(K, pi[keep], curves=S.coarse, spectrum=spectrum, kappa2=kappa2); r['a'] = a; r['dropped'] = len(drop)
    return r


def toggle_bound_operator():
    """R1 under the operator label, value "bound". While O_U is bound U only dies (rate n_U) and the exit rate is 1000 from
    every state, so U's marginal of the killed chain is itself Markov; the value is measured on that marginal."""
    from ..toggle import units as TU
    cs, pi, _ = TU.chain_for('R1'); c = cs['c']; m = c['OU'] == 1
    p = np.bincount(c['U'][m], weights=pi[m], minlength=81); p /= p.sum()
    n = int((np.arange(81) <= np.nonzero(p > 1e-12)[0].max()).sum())
    K = np.zeros((n, n)); i = np.arange(1, n); K[i, i - 1] = i; np.fill_diagonal(K, -K.sum(1) - 1000.0)
    return S.measure(K, p[:n])
