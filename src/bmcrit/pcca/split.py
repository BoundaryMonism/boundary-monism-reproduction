"""The two-group PCCA+ split of a continuous-time chain.

With two groups the PCCA+ membership functions are the affine map of the second slow eigenvector v onto [0, 1] and its
complement, so the crisp split is v above the midpoint of its range."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def second_mode(Q):
    """(decay rate, right eigenvector) of the slowest nonstationary mode. Small chains are solved densely, larger ones
    by shift-invert around zero."""
    N = Q.shape[0]
    if N <= 400:
        w, V = np.linalg.eig(Q.toarray() if sp.issparse(Q) else np.asarray(Q, float))
    else:
        Q = sp.csc_matrix(Q); s = 1e-6 * abs(Q.diagonal()).max()
        lu = sla.splu((sp.identity(N, format='csc') * s - Q).tocsc())
        op = sla.LinearOperator((N, N), matvec=lambda b: lu.solve(np.asarray(b, float).ravel()), dtype=float)
        m, V = sla.eigs(op, k=4, which='LM', v0=np.random.default_rng(1).random(N), tol=1e-10)
        w = s - 1 / m
    j = np.argsort(-w.real)[1]
    return float(-w[j].real), V[:, j].real


def split(Q):
    """(group index 0/1 of every state, rate of the mode that defines the split). Which group is 0 is arbitrary."""
    rate, v = second_mode(Q)
    return (v > (v.min() + v.max()) / 2).astype(int), rate


def overlap(groups, lab, pi):
    """The smaller of the two pi-weighted Jaccard indices between a label (values 0, 1; -1 outside both) and the label
    read from the groups, each group taking the label value it holds the larger share of."""
    ok = lab >= 0; p = np.where(ok, pi, 0.0); p = p / p.sum()
    share = [np.bincount(groups, weights=p * (lab == a), minlength=2) / p[lab == a].sum() for a in (0, 1)]
    read = (share[1] > share[0]).astype(int)[groups]
    def jaccard(a):
        union = p[(read == a) | ((lab == a) & ok)].sum()
        return p[(read == a) & (lab == a)].sum() / union if union > 0 else 0.0
    return float(min(jaccard(0), jaccard(1)))
