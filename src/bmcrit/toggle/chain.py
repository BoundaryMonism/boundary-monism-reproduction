"""The genetic toggle switch (criterion paper, Section 8.4 and Appendix C.4).
Atoms U, V (free copy numbers 0..M), OU, OV (0 free, 1 bound). State index = C-order over sizes [M+1, M+1, 2, 2].
Transitions (d = 1), each changing exactly one atom:
  U birth n_U -> n_U+1 at g if OU free (0 if bound), blocked at n_U = M;  U death at d n_U;
  OU free -> bound at h n_V (n_V - 1)/2;  bound -> free at f;  V, OV the same with U and V exchanged."""
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

ATOMS = ['U', 'V', 'OU', 'OV']
MIRROR_ATOM = {'U': 'V', 'V': 'U', 'OU': 'OV', 'OV': 'OU'}
REGIMES = {
    'R1': dict(g=40.0, h=125.0, f=1000.0, d=1.0, M=80, theta=8),
    'R2': dict(g=40.0, h=7.8125, f=1000.0, d=1.0, M=80, theta=17),
}
# the file's single pre-fixed rescale of R1, applied only if the gate fails
R1_RESCALED = dict(g=60.0, h=2 * 1000.0 / 36.0, f=1000.0, d=1.0, M=110, theta=12)


def params(regime, rescaled=False):
    if regime == 'R1' and rescaled:
        return dict(R1_RESCALED)
    return dict(REGIMES[regime])


def build(p):
    M = p['M']; g, h, f, d = p['g'], p['h'], p['f'], p['d']
    sizes = [M + 1, M + 1, 2, 2]
    N = int(np.prod(sizes))
    nU, nV, oU, oV = np.unravel_index(np.arange(N), sizes)
    st = np.arange(N)
    stride = {'U': 4 * (M + 1), 'V': 4, 'OU': 2, 'OV': 1}
    rows, cols, vals = [], [], []

    def add(mask, delta, rate):
        r = st[mask]; rows.append(r); cols.append(r + delta); vals.append(np.asarray(rate, float)[mask] if np.ndim(rate) else np.full(r.size, rate))
    # U birth / death
    add((oU == 0) & (nU < M), stride['U'], g)
    add(nU > 0, -stride['U'], d * nU)
    add((oV == 0) & (nV < M), stride['V'], g)
    add(nV > 0, -stride['V'], d * nV)
    # operators: OU bound by a V pair, OV bound by a U pair
    add((oU == 0), stride['OU'], h * nV * (nV - 1) / 2.0)
    add((oU == 1), -stride['OU'], f)
    add((oV == 0), stride['OV'], h * nU * (nU - 1) / 2.0)
    add((oV == 1), -stride['OV'], f)
    r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
    keep = v > 0
    r, c, v = r[keep], c[keep], v[keep]
    Q = sp.csr_matrix((v, (r, c)), shape=(N, N))
    Q = Q - sp.diags(np.asarray(Q.sum(1)).ravel())
    Q = Q.tocsr(); Q.sort_indices()
    coords = {'U': nU, 'V': nV, 'OU': oU, 'OV': oV}
    return dict(Q=Q, N=N, sizes=dict(zip(ATOMS, sizes)), atoms=list(ATOMS), c=coords, p=p)


def stationary(Q, k=None):
    """Stationary law by a direct sparse solve: pi_k pinned to 1 at a state k of high probability, then
    pi_{-k} Q_{-k,-k} = -Q_{k,-k}, two steps of iterative refinement, normalization. Returns pi and the residual
    ||pi Q||_1 / max|Q_ii|. If k is None, k is found by a first solve pinned at state 0 and refined by a second."""
    N = Q.shape[0]
    if k is None:
        if N <= 2000:
            x0 = np.abs(np.real(np.linalg.svd(Q.toarray().T)[2][-1]))
        else:
            w, v = spl.eigs(Q.T.tocsc(), k=1, sigma=-1e-9 * abs(Q.diagonal()).max())
            x0 = np.abs(np.real(v[:, 0]))
        k = int(np.argmax(x0))
    keep = np.ones(N, bool); keep[k] = False
    QT = Q.T.tocsr()
    A = QT[keep][:, keep].tocsc()
    b = -np.asarray(QT[keep][:, [k]].todense()).ravel()
    lu = spl.splu(A, permc_spec='COLAMD')
    y = lu.solve(b)
    for _ in range(2):
        y = y + lu.solve(b - A @ y)
    x = np.zeros(N); x[keep] = y; x[k] = 1.0
    x = np.maximum(x, 0); x /= x.sum()
    res = float(np.abs(Q.T @ x).sum() / np.abs(Q.diagonal()).max())
    return x, res


def mirror_perm(cs):
    """Index map x -> mirror(x): (nU, nV, oU, oV) -> (nV, nU, oV, oU)."""
    s = [cs['sizes'][a] for a in ATOMS]
    c = cs['c']
    return np.ravel_multi_index((c['V'], c['U'], c['OV'], c['OU']), s)


def labels(cs):
    c = cs['c']; th = cs['p']['theta']
    return {
        'L1': (c['U'] > c['V']).astype(int),     # ties to 0
        'L1m': (c['V'] > c['U']).astype(int),    # mirror of L1 (n_V > n_U, ties to 0)
        'LU': (c['U'] > th).astype(int),
        'LV': (c['V'] > th).astype(int),
        'LO': (c['OU'] == 1).astype(int),
        'LOp': (c['OV'] == 1).astype(int),
    }


# label -> (core atoms, parts as declared: the core is one part, every other atom a part of its own,
#           regions listed in the answers with their translation rule)
LABELS = {
    'L1': dict(core=('U', 'V'), regions={('U', 'V'): 'T1', ('U', 'V', 'OU'): 'T4', ('U', 'V', 'OV'): 'T4',
                                         ('U', 'V', 'OU', 'OV'): 'T4'}),
    'LU': dict(core=('U',), regions={('U',): 'T2', ('U', 'OU'): 'T2', ('U', 'OV'): 'T2', ('U', 'OU', 'OV'): 'T2',
                                     ('U', 'V'): 'T1', ('U', 'V', 'OU'): 'T4', ('U', 'V', 'OV'): 'T4',
                                     ('U', 'V', 'OU', 'OV'): 'T4'}),
    'LO': dict(core=('OU',), regions={('OU',): 'T2', ('OU', 'U'): 'T2', ('OU', 'OV'): 'T2', ('OU', 'U', 'OV'): 'T2',
                                      ('OU', 'V'): 'T2', ('OU', 'V', 'OV'): 'T2', ('OU', 'U', 'V'): 'T1',
                                      ('OU', 'U', 'V', 'OV'): 'T4'}),
}
SELECT_EXPECTED = {'L1': ('U', 'V'), 'LU': ('U', 'V'), 'LO': ('OU', 'U', 'V')}


def mirror_label(lab):
    return {'L1': 'L1m', 'LU': 'LV', 'LO': 'LOp'}[lab]


def label_spec(lab):
    """Label spec for a label or its mirror (mirror regions are the mirror images)."""
    if lab in LABELS:
        return LABELS[lab]
    base = {'L1m': 'L1', 'LV': 'LU', 'LOp': 'LO'}[lab]
    s = LABELS[base]
    mr = lambda reg: tuple(MIRROR_ATOM[a] for a in reg)
    return dict(core=mr(s['core']), regions={mr(r): t for r, t in s['regions'].items()}, mirror_of=base)


def parts_of(lab):
    core = label_spec(lab)['core']
    return [tuple(core)] + [(a,) for a in ATOMS if a not in core]


def mean_field(p):
    """Mean-field fixed points in copies with occupancy c n^2/(1 + c n^2) (the file's reduction) and with
    c n(n-1)/(1 + c n(n-1)) (the chain's propensity), c = h/(2f)."""
    from scipy.optimize import brentq
    c = p['h'] / (2 * p['f']); g, d = p['g'], p['d']
    out = {}
    for kind, q in (('n2', lambda n: c * n * n), ('n(n-1)', lambda n: c * max(n * (n - 1), 0.0))):
        prod = lambda v: g / d / (1 + q(v))
        F = lambda u: prod(prod(u)) - u
        xs = np.linspace(0, g / d * 1.2, 200001); fv = np.array([F(x) for x in xs[::50]]); xx = xs[::50]
        roots = []
        for i in range(len(xx) - 1):
            if fv[i] == 0: roots.append(xx[i])
            elif fv[i] * fv[i + 1] < 0: roots.append(brentq(F, xx[i], xx[i + 1], xtol=1e-12))
        pts = sorted({(round(u, 6), round(prod(u), 6)) for u in roots})
        sad = [pt for pt in pts if abs(pt[0] - pt[1]) < 1e-4]
        stab = [pt for pt in pts if abs(pt[0] - pt[1]) >= 1e-4]
        out[kind] = dict(fixed_points=pts, saddle=sad, stable=stab)
    out['alpha'] = g / d * math.sqrt(c); out['c'] = c
    return out
