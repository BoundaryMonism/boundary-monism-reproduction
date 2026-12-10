"""Ball and bowl chain.
Atoms: b1, b2 (the ball's two constituents, positions on a ring of 5), x (the ball's place, 4 sites: wells {0,1}
and {2,3}), w1, w2 (the bowl's two constituents, ring of 5), t (the bowl's tilt).
Parts: Bp = {b1, b2} (ball cohesion), X = {x}, Wp = {w1, w2} (bowl cohesion), T = {t}.
Pairs: a pair is bound when its constituents' ring distance is <= 1. Each constituent hops +-1 at rate 1 when the
move keeps the binding state; a move that binds or unbinds passes a barrier: rate exp(-Eb - dU/2), U = -J bound,
0 unbound (mutual attraction J and the activation barrier depend only on the pair's own atoms).
Ball place: in-well hops (0<->1, 2<->3) at rate m; the barrier hop 1<->2 at m exp(-Bx - dU/2), with
m = 1 (ball bound) or 0.5 (ball dissociated), Bx = 6 (bowl bound) or 4.5 (bowl dissociated), and
U = +s h/2 on well 0, -s h/2 on well 1, s = +1 at t = 0 and -1 at t = 1. The tilt flips at rate r_t.
Settings: F1 tilt one value (t = 0), h = 1; F2 tilt flipping at 1e-7, h = 1; M tilt flipping at 2e-4, h = 10.
Labels: ballcoh (core Bp, 1 = dissociated), bowlcoh (core Wp, 1 = dissociated), well (core X, 1 = x >= 2)."""
import itertools, math
import numpy as np, scipy.sparse as sps

RING = 5; NX = 4; J = 0.5; EB = {'b': 9.0, 'w': 10.0}
SETTINGS = {'F1': dict(nt=1, rt=0.0, h=1.0), 'F2': dict(nt=2, rt=1e-7, h=1.0), 'M': dict(nt=2, rt=2e-4, h=10.0)}
ATOMS = ['b1', 'b2', 'x', 'w1', 'w2', 't']
PARTS = {'Bp': ['b1', 'b2'], 'X': ['x'], 'Wp': ['w1', 'w2'], 'T': ['t']}
LABELS = {'ballcoh': 'Bp', 'bowlcoh': 'Wp', 'well': 'X'}


def rdist(a, b):
    z = abs(a - b) % RING
    return min(z, RING - z)


def bound(a, b):
    return rdist(a, b) <= 1


def pair_rate(a, b, a2, b2, Eb):
    s0, s1 = bound(a, b), bound(a2, b2)
    if s0 == s1:
        return 1.0
    dU = (-J if s1 else 0.0) - (-J if s0 else 0.0)
    return math.exp(-Eb - dU / 2)


def build(setting):
    cfg = SETTINGS[setting]
    sizes = dict(b1=RING, b2=RING, x=NX, w1=RING, w2=RING, t=cfg['nt'])
    states = list(itertools.product(*[range(sizes[a]) for a in ATOMS]))
    N = len(states); pos = {s: i for i, s in enumerate(states)}
    rows, cols, vals = [], [], []

    def add(i, d, r):
        j = pos[tuple(d[a] for a in ATOMS)]
        if j != i and r > 0:
            rows.append(i); cols.append(j); vals.append(r)

    for i, s in enumerate(states):
        d = dict(zip(ATOMS, s))
        for (p, q, key) in (('b1', 'b2', 'b'), ('w1', 'w2', 'w')):
            for who in (p, q):
                for dx in (-1, 1):
                    nd = dict(d); nd[who] = (d[who] + dx) % RING
                    add(i, nd, pair_rate(d[p], d[q], nd[p], nd[q], EB[key]))
        m = 1.0 if bound(d['b1'], d['b2']) else 0.5
        Bx = 6.0 if bound(d['w1'], d['w2']) else 4.5
        sg = 1 if d['t'] == 0 else -1
        U = lambda x: (sg * cfg['h'] / 2) if x < 2 else (-sg * cfg['h'] / 2)
        for dx in (-1, 1):
            y = d['x'] + dx
            if 0 <= y < NX:
                nd = dict(d); nd['x'] = y
                if {d['x'], y} == {1, 2}:
                    r = m * math.exp(-Bx - (U(y) - U(d['x'])) / 2)
                else:
                    r = m
                add(i, nd, r)
        if cfg['nt'] == 2:
            nd = dict(d); nd['t'] = 1 - d['t']; add(i, nd, cfg['rt'])
    Q = sps.csr_matrix((vals, (rows, cols)), shape=(N, N))
    Q = (Q - sps.diags(np.asarray(Q.sum(1)).ravel())).tocsr()
    c = {a: np.array([s[k] for s in states]) for k, a in enumerate(ATOMS)}
    labs = {'ballcoh': np.array([0 if bound(s[0], s[1]) else 1 for s in states]),
            'bowlcoh': np.array([0 if bound(s[3], s[4]) else 1 for s in states]),
            'well': (c['x'] >= 2).astype(int)}
    return dict(N=N, Q=Q, c=c, sizes=sizes, labs=labs, states=states, cfg=cfg)


def stationary(Q):
    """pi Q = 0, sum 1 (sparse LU on Q^T with one equation replaced by normalization)."""
    import scipy.sparse.linalg as sla
    N = Q.shape[0]
    A = Q.T.tolil(); A[0, :] = np.ones(N)
    b = np.zeros(N); b[0] = 1.0
    p = sla.spsolve(A.tocsc(), b)
    p = np.maximum(p, 0)
    return p / p.sum()
