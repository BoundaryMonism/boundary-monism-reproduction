"""The holder and designed cases as chains of the second engine (engine.py): model definitions only, with the parameters
of criterion paper, Appendices C.1 and C.2. The designed cases' generators are the stored ones."""
import math
import numpy as np, scipy.sparse as sp
from . import engine as J

def build(atoms, sizes, moves, label, parts=None):
    shape = [sizes[a] for a in atoms]
    N = int(np.prod(shape))
    co = np.array(np.unravel_index(np.arange(N), shape)).T
    rows, cols, vals = [], [], []
    for i in range(N):
        d = dict(zip(atoms, co[i]))
        for nd, r in moves(d):
            j = np.ravel_multi_index(tuple(nd[a] for a in atoms), shape)
            if j != i and r > 0:
                rows.append(i); cols.append(j); vals.append(r)
    Q = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    lab = np.array([label(dict(zip(atoms, co[i]))) for i in range(N)])
    parts = parts or {a: [k] for k, a in enumerate(atoms)}
    return J.Chain(shape, atoms, Q, parts, lab, [0])

NX = 10
def dw(x, b=5.0):
    z = (x - 4.5) / 2.5
    return b * (z * z - 1) ** 2

def ball_moves(U, T=0.5):
    def mv(d):
        out = []
        for dx in (-1, 1):
            y = int(d['x']) + dx
            if 0 <= y < NX:
                nd = dict(d); nd['x'] = y
                out.append((nd, math.exp(-(U(y, d) - U(int(d['x']), d)) / (2 * T))))
        return out
    return mv

which = lambda d: int(d['x'] >= 5)

def fixed_bowl():
    return build(['x', 'bowl'], dict(x=NX, bowl=1), ball_moves(lambda x, d: dw(x)), which)

def tilt(rate, h):
    def m(d):
        out = ball_moves(lambda x, dd: dw(x) + h * (x - 4.5) / 4.5 * (1 if dd['t'] == 0 else -1))(d)
        nd = dict(d); nd['t'] = 1 - d['t']; out.append((nd, rate)); return out
    return build(['x', 't'], dict(x=NX, t=2), m, which)

def trap(rate, k=1.5):
    cen = (2, 7)
    def m(d):
        out = ball_moves(lambda x, dd: k * (x - cen[dd['p']]) ** 2)(d)
        if rate > 0:
            nd = dict(d); nd['p'] = 1 - d['p']; out.append((nd, rate))
        return out
    return build(['x', 'p'], dict(x=NX, p=2 if rate > 0 else 1), m, which)

def combo(h_slow=0.3, r_slow=1e-6, h_fast=3.0, r_fast=30.0):
    def m(d):
        U = lambda x, dd: dw(x) + (h_slow * (1 if dd['t'] == 0 else -1) + h_fast * (1 if dd['k'] == 0 else -1)) * (x - 4.5) / 4.5
        out = ball_moves(U)(d)
        nd = dict(d); nd['t'] = 1 - d['t']; out.append((nd, r_slow))
        nd = dict(d); nd['k'] = 1 - d['k']; out.append((nd, r_fast))
        return out
    return build(['x', 't', 'k'], dict(x=NX, t=2, k=2), m, which)

FLAME_U = [0.2, 0.2, 0.2, 0.4, 1.0, 2.5, 2.5, 2.5, 2.5]
def flame(react):
    def m(d):
        out = []
        th = int(d['th']); s = 1.0 if (not react or d['s'] == 1) else 0.8
        if th + 1 < 10:
            nd = dict(d); nd['th'] = th + 1; out.append((nd, s * FLAME_U[th]))
        if th > 0:
            nd = dict(d); nd['th'] = th - 1; out.append((nd, 1.0))
        if react:
            nd = dict(d); nd['s'] = 1 - d['s']
            out.append((nd, 0.5 if (th >= 5) != (d['s'] == 1) else 0.0))
        return out
    return build(['th', 's'], dict(th=10, s=2 if react else 1), m, lambda d: int(d['th'] >= 5))

def pair():
    n = 8
    def dist(a, b):
        z = abs(int(a) - int(b)) % n; return min(z, n - z)
    def m(d):
        out = []
        for p in ('x1', 'x2'):
            for dx in (-1, 1):
                nd = dict(d); nd[p] = (int(d[p]) + dx) % n
                d0, d1 = dist(d['x1'], d['x2']), dist(nd['x1'], nd['x2'])
                r = 1.0
                if (d0 <= 1) != (d1 <= 1): r = math.exp(-5.0)
                out.append((nd, r))
        return out
    return build(['x1', 'x2', 'bath'], dict(x1=n, x2=n, bath=1), m, lambda d: int(dist(d['x1'], d['x2']) > 1))

CASES = [('fixed bowl', fixed_bowl, [0]), ('strong tilt 1e-6', lambda: tilt(1e-6, 3.0), [0]),
         ('strong tilt 1e-3', lambda: tilt(1e-3, 3.0), [0]), ('strong tilt 30', lambda: tilt(30.0, 3.0), [0]),
         ('strong tilt 3000', lambda: tilt(3000.0, 3.0), [0]), ('weak tilt 1e-6', lambda: tilt(1e-6, 0.3), [0]),
         ('two-tilt', combo, [0]), ('trap 1e-6', lambda: trap(1e-6), [0]), ('trap 1e-3', lambda: trap(1e-3), [0]),
         ('fixed trap', lambda: trap(0.0), [0]), ('flame fixed', lambda: flame(False), [0]),
         ('flame supply', lambda: flame(True), [0]), ('bound pair', pair, [0, 1])]


def designed(case, region):
    """(chain, atom indices of the region) of a designed case; the label is the sign of the region's majority, tie at 0, or
    B >= 6 for the two recorders"""
    from ..dense import rows
    c = rows.chain(case); names = c['names']; sizes = [c['sizes'][a] for a in names]
    perm = np.ravel_multi_index(tuple(np.asarray(c['c'][a]) for a in names), sizes)      # stored index -> this engine's
    Q = sp.coo_matrix(c['Q']); Q = sp.csr_matrix((Q.data, (perm[Q.row], perm[Q.col])), shape=Q.shape)
    co = np.array(np.unravel_index(np.arange(len(perm)), sizes)).T; idx = [names.index(a) for a in region.split()]
    if case in ('A2', 'A5'): lab = (co[:, names.index('B')] >= 6).astype(int)
    else:
        s = sum(2 * co[:, i] - 1 for i in idx); lab = np.where(s > 0, 0, np.where(s < 0, 1, -1))
    return J.Chain(sizes, names, Q, {'S': idx}, lab, idx), idx
