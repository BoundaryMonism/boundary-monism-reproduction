"""The holder cases as small chains (criterion paper, Section 7 and Appendix C.1): a ball in a fixed double-well
bowl; the ball under a tilt that flips slowly, within the span or fast; the two-tilt ball; an atom in a trap whose
place moves slowly or within the span, or is fixed; a flame with a fixed supply and one whose supply its own heat
draws in; a bound pair. make() builds each chain with the replaced law, the drive laws and the copy test's P_e.
The reported values come from stable.regenerate(), which evaluates these chains with stable stationary solves and a
high-precision propagator."""
import math, itertools
import numpy as np
from . import rows as R
from . import criterion as C


def make(atoms, sizes, moves, label, region):
    """atoms: names; sizes: dict; moves(state dict) -> list of (new state dict, rate); label(state) -> 0/1/-1."""
    shape = [sizes[a] for a in atoms]
    states = list(itertools.product(*[range(n) for n in shape]))
    N = len(states); pos = {s: i for i, s in enumerate(states)}
    Q = np.zeros((N, N))
    for i, s in enumerate(states):
        d = dict(zip(atoms, s))
        for nd, r in moves(d):
            j = pos[tuple(nd[a] for a in atoms)]
            if j != i: Q[i, j] += r
    np.fill_diagonal(Q, -Q.sum(1))
    c = {a: np.array([s[k] for s in states]) for k, a in enumerate(atoms)}
    lab = np.array([label(dict(zip(atoms, s))) for s in states])
    pi = R.stationary(Q)
    Env = [a for a in atoms if a not in region]
    def code(at):
        k = np.zeros(N, np.int64)
        for a in at: k = k * sizes[a] + c[a]
        return k
    kS, kE = code(region), code(Env)
    uS = np.unique(kS); sidx = np.searchsorted(uS, kS); nS = len(uS)
    rho = np.zeros((N, nS)); off = Q.copy(); np.fill_diagonal(off, 0)
    np.add.at(rho, (np.repeat(np.arange(N), N), np.tile(sidx, N)), off.ravel()); rho[np.arange(N), sidx] = 0
    index = {(int(kS[i]), int(kE[i])): i for i in range(N)}
    par = []
    for j in Env:
        varies = False
        for i in range(N):
            for v in range(sizes[j]):
                s2 = list(states[i]); s2[atoms.index(j)] = v
                if not np.allclose(rho[i], rho[pos[tuple(s2)]], atol=1e-13):
                    varies = True; break
            if varies: break
        if varies: par.append(j)
    piA = [pi[lab == a].sum() for a in (0, 1)]
    starts = [np.where(lab == a, pi, 0) / piA[a] for a in (0, 1)]
    B = dict(N=N, Q=Q, pi=pi, lab=lab, starts=starts, c=c, Env=Env, sizes=sizes, par=par, kS=kS, kE=kE, uS=uS,
             sidx=sidx, rho=rho, index=index, spQ=C.ExpmSpec(Q))
    B['Qr'] = C.replaced_law(B); B['pir'] = R.stationary(B['Qr']); B['spR'] = C.ExpmSpec(B['Qr'])
    B['rev'] = R.reversible(B['Qr'], B['pir'])
    B['FL'] = C.flaws(B); B['Pe_r'] = R.Pe(B, B['pir'])
    return B


def arr(U, T, k0=1.0):
    return lambda x, y: k0 * math.exp(-(U(y) - U(x)) / (2 * T))


NX = 10
def dw(x, b=5.0):  # double well, minima near 2 and 7, barrier b at 4.5
    z = (x - 4.5) / 2.5
    return b * (z * z - 1) ** 2


def ball_moves(Ufn, T=0.5):
    def mv(d):
        out = []
        for dx in (-1, 1):
            y = d['x'] + dx
            if 0 <= y < NX:
                nd = dict(d); nd['x'] = y
                out.append((nd, math.exp(-(Ufn(y, d) - Ufn(d['x'], d)) / (2 * T))))
        return out
    return mv


def which(d): return int(d['x'] >= 5)


def case_fixed_bowl():
    return make(['x', 'bowl'], dict(x=NX, bowl=1), ball_moves(lambda x, d: dw(x)), which, ['x'])


def case_tilt(rate, h):
    def m(d):
        out = ball_moves(lambda x, dd: dw(x) + h * (x - 4.5) / 4.5 * (1 if dd['t'] == 0 else -1))(d)
        nd = dict(d); nd['t'] = 1 - d['t']; out.append((nd, rate)); return out
    return make(['x', 't'], dict(x=NX, t=2), m, which, ['x'])


def case_trap(rate, k=1.5):
    cen = (2, 7)
    def m(d):
        out = ball_moves(lambda x, dd: k * (x - cen[dd['p']]) ** 2)(d)
        if rate > 0:
            nd = dict(d); nd['p'] = 1 - d['p']; out.append((nd, rate))
        return out
    return make(['x', 'p'], dict(x=NX, p=2 if rate > 0 else 1), m, which, ['x'])


def case_combo(h_slow=0.3, r_slow=1e-6, h_fast=3.0, r_fast=30.0):
    """Ball in a double well under two tilts: a slow weak one (a condition that informs the label without picking
    it) and a fast strong one (a drive whose excursions cause exits)."""
    def m(d):
        U = lambda x, dd: dw(x) + (h_slow * (1 if dd['t'] == 0 else -1) + h_fast * (1 if dd['k'] == 0 else -1)) * (x - 4.5) / 4.5
        out = ball_moves(U)(d)
        nd = dict(d); nd['t'] = 1 - d['t']; out.append((nd, r_slow))
        nd = dict(d); nd['k'] = 1 - d['k']; out.append((nd, r_fast))
        return out
    return make(['x', 't', 'k'], dict(x=NX, t=2, k=2), m, which, ['x'])


FLAME_U = [0.2, 0.2, 0.2, 0.4, 1.0, 2.5, 2.5, 2.5, 2.5]


def case_flame(react):
    """theta in 0..9 (heat), label lit = theta >= 5; heating needs the supply (up rates scale with it), cooling at
    rate 1. Supply fixed at 1, or drawn in by the flame's own heat: s -> 1 at rate 0.5 while lit, s -> 0 at rate
    0.5 while unlit, with the up rates scaled by 0.8 at s = 0."""
    def m(d):
        out = []
        th = d['th']; s = 1.0 if (not react or d['s'] == 1) else 0.8
        if th + 1 < 10:
            nd = dict(d); nd['th'] = th + 1; out.append((nd, s * FLAME_U[th]))
        if th > 0:
            nd = dict(d); nd['th'] = th - 1; out.append((nd, 1.0))
        if react:
            nd = dict(d); nd['s'] = 1 - d['s']
            out.append((nd, 0.5 if (th >= 5) != (d['s'] == 1) else 0.0))
        return out
    return make(['th', 's'], dict(th=10, s=2 if react else 1), m, lambda d: int(d['th'] >= 5), ['th'])


def case_pair():
    """Two particles on a ring of 8 sites; bound when adjacent or coincident; binding and unbinding pass a barrier."""
    n = 8
    def dist(a, b):
        z = abs(a - b) % n; return min(z, n - z)
    def m(d):
        out = []
        for p in ('x1', 'x2'):
            for dx in (-1, 1):
                nd = dict(d); nd[p] = (d[p] + dx) % n
                d0, d1 = dist(d['x1'], d['x2']), dist(nd['x1'], nd['x2'])
                r = 1.0
                if (d0 <= 1) != (d1 <= 1): r = math.exp(-5.0)
                out.append((nd, r))
        return out
    return make(['x1', 'x2', 'bath'], dict(x1=n, x2=n, bath=1), m, lambda d: int(dist(d['x1'], d['x2']) > 1), ['x1', 'x2'])
