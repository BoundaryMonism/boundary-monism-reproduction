"""The textbook cases' chains: escape over a fluctuating barrier (A1 to A4, A2b), a Hasselmann-type slow variable (H1),
and slaving (S1, S2; F: label the follower's sign, D: label the driver's sign). Parameters and expected answers were
fixed from each literature before any chain was built.

SCORED gives, per case, each region's expected answer: 'T1' self-held where its lower-edge rule admits it, 'T2' held
(never admitted), 'T3' no reduced description (never admitted), None unscored."""
import math
import numpy as np, scipy.sparse as sp


def zgrid(n):
    h = 3.0 / n; return -1.5 + h * (np.arange(n) + 0.5), h


def product_chain(sizes, moves):
    """moves: list of functions g(G) -> list of (atom_index, delta, rate_array) for every state; one atom per move."""
    N = int(np.prod(sizes)); G = np.array(np.unravel_index(np.arange(N), sizes)); strides = np.array(
        [int(np.prod(sizes[i + 1:])) for i in range(len(sizes))])
    r, c, v = [], [], []
    for mv in moves:
        for ai, dlt, rate in mv(G):
            new = G[ai] + dlt; ok = (new >= 0) & (new < sizes[ai]) & (rate > 0)
            src = np.nonzero(ok)[0]; r.append(src); c.append(src + dlt * strides[ai]); v.append(rate[ok])
    r, c, v = map(np.concatenate, (r, c, v))
    Q = sp.csr_matrix((v, (r, c)), shape=(N, N)); Q.sum_duplicates()
    Q = Q - sp.diags(np.asarray(Q.sum(1)).ravel())
    return Q.tocsr(), G


def grid_moves(ai, z, h, T, U):
    """U(G, zvals) -> potential of atom ai's coordinate value zvals given the other atoms in G."""
    def mv(G):
        out = []
        z0 = z[G[ai]]
        for dlt in (-1, 1):
            j = np.clip(G[ai] + dlt, 0, len(z) - 1); z1 = z[j]
            rate = (T / h ** 2) * np.exp(-(U(G, z1) - U(G, z0)) / (2 * T))
            rate = np.where(G[ai] + dlt == j, rate, 0.0)
            out.append((ai, dlt, rate))
        return out
    return mv


def case_A(gamma, n=40, dV=(6.0, 11.0)):
    x, h = zgrid(n); dV = np.array(dV)
    U = lambda G, xv: dV[G[1]] * (xv ** 2 - 1) ** 2
    flip = lambda G: [(1, 1, np.where(G[1] == 0, gamma, 0.0)), (1, -1, np.where(G[1] == 1, gamma, 0.0))]
    Q, G = product_chain([n, 2], [grid_moves(0, x, h, 1.0, U), flip])
    lab = (x[G[0]] > 0).astype(int)
    return dict(atoms=['X', 'B'], sizes=[n, 2], Q=Q, parts={'X': ['X'], 'B': ['B']}, label=lab, core='X')


def case_H(a=600.0, kappa=12.25, n=40, dV=5.0, M=4):
    y, h = zgrid(n)
    U = lambda G, yv: dV * (yv ** 2 - 1) ** 2 - kappa * (G[1] - M) * yv
    def wmv(G):
        j = G[1] - M
        return [(1, 1, a * (M - j).astype(float)), (1, -1, a * (M + j).astype(float))]
    Q, G = product_chain([n, 2 * M + 1], [grid_moves(0, y, h, 1.0, U), wmv])
    lab = (y[G[0]] > 0).astype(int)
    return dict(atoms=['Y', 'W'], sizes=[n, 2 * M + 1], Q=Q, parts={'Y': ['Y'], 'W': ['W']}, label=lab, core='Y')


def case_S(dVD, kappa, TF, TD=0.25, nD=30, nF=60, core='F'):
    d, hD = zgrid(nD); f, hF = zgrid(nF)
    UD = lambda G, dv: dVD * (dv ** 2 - 1) ** 2
    UF = lambda G, fv: 0.5 * kappa * (fv - d[G[0]]) ** 2
    Q, G = product_chain([nD, nF], [grid_moves(0, d, hD, TD, UD), grid_moves(1, f, hF, TF, UF)])
    lab = ((f[G[1]] if core == 'F' else d[G[0]]) > 0).astype(int)
    return dict(atoms=['D', 'F'], sizes=[nD, nF], Q=Q, parts={'D': ['D'], 'F': ['F']}, label=lab, core=core)


MU_LO = math.sqrt(48 * 24) / (2 * math.pi) * math.exp(-6)
MU_HI = math.sqrt(88 * 44) / (2 * math.pi) * math.exp(-11)
CASES = {
    'A1': lambda: case_A(MU_HI / 300),
    'A2': lambda: case_A(math.sqrt(MU_HI * MU_LO)),
    'A2b': lambda: case_A(MU_LO / 4),
    'A3': lambda: case_A(100 * MU_LO),
    'A4': lambda: case_A(3000.0),
    'H1': lambda: case_H(),
    'S1F': lambda: case_S(1.0, 100.0, 4.0, core='F'),
    'S1D': lambda: case_S(1.0, 100.0, 4.0, core='D'),
    'S2F': lambda: case_S(2.5, 200.0, 14.58, core='F'),
    'S2D': lambda: case_S(2.5, 200.0, 14.58, core='D'),
}
SCORED = {  # region -> 'T1' (self-held, window rule), 'T2'/'T3' (never), None (unscored)
    'A1': {('X',): 'T1', ('X', 'B'): None}, 'A2': {('X',): 'T3', ('X', 'B'): None},
    'A2b': {('X',): 'T3', ('X', 'B'): None}, 'A3': {('X',): 'T1', ('X', 'B'): None},
    'A4': {('X',): 'T1', ('X', 'B'): None}, 'H1': {('Y',): 'T1', ('Y', 'W'): None},
    'S1F': {('F',): 'T2', ('F', 'D'): 'T1'}, 'S2F': {('F',): 'T2', ('F', 'D'): 'T1'},
    'S1D': {('D',): 'T1', ('D', 'F'): None}, 'S2D': {('D',): 'T1', ('D', 'F'): None},
}
