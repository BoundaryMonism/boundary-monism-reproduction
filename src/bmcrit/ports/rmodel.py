"""The regulator's world with Sigma's refresh moves given by a kernel (a ported rule). Everything except Sigma's moves at Y's
refreshes is the regulator's model.build, line for line (a test checked that build(kernel=design_kernel) equals model.build
exactly). Atoms and their order are the regulator's: X, D, R, C, S (Sigma, L levels), I, Y.

Sigma's joint moves: at a refresh y -> y' (rate ry * P(y' | x, C)), with I = 1, Sigma moves from level s to level t with
probability KER[C, s, j, k, t]; with I = 0 a refresh moves Y alone. Gains per level: P['Ks'].
"""
import os, sys
import numpy as np, scipy.sparse as sp
from ..regulator import model as M                 # the regulator's model (params, grids, ydist, updown)


def build(P, KER, world='two', lam=1.0, hold=None, working=False, kb=0.0, wear=True):
    gd, gx, gy = M.grids(P); sizes = M.sizes_of(P); NX = len(gx); nS = len(P['Ks']); ny = len(gy)
    assert KER.shape == (2, nS, ny, ny, nS)
    G = np.indices(sizes).reshape(7, -1); N = G.shape[1]
    stride = np.array([int(np.prod(sizes[i + 1:])) for i in range(7)])
    ar = np.arange(N)
    brk = G[0] == NX; live = ~brk
    x = np.where(brk, 0.0, gx[np.minimum(G[0], NX - 1)]); d = gd[G[1]]; r = gd[G[2]]
    C = G[3]; s = G[4]; I = G[5]; yv = gy[G[6]]
    Ks = np.array(P['Ks'], float)
    a = np.array(P['a'], float)[C]; q = np.array(P['q'], float)[C]; rn = np.array(P['rn'], float)[C] * lam
    K = Ks[s] if hold is None else np.full(N, float(hold))
    R_, C_, V_ = [], [], []

    def add(rate, tgt):
        m = rate > 0
        R_.append(ar[m]); C_.append(tgt[m]); V_.append(rate[m])

    def step(atom, dd, rate):
        nx = G[atom] + dd; ok = (nx >= 0) & (nx < sizes[atom])
        add(np.where(ok, rate, 0.0), ar + dd * stride[atom])

    # B, as in the regulator
    up, dn = M.updown(P['g'] * ((d - r) - x), 2 * P['T'] * P['g'], P['hx'])
    up = np.where(live, up, 0.0); dn = np.where(live, dn, 0.0)
    top = G[0] == NX - 1; bot = G[0] == 0
    step(0, 1, np.where(top, 0.0, up)); step(0, -1, np.where(bot, 0.0, dn))
    to_broken = ar + (NX - G[0]) * stride[0]
    add(np.where(top, up, 0.0) + np.where(bot, dn, 0.0), to_broken)
    if kb > 0: add(np.where(live, kb, 0.0), to_broken)
    add(np.where(brk, P['rb'], 0.0), ar + (NX // 2 - G[0]) * stride[0])
    # D
    up, dn = M.updown(-a * d, q, P['h']); step(1, 1, up); step(1, -1, dn)
    # R, as in the regulator
    up, dn = M.updown(K * yv, 0.0, P['h'])
    step(2, 1, np.where(live, up, 0.0)); step(2, -1, np.where(live, dn, 0.0))
    up, dn = M.updown(-P['kr'] * r, 0.0, P['h'])
    step(2, 1, np.where(brk, up, 0.0)); step(2, -1, np.where(brk, dn, 0.0))
    # C
    if world == 'two':
        step(3, 1, np.where(C == 0, P['kc'], 0.0)); step(3, -1, np.where(C == 1, P['kc'], 0.0))
    # Y refreshes with Sigma's kernel moves (I = 1); Y alone otherwise
    pY = M.ydist(x, rn, gy)
    run = I == 1
    for k in range(ny):
        rate = P['ry'] * pY[:, k]
        dy = (k - G[6]) * stride[6]
        for t in range(nS):
            pt = KER[C, s, G[6], k, t]
            add(np.where(run, rate * pt, 0.0), ar + dy + (t - s) * stride[4])
        add(np.where(~run & (dy != 0), rate, 0.0), ar + dy)
    # I (wear and repair)
    rest = (live & (np.abs(x) <= P['arest'])).astype(float)
    if not working and wear:
        step(5, -1, np.where(I == 1, P['delta'], 0.0)); step(5, 1, np.where(I == 0, P['rho'] * rest, 0.0))
    Q = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(N, N))
    Q.sum_duplicates()
    keep = np.ones(N, bool)
    if world == 'noisy': keep &= C == 0
    if world == 'clear': keep &= C == 1
    if working: keep &= I == 1
    idx = np.nonzero(keep)[0]
    Q = Q[idx][:, idx].tocsr(); Q = Q - sp.diags(Q.diagonal())
    Q = (Q - sp.diags(np.asarray(Q.sum(1)).ravel())).tocsr()
    Gk = G[:, idx]
    info = dict(N=len(idx), sizes=sizes, NX=NX, K=K[idx], lab=(Gk[0] == NX).astype(int), Ks=Ks, gy=gy, P=P)
    return Q, Gk, info
