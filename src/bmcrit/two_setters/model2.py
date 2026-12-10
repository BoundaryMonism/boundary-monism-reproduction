"""The regulator with a second self-record S2 that sets the same gain.

Atoms, in order: X, D, R, C, S (Sigma1's level), I (integrity, shared gate), Y (the reading), S2 (Sigma2's level).
World, label, grids, Y, R, I and Sigma1's rule are the regulator's (regulator/model.py and design.json, unchanged).

Both self-records read R's prediction errors, which are the readings y (R's set point is 0), and move only jointly with
Y's refreshes, and only while I = 1 (the shared gate; I is the regulator's integrity, unchanged). At a refresh y -> y' each
setter steps independently of the other:
  'read' (the regulator's rule): rise one level if |y' - y| > c (stay at the top), else fall one level with
          probability qd (stay at 0).
  'err'  (error-size rule): rise one level if |y'| > ce, else fall with probability qd.
  'blind' (null, S2 only): S2 does not move at refreshes; it moves on its own at constant rates ry*pb (up) and
          qd*ry*(1 - pb) (down), gated by I, with no dependence on Y or C.
Gain. Each setter has a two-valued schedule u_i(level) in {0, 1} (1 = eager). With two setters the contributions add in
log-gain, each over half of the regulator's log-range:
      ln K = ln Klo + w (u1(s1) + u2(s2)),   w = ln(Khi / Klo) / 2,  Klo = 0.01, Khi = 7.07,
so K is 7.07 when both are eager, 0.01 when both are cautious, and sqrt(7.07 * 0.01) = 0.266 when they disagree.
With no S2 (sig2=None) the chain is the regulator's: S2 has one level and K = Ks[s1] exactly.
Options:
  lam    multiplies the variance of Y's draws (the intervention family), as in the regulator.
  hold   R's gain held at this constant (composite L5).
  holdc  (i, u): candidate i's contribution held at u in {0, 1}, the other setter running (per-candidate L5).
  working  I held at 1 (states with I = 0 removed, wear and repair removed).
"""
import numpy as np, scipy.sparse as sp
from ..regulator import model as M

ATOMS = ['X', 'D', 'R', 'C', 'S', 'I', 'Y', 'S2']
KLO, KHI = 0.01, 7.07
U_REG = [1, 0, 0]          # the regulator's schedule: level 0 eager, levels 1 and 2 cautious (the regulator's 7.07, 0.01, 0.01)
U_REV = [0, 1, 1]          # reversed: the higher levels eager


def gain_table(sig2, u1, u2, Ks, hold=None, holdc=None):
    """K as a 3 x n2 table over (s1, s2)."""
    if hold is not None:
        return np.full((len(Ks), 1 if sig2 is None else 3), float(hold))
    if sig2 is None:
        Kt = np.array(Ks, float)[:, None]
        if holdc is not None:   # single setter: holding its contribution is holding the gain at its end
            Kt = np.full_like(Kt, KHI if holdc[1] == 1 else KLO)
        return Kt
    w = np.log(KHI / KLO) / 2
    a = np.array(u1, float); b = np.array(u2, float)
    if holdc is not None:
        i, u = holdc
        if i == 1: a = np.full(3, float(u))
        else: b = np.full(3, float(u))
    return KLO * np.exp(w * (a[:, None] + b[None, :]))


def build(P=None, world='two', sig1='read', sig2=None, u1=U_REG, u2=U_REG, lam=1.0, hold=None, holdc=None,
          working=False, pb=None):
    P = M.params(P) if (P is None or 'hy' not in P) else P
    gd, gx, gy = M.grids(P); NX = len(gx); nS = 3; ny = len(gy); n2 = 1 if sig2 is None else 3
    sizes = M.sizes_of(P) + [n2]
    assert sizes[4] == 3
    G = np.indices(sizes).reshape(8, -1); N = G.shape[1]
    stride = np.array([int(np.prod(sizes[i + 1:])) for i in range(8)])
    ar = np.arange(N)
    brk = G[0] == NX; live = ~brk
    x = np.where(brk, 0.0, gx[np.minimum(G[0], NX - 1)]); d = gd[G[1]]; r = gd[G[2]]
    C = G[3]; s = G[4]; I = G[5]; yv = gy[G[6]]; s2 = G[7]
    q = np.array(P['q'], float)[C]; a = np.array(P['a'], float)[C]; rn = np.array(P['rn'], float)[C] * lam
    Kt = gain_table(sig2, u1, u2, P['Ks'], hold, holdc); K = Kt[s, s2]
    R_, C_, V_ = [], [], []

    def add(rate, tgt):
        m = rate > 0
        R_.append(ar[m]); C_.append(tgt[m]); V_.append(rate[m])

    def step(atom, dd, rate):
        nx = G[atom] + dd; ok = (nx >= 0) & (nx < sizes[atom])
        add(np.where(ok, rate, 0.0), ar + dd * stride[atom])

    # B, D, R, C: the regulator's model.py, line for line
    up, dn = M.updown(P['g'] * ((d - r) - x), 2 * P['T'] * P['g'], P['hx'])
    up = np.where(live, up, 0.0); dn = np.where(live, dn, 0.0)
    top = G[0] == NX - 1; bot = G[0] == 0
    step(0, 1, np.where(top, 0.0, up)); step(0, -1, np.where(bot, 0.0, dn))
    to_broken = ar + (NX - G[0]) * stride[0]
    add(np.where(top, up, 0.0) + np.where(bot, dn, 0.0), to_broken)
    add(np.where(brk, P['rb'], 0.0), ar + (NX // 2 - G[0]) * stride[0])
    up, dn = M.updown(-a * d, q, P['h']); step(1, 1, up); step(1, -1, dn)
    up, dn = M.updown(K * yv, 0.0, P['h'])
    step(2, 1, np.where(live, up, 0.0)); step(2, -1, np.where(live, dn, 0.0))
    up, dn = M.updown(-P['kr'] * r, 0.0, P['h'])
    step(2, 1, np.where(brk, up, 0.0)); step(2, -1, np.where(brk, dn, 0.0))
    if world == 'two':
        step(3, 1, np.where(C == 0, P['kc'], 0.0)); step(3, -1, np.where(C == 1, P['kc'], 0.0))
    # Y refreshes with both setters' joint moves (independent steps given y, y')
    pY = M.ydist(x, rn, gy)
    gate = I == 1

    def outcomes(rule, lev, k):
        """probabilities of -1, 0, +1 for one setter at a refresh to gy[k]"""
        if rule in ('read', 'err'):
            big = (np.abs(gy[k] - yv) > P['c']) if rule == 'read' else np.full(N, abs(gy[k]) > P['ce'])
            big = big & gate; small = (~big) & gate
            canup = lev < 2; candn = lev > 0
            pup = (big & canup).astype(float)
            pdn = np.where(small & candn, P['qd'], 0.0)
            return pdn, 1.0 - pup - pdn, pup
        z = np.zeros(N); return z, np.ones(N), z

    for k in range(ny):
        rate = P['ry'] * pY[:, k]
        dy = (k - G[6]) * stride[6]
        o1 = outcomes(sig1, s, k); o2 = outcomes(sig2, s2, k)
        for i1, d1 in enumerate((-1, 0, 1)):
            for i2, d2 in enumerate((-1, 0, 1)):
                pr = o1[i1] * o2[i2]
                if d1 == 0 and d2 == 0:
                    add(np.where(dy != 0, rate * pr, 0.0), ar + dy)
                else:
                    add(rate * pr, ar + dy + d1 * stride[4] + d2 * stride[7])
    if sig2 == 'blind':
        on = gate.astype(float)
        step(7, 1, on * P['ry'] * pb); step(7, -1, on * P['qd'] * P['ry'] * (1 - pb))
    rest = (live & (np.abs(x) <= P['arest'])).astype(float)
    if not working:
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
    info = dict(N=len(idx), sizes=sizes, NX=NX, K=K[idx], lab=(Gk[0] == NX).astype(int), Kt=Kt, gy=gy, P=P)
    return Q, Gk, info
