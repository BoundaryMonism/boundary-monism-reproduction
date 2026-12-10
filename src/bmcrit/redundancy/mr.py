"""redund: the minimal redundancy model. A body strained by a wandering disturbance, held by one or two integral
controllers that read the strain directly. No regime, no reading atom, no self-record, no integrity atom.

Atoms, in order: X (strain; index NX = broken), D (disturbance), U1, U2 (controller states). With one controller U2
has a single value and is inert.

World (the regulator's body: the B, D and R lines of its model.py, with R reading the strain directly):
  X: intact strain relaxes at g toward d - p with jitter T (p = the push on the body), breaks on leaving [-L, L];
     broken B is rebuilt at x = 0 at rate rb.
  D: OU on a grid, step q, relaxation a.
  U_i (rule 'int', pure integral): while B is intact, upwind drift K_i * x; while broken, relaxes to 0 at kr.
  U_i (rule 'leak', leaky integral): while intact, drift K_i * x - kap * u_i; while broken as above.
  Push p: 'sum'  p = u1 + u2;  'one'  p = u1 (U2 reads and moves but acts on nothing: the decoupled duplicate).
Continuous parts become chain moves by upwind rates (model.updown), reflecting at grid edges, as in the regulator.
"""
import numpy as np, scipy.sparse as sp

ATOMS = ['X', 'D', 'U1', 'U2']
BASE = dict(g=50.0, T=0.005, L=3.0, hx=0.75, Md=3.0, h=0.75, Mu=3.0, hu=0.75, q=1.0, a=0.5, rb=0.002, kr=1.0,
            K=0.5, kap=0.0)


def updown(mu, var, h):
    base = var / (2 * h * h)
    return base + np.maximum(mu, 0) / h, base + np.maximum(-mu, 0) / h


def build(P=None, n_ctrl=2, K1=None, K2=None, rule='int', push='sum'):
    P = dict(BASE, **(P or {}))
    gx = np.arange(-P['L'], P['L'] + 1e-9, P['hx']); gd = np.arange(-P['Md'], P['Md'] + 1e-9, P['h'])
    gu = np.arange(-P['Mu'], P['Mu'] + 1e-9, P['hu'])
    NX = len(gx); n2 = len(gu) if n_ctrl == 2 else 1
    sizes = [NX + 1, len(gd), len(gu), n2]
    G = np.indices(sizes).reshape(4, -1); N = G.shape[1]
    stride = np.array([int(np.prod(sizes[i + 1:])) for i in range(4)]); ar = np.arange(N)
    brk = G[0] == NX; live = ~brk
    x = np.where(brk, 0.0, gx[np.minimum(G[0], NX - 1)]); d = gd[G[1]]
    u1 = gu[G[2]]; u2 = gu[G[3]] if n_ctrl == 2 else np.zeros(N)
    K1 = P['K'] if K1 is None else K1; K2 = P['K'] if K2 is None else K2
    p = u1 + u2 if (n_ctrl == 2 and push == 'sum') else u1
    R_, C_, V_ = [], [], []

    def add(rate, tgt):
        m = rate > 0; R_.append(ar[m]); C_.append(tgt[m]); V_.append(rate[m])

    def step(atom, dd, rate):
        nx = G[atom] + dd; ok = (nx >= 0) & (nx < sizes[atom]); add(np.where(ok, rate, 0.0), ar + dd * stride[atom])
    # X
    up, dn = updown(P['g'] * ((d - p) - x), 2 * P['T'] * P['g'], P['hx'])
    up = np.where(live, up, 0.0); dn = np.where(live, dn, 0.0)
    top = G[0] == NX - 1; bot = G[0] == 0
    step(0, 1, np.where(top, 0.0, up)); step(0, -1, np.where(bot, 0.0, dn))
    add(np.where(top, up, 0.0) + np.where(bot, dn, 0.0), ar + (NX - G[0]) * stride[0])
    add(np.where(brk, P['rb'], 0.0), ar + (NX // 2 - G[0]) * stride[0])
    # D
    up, dn = updown(-P['a'] * d, P['q'], P['h']); step(1, 1, up); step(1, -1, dn)
    # controllers
    for atom, uu, Ki, on in ((2, u1, K1, True), (3, u2, K2, n_ctrl == 2)):
        if not on: continue
        drift = Ki * x - (P['kap'] * uu if rule == 'leak' else 0.0)
        up, dn = updown(drift, 0.0, P['hu'])
        step(atom, 1, np.where(live, up, 0.0)); step(atom, -1, np.where(live, dn, 0.0))
        up, dn = updown(-P['kr'] * uu, 0.0, P['hu'])
        step(atom, 1, np.where(brk, up, 0.0)); step(atom, -1, np.where(brk, dn, 0.0))
    Q = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(N, N))
    Q.sum_duplicates(); Q = Q - sp.diags(Q.diagonal())
    Q = (Q - sp.diags(np.asarray(Q.sum(1)).ravel())).tocsr()
    lab = (G[0] == NX).astype(int)
    return Q, G, dict(N=N, sizes=sizes, NX=NX, lab=lab, P=P, p=p)
