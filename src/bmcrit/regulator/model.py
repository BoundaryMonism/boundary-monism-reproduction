"""The regulator: the minimal subject model's world with a reading atom Y.

Atoms, in order: X (B's strain; index NX = broken), D (disturbance), R (record's counter-push), C (regime: 0 noisy and
slow, 1 clear and fast), S (Sigma's level), I (Sigma's integrity), Y (the reading).

World (the minimal subject model's, unchanged): D is an OU process on a grid (step q_C, relaxation a_C); B's strain relaxes at g
toward d - r with jitter T and breaks on leaving [-L, L]; a broken B is rebuilt at x = 0 at rate rb; C switches at kc
each way. Continuous parts become chain moves by locally consistent upwind rates (Kushner & Dupuis), reflecting at the
grid's edge, exactly as the subject model writes them.

Reading atom Y: at rate ry, Y refreshes to a fresh draw of (x + noise of variance lam * rn_C), rounded to the nearest
point of Y's grid (tails go to the end points). While B is broken the tracked strain is 0 (the subject model's convention), so Y
reads 0 plus noise.

R: while B is intact, R's moves are upwind moves with drift K * y (K = R's gain); it has no other term, so every
dependence of R's rates on the strain runs through Y and R's reading noise is Y's scatter. While B is broken R relaxes
to 0 at rate kr.

Sigma (sig='read', the design): moves jointly with Y's refresh transitions. At a refresh y -> y' with |y' - y| > c,
Sigma's level rises by one (stays at the top level); otherwise Sigma's level falls by one with probability qd (stays at
level 0). Gated by I: with I = 0 a refresh moves Y alone. Sigma's rates have no dependence on C.
I (wear and repair): I = 1 -> 0 at rate delta; I = 0 -> 1 at rate rho while B is intact and |x| <= arest.

Other Sigma rules (arms):
  'oracle' : Y refreshes alone; Sigma moves on its own at rates ry*pu[C] (up) and qd*ry*(1 - pu[C]) (down), gated by
             I, with pu[C] a fixed table (rate-matched to the design). Wear and repair kept.
  'err'    : as 'read', but the rise condition is |y'| > ce (error size: R's estimate of the strain is 0, the setpoint).
  'held'   : Sigma fixed at level `level` with I = 1; no Sigma or I moves (constant setting of R).
  'worn'   : I = 0 permanently (states with I = 1 removed, no repair); Sigma has no moves. With `level` the chain is
             restricted to that frozen level (each level is a closed class).
Options:
  lam      scales Y's scatter (the variance of the noise before rounding) in both regimes: the intervention family.
  hold     R's gain held at this constant regardless of Sigma (L5).
  working  the working law: I held at 1 (states with I = 0 removed, wear and repair removed).
  world    'two' | 'noisy' | 'clear' (C held at one value, switching removed).
  kb       extra break rate of an intact B that depends on nothing (benign world).
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.special import ndtr

ATOMS = ['X', 'D', 'R', 'C', 'S', 'I', 'Y']
PFLOOR = 1e-15
WORLD = dict(h=0.5, hx=0.5, Md=3.0, L=3.0, g=50.0, T=0.005, q=[0.002, 1.0], a=[0.001, 0.5], rn=[20.0, 0.02],
             kc=0.0005, rb=0.002, kr=1.0, delta=0.001, rho=0.05, arest=0.5)
# design knobs (the values used are in design.json; these are placeholders overwritten by it)
KNOBS = dict(hy=1.0, My=3.0, ry=20.0, c=1.5, qd=0.3, Ks=[7.07, 0.01, 0.01], ce=1.5)


def params(over=None):
    import json, os
    P = dict(WORLD); P.update(KNOBS)
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'design.json')
    if os.path.exists(f): P.update(json.load(open(f)))
    P.update(over or {})
    return P


def grids(P):
    gd = np.arange(-P['Md'], P['Md'] + 1e-9, P['h'])
    gx = np.arange(-P['L'], P['L'] + 1e-9, P['hx'])
    gy = np.arange(-P['My'], P['My'] + 1e-9, P['hy'])
    return gd, gx, gy


def sizes_of(P):
    gd, gx, gy = grids(P)
    return [len(gx) + 1, len(gd), len(gd), 2, len(P['Ks']), 2, len(gy)]


def updown(mu, var, h):
    base = var / (2 * h * h)
    return base + np.maximum(mu, 0) / h, base + np.maximum(-mu, 0) / h


def ydist(x, var, gy):
    """P(round(x + N(0, var)) = gy[k]) for each k, rows over x; tails to the end points"""
    x = np.asarray(x, float)[:, None]; var = np.asarray(var, float)[:, None]
    edges = (gy[1:] + gy[:-1]) / 2
    sd = np.sqrt(np.maximum(var, 1e-300))
    cdf = ndtr((edges[None, :] - x) / sd)
    lo = np.concatenate([np.zeros((x.shape[0], 1)), cdf], 1); hi = np.concatenate([cdf, np.ones((x.shape[0], 1))], 1)
    p = np.maximum(hi - lo, 0.0)
    p[p < PFLOOR] = 0.0                      # tails below 1e-15 dropped (they made the clear world's chain unsolvable)
    return p / p.sum(1, keepdims=True)


def build(P=None, world='two', sig='read', lam=1.0, hold=None, working=False, kb=0.0, level=None, pu_table=None):
    P = params(P) if (P is None or 'hy' not in P) else P
    gd, gx, gy = grids(P); sizes = sizes_of(P); NX = len(gx); nS = len(P['Ks']); ny = len(gy)
    G = np.indices(sizes).reshape(7, -1); N = G.shape[1]
    stride = np.array([int(np.prod(sizes[i + 1:])) for i in range(7)])
    ar = np.arange(N)
    brk = G[0] == NX; live = ~brk
    x = np.where(brk, 0.0, gx[np.minimum(G[0], NX - 1)]); d = gd[G[1]]; r = gd[G[2]]
    C = G[3]; s = G[4]; I = G[5]; yv = gy[G[6]]
    Ks = np.array(P['Ks'], float)
    q = np.array(P['q'], float)[C]; a = np.array(P['a'], float)[C]; rn = np.array(P['rn'], float)[C] * lam
    K = Ks[s] if hold is None else np.full(N, float(hold))
    R_, C_, V_ = [], [], []

    def add(rate, tgt):
        m = rate > 0
        R_.append(ar[m]); C_.append(tgt[m]); V_.append(rate[m])

    def step(atom, dd, rate):
        nx = G[atom] + dd; ok = (nx >= 0) & (nx < sizes[atom])
        add(np.where(ok, rate, 0.0), ar + dd * stride[atom])

    # B
    up, dn = updown(P['g'] * ((d - r) - x), 2 * P['T'] * P['g'], P['hx'])
    up = np.where(live, up, 0.0); dn = np.where(live, dn, 0.0)
    top = G[0] == NX - 1; bot = G[0] == 0
    step(0, 1, np.where(top, 0.0, up)); step(0, -1, np.where(bot, 0.0, dn))
    to_broken = ar + (NX - G[0]) * stride[0]
    add(np.where(top, up, 0.0) + np.where(bot, dn, 0.0), to_broken)
    if kb > 0: add(np.where(live, kb, 0.0), to_broken)
    add(np.where(brk, P['rb'], 0.0), ar + (NX // 2 - G[0]) * stride[0])
    # D
    up, dn = updown(-a * d, q, P['h']); step(1, 1, up); step(1, -1, dn)
    # R: drift K*y through the reading only, while intact; relaxes to 0 at kr while broken
    up, dn = updown(K * yv, 0.0, P['h'])
    step(2, 1, np.where(live, up, 0.0)); step(2, -1, np.where(live, dn, 0.0))
    up, dn = updown(-P['kr'] * r, 0.0, P['h'])
    step(2, 1, np.where(brk, up, 0.0)); step(2, -1, np.where(brk, dn, 0.0))
    # C
    if world == 'two':
        step(3, 1, np.where(C == 0, P['kc'], 0.0)); step(3, -1, np.where(C == 1, P['kc'], 0.0))
    # Y refreshes, with Sigma's joint moves
    pY = ydist(x, rn, gy)                    # N x ny
    run = (I == 1) & (sig in ('read', 'err'))
    for k in range(ny):
        rate = P['ry'] * pY[:, k]
        dy = (k - G[6]) * stride[6]
        if sig == 'read': big = np.abs(gy[k] - yv) > P['c']
        elif sig == 'err': big = np.full(N, abs(gy[k]) > P['ce'])
        else: big = np.zeros(N, bool)
        upS = run & big; dnS = run & ~big
        canup = s < nS - 1; candn = s > 0
        # rise
        add(np.where(upS & canup, rate, 0.0), ar + dy + stride[4])
        add(np.where(upS & ~canup & (dy != 0), rate, 0.0), ar + dy)
        # fall at weight qd, stay otherwise
        add(np.where(dnS & candn, P['qd'] * rate, 0.0), ar + dy - stride[4])
        stay = np.where(dnS, np.where(candn, (1 - P['qd']) * rate, rate), np.where(upS, 0.0, rate))
        add(np.where(dy != 0, stay, 0.0), ar + dy)
    # Sigma's own moves (oracle) and I
    rest = (live & (np.abs(x) <= P['arest'])).astype(float)
    if sig == 'oracle':
        pu = np.array(pu_table, float)[C]; on = (I == 1).astype(float)
        step(4, 1, on * P['ry'] * pu); step(4, -1, on * P['qd'] * P['ry'] * (1 - pu))
    if sig in ('read', 'err', 'oracle') and not working:
        step(5, -1, np.where(I == 1, P['delta'], 0.0)); step(5, 1, np.where(I == 0, P['rho'] * rest, 0.0))
    Q = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(N, N))
    Q.sum_duplicates()
    keep = np.ones(N, bool)
    if world == 'noisy': keep &= C == 0
    if world == 'clear': keep &= C == 1
    if sig == 'held': keep &= (I == 1) & (s == level)
    if sig == 'worn':
        keep &= I == 0
        if level is not None: keep &= s == level
    if working: keep &= I == 1
    idx = np.nonzero(keep)[0]
    Q = Q[idx][:, idx].tocsr(); Q = Q - sp.diags(Q.diagonal())
    Q = (Q - sp.diags(np.asarray(Q.sum(1)).ravel())).tocsr()
    Gk = G[:, idx]
    info = dict(N=len(idx), sizes=sizes, NX=NX, K=K[idx], lab=(Gk[0] == NX).astype(int), Ks=Ks, gy=gy, P=P)
    return Q, Gk, info


def stationary(Q, order='MMD_AT_PLUS_A'):
    """pi fixed to 1 at a pivot state (the last; if that leaves a residual, the largest entry of the first attempt);
    the other N-1 balance equations by sparse LU. Residual |Q^T pi|_1 reported."""
    N = Q.shape[0]; A = Q.T.tocsc()

    def solve(k):
        keep = np.ones(N, bool); keep[k] = False; ix = np.nonzero(keep)[0]
        xs = sla.splu(A[ix][:, ix].tocsc(), permc_spec=order).solve(-A[ix][:, [k]].toarray().ravel())
        pi = np.zeros(N); pi[ix] = xs; pi[k] = 1.0; pi = np.maximum(pi, 0); pi /= pi.sum()
        return pi, float(np.abs(Q.T @ pi).sum())
    pi, res = solve(N - 1)
    if res > 1e-8: pi, res = solve(int(np.argmax(pi)))
    if res > 1e-8: raise RuntimeError(f'stationary residual {res:.2e}')
    return pi, res


def marginal(pi, G, atom, n):
    return np.bincount(G[atom], weights=pi, minlength=n)
