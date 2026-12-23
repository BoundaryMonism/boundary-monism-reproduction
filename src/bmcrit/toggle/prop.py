"""Leak curves leak_p(t) = s_p exp(tG) na_p for a law given as blocks [(G, starts, notA), ...] whose leaks add up,
on a log grid in t from t_lo to t_hi. Two independent propagators:

  small blocks (n <= DENSE_MAX), as textbook/engine.py grid_leaks, unchanged:
    P1 dense Pade expm at 32 base times per octave, then exact squaring;
    P2 positivity-preserving uniformization at 24 base times per octave (offset grid), then squaring.
  large blocks (n > DENSE_MAX; dense expm of a 26,244-state generator does not fit in memory, see AMENDMENTS.md):
    P1 rational Krylov: a basis of span{1, na, (I - g_k G)^-1 ...}, orthonormal in the inner product weighted by
       the law's stationary law, with poles g_k two per decade over the time range (cycled until the leaks change by
       less than 1e-9 in ln), Galerkin projection H = V^T W G V, leak(t) = (V^T s)^T exp(tH) (V^T W na), at 32 points
       per octave;
    P2 Talbot contour quadrature of the inverse Laplace transform (talbot.py, unchanged, 24
       nodes, 12 complex sparse LU solves per time), at 4 points per octave on an offset grid.
Each curve is then splined as tb.Curve (ln leak in ln t)."""
import math, time
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from .compat import tb, talbot

DENSE_MAX = 1000
LMIN = 1e-13          # leaks below this are dropped from the spline (absolute noise floor of the large-block methods)
M1_DENSE, M2_DENSE = 32, 24
M1_RK, M2_TAL = 32, 4
TAL_N = 24


def grid(t_lo, t_hi, m, offset=0.0):
    k = int(math.ceil(math.log2(t_hi / t_lo) * m)) + 1
    return t_lo * 2 ** ((np.arange(k) + offset) / m)


# ------------------------------------------------------------------ dense (small blocks): tb.grid_leaks
def dense_leaks(blocks, method, t_lo, t_hi):
    m = M1_DENSE if method == 'pade' else M2_DENSE
    off = 0.0 if method == 'pade' else 0.5
    old = tb.TMAX
    tb.TMAX = t_hi
    try:
        dblocks = [(G.toarray() if sp.issparse(G) else G, s, n) for G, s, n in blocks]
        ts, L = tb.grid_leaks(dblocks, 'pade' if method == 'pade' else 'unif', m, t_lo * 2 ** (off / m))
    finally:
        tb.TMAX = old
    return ts, L


# ------------------------------------------------------------------ rational Krylov (P1, large blocks)
class RK:
    """Rational Krylov in the inner product weighted by the law's own stationary law (floored at 1e-30 of its
    maximum), in which a Markov generator's numerical range lies in the closed left half-plane, so the projected
    exponential is stable; the constant vector is in the basis, so the projected law keeps the stationary limit."""
    def __init__(self, G, t_lo, t_hi, wgt):
        self.G = sp.csc_matrix(G); n = G.shape[0]
        d0, d1 = math.floor(math.log10(t_lo)), math.ceil(math.log10(t_hi))
        self.poles = [10 ** (k / 2) for k in range(2 * d0, 2 * d1 + 1)]
        I = sp.identity(n, format='csc')
        self.lus = [spl.splu((I - g * self.G).tocsc(), permc_spec='COLAMD') for g in self.poles]
        self.n = n
        self.w = np.maximum(wgt, 1e-30 * wgt.max())

    def ip(self, x, y):
        return (self.w * x) @ y

    def basis(self, x0, cycles):
        V = [np.ones(self.n) / math.sqrt(self.w.sum())]
        x = x0 - V[0] * self.ip(V[0], x0)
        V.append(x / math.sqrt(self.ip(x, x)))
        for c in range(cycles):
            for lu in self.lus:
                y = lu.solve(V[-1])
                Vm = np.array(V)
                for _ in range(2):
                    y = y - Vm.T @ (Vm @ (self.w * y))
                nr = math.sqrt(max(self.ip(y, y), 0.0))
                if nr < 1e-13: continue
                V.append(y / nr)
        return np.array(V)

    def project_leaks(self, V, s, x0, ts):
        GV = np.array([self.G @ v for v in V])
        H = (V * self.w) @ GV.T
        b = (V * self.w) @ x0; c = V @ s
        lam, X = la.eig(H)
        Xi = la.inv(X)
        cond = np.linalg.cond(X)
        a = (c @ X) * (Xi @ b)
        L = np.array([float((a * np.exp(lam * t)).sum().real) for t in ts])
        return L, float(lam.real.max()), float(cond)

    def leaks(self, sts, nas, ts, tol=1e-9, max_cycles=8):
        out = np.zeros((len(sts), len(ts))); info = []
        for p, (s, x0) in enumerate(zip(sts, nas)):
            prev = None; cyc = 1; ch = float('nan')
            while True:
                V = self.basis(x0, cyc)
                L, lmax, cond = self.project_leaks(V, s, x0, ts)
                if prev is not None:
                    ok = (L > LMIN) | (prev > LMIN)
                    ch = float(np.abs(np.log(np.maximum(L[ok], 1e-300)) - np.log(np.maximum(prev[ok], 1e-300))).max()) if ok.any() else 0.0
                    if ch < tol or cyc >= max_cycles:
                        break
                prev = L; cyc += 1
            info.append(dict(dim=len(V), cycles=cyc, last_change=ch, max_re_lambda=lmax, cond_X=cond))
            out[p] = L
        return out, info


def rk_leaks(blocks, t_lo, t_hi):
    ts = grid(t_lo, t_hi, M1_RK)
    L = np.zeros((len(blocks[0][1]), len(ts))); info = []
    for G, sts, nas in blocks:
        if G.shape[0] <= DENSE_MAX:
            # a small block inside a large law: dense Pade at exactly these times
            Gd = G.toarray() if sp.issparse(G) else G
            for j, t in enumerate(ts):
                E = la.expm(Gd * t)
                for p in range(len(sts)): L[p, j] += float(sts[p] @ E @ nas[p])
            continue
        from . import laws as engine
        rk = RK(G, t_lo, t_hi, engine.stationary_any(sp.csr_matrix(G)))
        Lb, inf = rk.leaks(sts, nas, ts)
        L += Lb; info.extend(inf)
    return ts, L, info


def talbot_leaks(blocks, t_lo, t_hi):
    ts = grid(t_lo, t_hi, M2_TAL, offset=0.5)
    L = np.zeros((len(blocks[0][1]), len(ts)))
    for G, sts, nas in blocks:
        Gs = sp.csc_matrix(G)
        if G.shape[0] <= DENSE_MAX:
            Gd = Gs.toarray()
            for j, t in enumerate(ts):
                E = tb.unif_expm(Gd, t)
                for p in range(len(sts)): L[p, j] += float(sts[p] @ E @ nas[p])
            continue
        for j, t in enumerate(ts):
            L[:, j] += talbot.talbot_leaks(Gs, sts, nas, t, TAL_N)
    return ts, L


def law_curves(blocks, t_lo, t_hi, p2=True):
    """Returns dict(P1=(ts, L), P2=(ts, L) or None, info). Large if any block exceeds DENSE_MAX."""
    big = max(b[0].shape[0] for b in blocks) > DENSE_MAX
    t0 = time.time()
    if not big:
        r1 = dense_leaks(blocks, 'pade', t_lo, t_hi); info = []
        r2 = dense_leaks(blocks, 'unif', t_lo, t_hi) if p2 else None
    else:
        ts, L, info = rk_leaks(blocks, t_lo, t_hi); r1 = (ts, L)
        r2 = talbot_leaks(blocks, t_lo, t_hi) if p2 else None
    clean = lambda r: None if r is None else (r[0], np.where(r[1] < LMIN, 0.0, r[1]))
    return dict(P1=clean(r1), P2=clean(r2), info=info, big=big, sec=time.time() - t0, t_lo=t_lo, t_hi=t_hi)
