"""Settling of a killed projected chain, measured without its spectrum. K is the dense killed generator on one label
value A_a of the region's projected chain, pi the region's marginal on A_a, t_a = 1/(l2 - l1) its relaxation time.

Measures, all in units of t_a:
  E1  norm settling: the last time the norm of exp(t (K + l1)) minus its limit, in L2(pi), exceeds 1/e. Exactly 1 on a
      reversible chain.
  E2  worst state: the last time the conditioned law from some state is more than delta from the quasi-stationary law
      in total variation (delta = 0.05, 0.01, 0.2), against the same time on the additive symmetrization of K, the
      reversible chain with the same stationary law and the same killing on average.
  E3  restricted start: the last time the law from pi restricted to A_a is more than 1/e of its initial distance from
      the quasi-stationary law, against the same symmetrization."""
import math
import numpy as np, scipy.linalg as la

DELTAS = (0.05, 0.01, 0.2)
GRID_A4 = [.25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8]
BIG = 3000


def spectrum(K):
    ev = np.sort(-la.eigvals(K).real)
    return float(ev[0]), float(ev[1])


def symmetrized(K, pi):
    """additive symmetrization in L2(pi): (K + K*)/2, K*_ij = pi_j K_ji / pi_i"""
    return 0.5 * (K + (K.T * pi[None, :]) / pi[:, None])


def last_above(ts, y, thr):
    """last time y > thr, interpolated linearly in ln y; 0 if never above"""
    ab = np.nonzero(y > thr)[0]
    if not len(ab): return 0.0
    i = ab[-1]
    if i == len(ts) - 1: return math.inf
    a, b = math.log(y[i]), math.log(max(y[i + 1], 1e-300)); f = (a - math.log(thr)) / (a - b)
    return float(ts[i] + f * (ts[i + 1] - ts[i]))


def qs(K, pi, l1):
    """quasi-stationary law nu and right vector h (nu h = 1) by inverse iteration; conj by sqrt(pi)"""
    n = len(pi); d = np.sqrt(pi); S = d[:, None] * K / d[None, :]
    lu = la.lu_factor(S + (l1 * (1 - 1e-9)) * np.eye(n)); r = d.copy(); l = d.copy()
    for _ in range(6):
        r = la.lu_solve(lu, r); r /= np.linalg.norm(r); l = la.lu_solve(lu, l, trans=1); l /= np.linalg.norm(l)
    r = np.abs(r); l = np.abs(l); l /= l @ r
    return S, r, l


def norm2(A):
    v = np.random.default_rng(0).standard_normal(A.shape[1]); s = 0.0
    if min(A.shape) <= 400: return float(la.svdvals(A)[0])
    for _ in range(300):
        w = A.T @ (A @ v); s2 = np.linalg.norm(w)
        if s2 == 0: return 0.0
        v = w / s2
        if abs(math.sqrt(s2) - s) < 1e-7 * math.sqrt(s2): return math.sqrt(s2)
        s = math.sqrt(s2)
    return s


def curves(K, pi, l1, ta, ppo=8, lo=-9, hi=6, worst=True):
    """on t = ta 2^(lo..hi): N(t), worst-state TV, TV from pi restricted. Stops when all are below 5e-3."""
    n = len(pi); S, r, l = qs(K, pi, l1); d = np.sqrt(pi)
    nu = l * d; nu /= nu.sum(); Pj = np.outer(r, l); mu = pi / pi.sum(); Ssh = S + l1 * np.eye(n)
    E = [la.expm(Ssh * (ta * 2.0 ** (lo + j / ppo))) for j in range(ppo)]
    ts, N, W, R = [], [], [], []
    def rec(t, X):
        ts.append(t); N.append(norm2(X - Pj))
        cond = np.maximum(X / d[:, None] * d[None, :], 0)
        if worst:
            Z = cond / cond.sum(1, keepdims=True); W.append(float(0.5 * np.abs(Z - nu).sum(1).max()))
        else: W.append(float('nan'))
        p = mu @ cond; p /= p.sum(); R.append(float(0.5 * np.abs(p - nu).sum()))
    done = False
    for o in range(hi - lo):
        for j in range(ppo):
            rec(ta * 2.0 ** (lo + o + j / ppo), E[j])
        if N[-1] < 5e-3 and (not worst or W[-1] < 5e-3) and R[-1] < 5e-3 * max(1e-300, 1): break
        E = [X @ X for X in E]
    return dict(t=np.array(ts), N=np.array(N), W=np.array(W), R=np.array(R), R0=float(0.5 * np.abs(mu - nu).sum()), W0=float(1 - nu.min()))


def coarse(K, pi, l1, ta, ppo=None):
    """curves() for large chains: the grid ta x GRID_A4, by products of one exponential"""
    n = len(pi); X, r, l = qs(K, pi, l1); d = np.sqrt(pi); nu = l * d; nu /= nu.sum(); Pj = np.outer(r, l); mu = pi / pi.sum()
    X = X + l1 * np.eye(n); E = la.expm(X * ta / 4); del X; E2 = E @ E; E4 = E2 @ E2; cur = E; at = .25; ts, N, W, R = [], [], [], []
    for g in GRID_A4:
        while at < g - 1e-9:
            st = 1 if g - at >= 1 - 1e-9 else .5 if g - at >= .5 - 1e-9 else .25; cur = cur @ {1: E4, .5: E2, .25: E}[st]; at += st
        ts.append(g * ta); N.append(norm2(cur - Pj)); c = np.maximum(cur / d[:, None] * d[None, :], 0); p = mu @ c; p /= p.sum(); R.append(.5 * np.abs(p - nu).sum())
        c /= c.sum(1, keepdims=True); W.append(.5 * np.abs(c - nu).sum(1).max())
    return dict(t=np.array(ts), N=np.array(N), W=np.array(W), R=np.array(R), R0=float(.5 * np.abs(mu - nu).sum()), W0=0.0)


def times(c, ta, l1):
    t = c['t']; o = dict(T1=last_above(t, c['N'], math.exp(-1)), G=float(max(1.0, (c['N'] * np.exp(t / ta)).max() if len(t) else 1.0)))
    for dl in DELTAS: o['T2_%g' % dl] = last_above(t, c['W'], dl)
    o['T3'] = last_above(t, c['R'], c['R0'] / math.e) if c['R0'] > 1e-10 else None
    o['T3abs'] = last_above(t, c['R'], 0.05); o['R0'] = c['R0']
    return o


def kappa2(K, pi):
    d = np.sqrt(pi); S = d[:, None] * K / d[None, :]
    w, VL, VR = la.eig(S, left=True, right=True); j = np.argsort(-w.real)[1]
    return float(1 / max(abs(np.vdot(VL[:, j], VR[:, j])), 1e-300)), float(abs(w[j].imag))


def measure(K, pi, ppo=8, curves=curves, spectrum=spectrum, kappa2=kappa2):
    n = len(pi)
    if n == 1: return dict(n=1, ta=0.0, F=1.0, defect=0.0)
    F_ = pi[:, None] * K; off = ~np.eye(n, dtype=bool)
    defect = float(np.abs(F_ - F_.T).max() / F_[off].max())
    l1, l2 = spectrum(K); ta = 1 / (l2 - l1); k2, im = kappa2(K, pi)
    c = curves(K, pi, l1, ta, ppo); a = times(c, ta, l1)
    Ks = symmetrized(K, pi); s1, s2 = spectrum(Ks); ts_ = 1 / (s2 - s1)
    cs = curves(Ks, pi, s1, ts_, ppo) if defect > 1e-10 else c
    b = times(cs, ts_, s1) if defect > 1e-10 else a
    def ex(k):
        if a[k] is None: return 1.0
        if b[k] == 0: return 1.0 if a[k] == 0 else math.inf
        return (a[k] / ta) / (b[k] / ts_)
    E = dict(E1=a['T1'] / ta, E3=ex('T3'), **{'E2_%g' % dl: ex('T2_%g' % dl) for dl in DELTAS})
    out = dict(n=n, l1=l1, l2=l2, im2=im, ta=ta, ta_sym=ts_, defect=defect, G=a['G'], kappa2=k2, raw=a, raw_sym=b, E=E,
               F=float(max([1.0] + list(E.values()))), pi_min=float((pi / pi.sum()).min()))
    return out


def region_measure(M, piS, labS, drop=0.0, ppo=8):
    """M: projected off-diagonal rates (dense); returns per-value measures, t0, t0', t0raw"""
    res = []; big = max((labS == a).sum() for a in (0, 1)) > BIG
    for a in (0, 1):
        A = np.nonzero(labS == a)[0]; out = M[A].sum(1) - M[A, A]
        K = M[np.ix_(A, A)].copy(); np.fill_diagonal(K, 0); np.fill_diagonal(K, -out); p = piS[A].copy()
        full = None; k = p > drop * p.sum()
        if not k.all():
            full = spectrum(K); ex = K[np.ix_(k, ~k)].sum(1); K = K[np.ix_(k, k)].copy(); K[np.diag_indices(len(K))] += ex; p = p[k]
        r = measure(K, p, ppo, curves=coarse if big else curves); r['a'] = a; r['dropped'] = int((~k).sum())
        if full: r['ta_engine'] = 1 / (full[1] - full[0]); r['drop_rel'] = abs(r['ta'] / r['ta_engine'] - 1)
        res.append(r)
    t0 = max(r['ta'] for r in res)
    raw = max(r['raw']['T2_0.05'] if r['n'] > 1 else 0.0 for r in res)
    return dict(t0=t0, t0c=max(r['ta'] * r['F'] for r in res), t0raw=raw, values=res)
