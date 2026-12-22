"""The moment and the specious present of the minimal subject model.

Builds the regulator's chain (bmcrit.regulator.model) with the body held intact by intervention (its breaking moves
removed), propagates a set of starting laws with TR-BDF2 (L-stable, second order), and reads from the propagated laws

  m(u)      the expected mismatch between record and world after a one-step displacement of R; the moment is the first
            lag u with m(u) <= m(0)/e
  D_X(u)    total variation over the full state between the laws started one step below and one step above in X
            (X is R, the self-record Sigma, or the disturbance D)
  SP_X      the smallest lag beyond which D_X(u) <= DELTA * D_X(0) at every computed lag; the specious present is the
            larger of SP_R and SP_Sigma
  M_Sigma   the same lag read on Sigma's marginal alone: how long the self-record's level depends on its earlier level
"""
import os, math, time, hashlib
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla

from ..regulator import model as M

DELTA = 0.05
U_MAX = 4000.0
GAINS = [0.01, 0.0316, 0.1, 0.316, 1.0, 3.16, 7.07]
A_X, A_D, A_R, A_C, A_S, A_I, A_Y = range(7)


def world_params(kind, q=None, lam=None, kc=None):
    """kind 'one': one regime (C = 0 kept) with step variance q, relaxation q/2, noise lam.
    kind 'vol': two regimes q = 0.002 and 1.0 (a = q/2), same noise lam, switching kc.
    kind 'design': the design's regimes, switching kc (kc None: the design's)."""
    P = M.params()
    if kind == 'one':
        P.update(q=[q, q], a=[q / 2, q / 2], rn=[lam, lam])
    elif kind == 'vol':
        P.update(q=[0.002, 1.0], a=[0.001, 0.5], rn=[lam, lam], kc=kc)
    elif kind == 'design':
        if kc is not None: P.update(kc=kc)
    else:
        raise ValueError(kind)
    return P


def build(P, kind, sig, hold=None, wear=False):
    world = 'noisy' if kind == 'one' else 'two'          # 'noisy' keeps C = 0, which carries q[0], a[0], rn[0]
    if sig == 'held':
        return M.build(P, world=world, sig='held', level=0, hold=hold)
    return M.build(P, world=world, sig='read', working=not wear)


def s_of(lam, P=None):
    """secant slope of E[y | x] at x = -0.75, 0.75 (the analytic baseline's s(Lambda))"""
    P = P or M.params(); gd, gx, gy = M.grids(P)
    p = M.ydist(np.array([-0.75, 0.75]), np.full(2, float(lam)), gy); Ey = p @ gy
    return float((Ey[1] - Ey[0]) / 1.5)


def stationary(Q, order='MMD_AT_PLUS_A'):
    """model.stationary, with other pinned states tried where it raises. model.stationary pins one state and solves the rest
    by sparse LU; on one stored arm (K = 0.01 in the world q = 1, noise 0.2) that LU breaks down for both states it tries.
    The retry pins state 0, then the middle state, with the same ordering and the same residual test."""
    try:
        return M.stationary(Q, order=order)
    except RuntimeError:
        N = Q.shape[0]; A = Q.T.tocsc()
        for k in (0, N // 2):
            keep = np.ones(N, bool); keep[k] = False; ix = np.nonzero(keep)[0]
            xs = sla.splu(A[ix][:, ix].tocsc(), permc_spec=order).solve(-A[ix][:, [k]].toarray().ravel())
            pi = np.zeros(N); pi[ix] = xs; pi[k] = 1.0; pi = np.maximum(pi, 0); pi /= pi.sum()
            res = float(np.abs(Q.T @ pi).sum())
            if res <= 1e-8:
                print(f'stationary fallback used: N={N}, pin={k}, residual {res:.2e}', flush=True)
                return pi, res
        raise


class Chain:
    """label_held=True (used by every stored run): the body's breaking moves are removed, so a step off the strain grid's end
    is refused (the body held intact by intervention); laws are read under that law from its own stationary law, and no
    history is lost to breaking. label_held=False: the chain killed on breaking, with laws conditioned on survival. In both
    cases the actual law's stationary law gives p_intact and the mean intact dwell T_intact."""
    def __init__(self, P, kind, sig, hold=None, wear=False, label_held=True, stationary_full=True):
        t0 = time.time()
        self.P, self.kind, self.sig = P, kind, sig
        Q, G, inf = build(P, kind, sig, hold=hold, wear=wear)
        lab = inf['lab']; keep = lab == 0
        self.Qk = Q[keep][:, keep].tocsr()
        exit_rate = -np.asarray(self.Qk.sum(1)).ravel()          # rate of breaking from each intact state
        self.G = G[:, keep]; self.K = inf['K'][keep]; self.n = int(keep.sum())
        self.sizes = inf['sizes']; self.Ks = np.array(P['Ks'], float)
        self.label_held = label_held
        if stationary_full or not label_held:
            self.pi_full, self.resid = stationary(Q, order='COLAMD')
            pi = self.pi_full[keep]; self.p_int = float(pi.sum())
            flux = float(pi @ exit_rate); self.T_intact = self.p_int / flux if flux > 0 else math.inf
            self.pi = pi / pi.sum(); self.pi_actual = self.pi
        else:
            self.pi_actual = None
            self.p_int = self.T_intact = self.resid = None
        if label_held:
            self.Qk = (self.Qk + sp.diags(exit_rate)).tocsr()   # breaking moves removed: rows sum to zero
            self.pi, self.resid_held = stationary(self.Qk, order='COLAMD')
        gd, gx, gy = M.grids(P)
        self.d = gd[self.G[A_D]]; self.r = gd[self.G[A_R]]
        # flat index of the full grid -> kept index
        stride = np.array([int(np.prod(self.sizes[i + 1:])) for i in range(7)])
        self.stride = stride
        flat = (self.G * stride[:, None]).sum(0)
        self.lookup = -np.ones(int(np.prod(self.sizes)), np.int64); self.lookup[flat] = np.arange(self.n)
        self.flat = flat
        self.build_sec = time.time() - t0

    def shift(self, v, atom, dd):
        """push the law v through moving `atom` by dd (clamped at the grid's ends; a target outside the chain keeps the state)"""
        g = self.G[atom]; ng = np.clip(g + dd, 0, self.sizes[atom] - 1)
        tgt = self.lookup[self.flat + (ng - g) * self.stride[atom]]
        tgt = np.where(tgt < 0, np.arange(self.n), tgt)
        out = np.zeros(self.n); np.add.at(out, tgt, v)
        return out

    def restrict(self, v, atom, val):
        w = np.where(self.G[atom] == val, v, 0.0); s = w.sum()
        return w / s if s > 0 else None


def tr_bdf2(Qk, V0, h0=1e-3, steps=40, grow=4.0, umax=U_MAX, on_step=None):
    """propagate row vectors V0 (n x m, as columns) under dv/du = v Qk; returns times and calls on_step(t, V)"""
    A = Qk.T.tocsc(); n = A.shape[0]; I = sp.identity(n, format='csc')
    g = 2 - math.sqrt(2); c1 = 1 / (g * (2 - g)); c2 = (1 - g) ** 2 / (g * (2 - g))
    V = V0.copy(); t = 0.0; h = h0; on_step(t, V)
    while t < umax - 1e-12:
        lu = sla.splu((I - (g * h / 2) * A).tocsc(), permc_spec='MMD_AT_PLUS_A')
        Bp = (I + (g * h / 2) * A).tocsr()
        for _ in range(steps):
            Vg = lu.solve(Bp @ V)
            V = lu.solve(c1 * Vg - c2 * V)
            t += h; on_step(t, V)
            if t >= umax - 1e-12: break
        h *= grow
    return V


def tv(a, b): return 0.5 * float(np.abs(a - b).sum())


def first_below(t, y, level):
    """first lag where y <= level (linear interpolation in log y between grid points); None if never"""
    y = np.asarray(y); idx = np.nonzero(y <= level)[0]
    if len(idx) == 0: return None
    i = idx[0]
    if i == 0: return 0.0
    y0, y1 = y[i - 1], y[i]
    if y0 > 0 and y1 > 0:
        f = (math.log(y0) - math.log(level)) / (math.log(y0) - math.log(y1))
    else:
        f = (y0 - level) / (y0 - y1)
    return float(t[i - 1] + f * (t[i] - t[i - 1]))


def last_above(t, y, level):
    """smallest lag beyond which y <= level at every computed lag; None if y > level at the last lag (censored)"""
    y = np.asarray(y); above = np.nonzero(y > level)[0]
    if len(above) == 0: return 0.0
    i = above[-1]
    if i == len(y) - 1: return None
    y0, y1 = y[i], y[i + 1]
    if y0 > 0 and y1 > 0:
        f = (math.log(y0) - math.log(level)) / (math.log(y0) - math.log(y1))
    else:
        f = (y0 - level) / (y0 - y1)
    return float(t[i] + f * (t[i + 1] - t[i]))


def analyse(ch, starts, pairs, h0=1e-3, steps=40, umax=U_MAX, keep_curves=False):
    """starts: dict name -> law (n,); pairs: dict name -> (down, up, kind) with kind 'mis' (mismatch response),
    'tv' (full-state TV) or 'tvS' (TV on Sigma's marginal). Returns per-pair crossing times and curves."""
    names = list(starts); V0 = np.stack([starts[k] for k in names], 1)
    col = {k: i for i, k in enumerate(names)}
    T, surv, mis, tvs = [], [], {}, {}
    f = ch.d - ch.r; nS = ch.sizes[A_S]
    for k in pairs: (mis if pairs[k][2] == 'mis' else tvs)[k] = []

    def on_step(t, V):
        T.append(t); S = V.sum(0); surv.append(S.copy())
        Vc = V / np.where(S > 0, S, 1.0)
        for k, (a, b, kind) in pairs.items():
            va, vb = Vc[:, col[a]], Vc[:, col[b]]
            if kind == 'mis':
                mis[k].append(0.5 * float(va @ f - vb @ f))
            elif kind == 'tv':
                tvs[k].append(tv(va, vb))
            else:
                tvs[k].append(tv(np.bincount(ch.G[A_S], weights=va, minlength=nS), np.bincount(ch.G[A_S], weights=vb, minlength=nS)))
    t0 = time.time()
    tr_bdf2(ch.Qk, V0, h0=h0, steps=steps, umax=umax, on_step=on_step)
    T = np.array(T); surv = np.array(surv)
    res = dict(sec=round(time.time() - t0, 1), n_lags=len(T))
    for k, y in mis.items():
        y = np.array(y); m0 = y[0]
        res[k] = dict(m0=m0, tau=first_below(T, y / m0, math.exp(-1)) if m0 > 0 else None,
                      tau_delta=last_above(T, np.abs(y) / m0, DELTA) if m0 > 0 else None,
                      surv_at_tau=None)
        if res[k]['tau'] is not None:
            j = np.searchsorted(T, res[k]['tau']); a = pairs[k][0]
            res[k]['surv_at_tau'] = float(surv[min(j, len(T) - 1), col[a]])
            j3 = np.searchsorted(T, 3 * res[k]['tau']); res[k]['surv_at_3tau'] = float(surv[min(j3, len(T) - 1), col[a]])
        if keep_curves: res[k]['curve'] = y.tolist()
    for k, y in tvs.items():
        y = np.array(y); d0 = y[0]
        res[k] = dict(D0=d0, sp=last_above(T, y / d0, DELTA) if d0 > 0 else None,
                      efold=first_below(T, y / d0, math.exp(-1)) if d0 > 0 else None)
        if keep_curves: res[k]['curve'] = y.tolist()
    if 'base' in col:
        sb = surv[:, col['base']]
        for U in (1, 10, 100, 1000):
            j = np.searchsorted(T, U); res[f'surv_base_{U}'] = float(sb[min(j, len(T) - 1)])
        res['surv_base_curve'] = dict(T=T[::4].tolist(), S=sb[::4].tolist())   # for C1's survival condition at 3 tau_an
    if keep_curves: res['T'] = T.tolist()
    return res


def code_hash():
    me = os.path.abspath(__file__); h = hashlib.sha256(open(me, 'rb').read()).hexdigest()
    mf = M.__file__; hm = hashlib.sha256(open(mf, 'rb').read()).hexdigest()
    return dict(mom=h, model=hm)
