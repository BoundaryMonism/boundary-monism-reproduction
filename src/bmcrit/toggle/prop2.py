"""Propagators for the toggle rerun .

A law is given as blocks [(G, [s_0, s_1], [na_0, na_1]), ...] whose leaks add up: leak_a(t) = sum over blocks of
s_a exp(tG) na_a, with G a conservative generator (rows sum to 0, off-diagonal >= 0), s_a a start law, na_a the
indicator of leaving A_a. The blocks are stacked into one block-diagonal sparse generator.

PA  Rational time stepping with an estimated a-posteriori error bound. The column vectors u_a(t) = exp(tG) na_a are advanced by u <- R(hG) u, with R
    the (K-1, K) subdiagonal Pade approximant of e^z (the stability function of K-stage Radau IIA: order 2K-1,
    |R| <= 1 on the closed left half-plane, R(z) -> 0 as z -> -inf), applied by partial fractions over its poles
    (computed in 50-digit arithmetic), one sparse LU per real pole or conjugate pair per step size. The time axis is
    cut into [0, T0] and octaves [T, 2T]; each is crossed in M equal steps, M chosen per octave by the error control
    below. Between step ends the approximation is u~(t_k + tau) = R(tau G) u_k, whose residual is
        r(tau) = G u~ - du~/dtau = G (R - R')(tau G) u_k.
    Since exp(sG) is a stochastic matrix (||exp(sG)||_inf = 1), the error e = u - u~ obeys
        ||e(t)||_inf <= sum over steps before t of int_0^h ||r(tau)||_inf dtau,
    and |leak_a - s_a u~_a| <= ||e_a||_inf =: beta_a(t). The integral over each step is taken as
    h * max(||r(h/2)||_inf, ||r(h)||_inf) (r grows like tau^(2K-1) for every mode with |h lambda| <= 1; a stiff
    mode's residual peaks inside the step, which the h/2 node samples). beta is thus an a-posteriori bound evaluated
    by a two-node rule (btr). The floating-point error of the linear solves is bounded separately from their residuals
    (bfp, see StepOp); that worst-case bound is loose (about 400 times the observed error on the analytic chain), and
    the error common to every propagator, the rounding of the generator's diagonal (a drift of order u * max rate * t),
    is estimated in the evaluation, not bounded. Error control: an octave whose truncation increment exceeds the
    larger of TOL_OCT and its floating-point increment is redone with 2M steps; the next octave uses 3M/4 steps (at
    least M_MIN) when the truncation increment was below 1/100 of that.
PB  Talbot contour quadrature of the inverse Laplace transform, talbot.py unchanged (Weideman's
    optimized contour, TAL_N nodes, complex sparse LU solves of (zI - G)), on the stacked generator, at the spans
    asked for. Independent of PA: no time stepping, no rational approximant of e^z, a different contour per span.
"""
import math, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

K_PADE = 5
M_START, M_MIN, M_MAX = 12, 8, 192
TOL_OCT = 1e-13
LU_SPEC = 'COLAMD'
TAL_N = 24


# ------------------------------------------------------------------------------------------------ law assembly
def stack(blocks):
    Gs = [sp.csr_matrix(G) for G, _, _ in blocks]
    G = sp.block_diag(Gs, format='csr') if len(Gs) > 1 else Gs[0]
    na = len(blocks[0][1])
    S = np.stack([np.concatenate([np.asarray(b[1][a], float) for b in blocks]) for a in range(na)])
    U = np.stack([np.concatenate([np.asarray(b[2][a], float) for b in blocks]) for a in range(na)], 1)
    return G, S, U


def max_rate(G):
    return float(max(np.abs(G.diagonal()).max(), 1e-300))


# ------------------------------------------------------------------------------------------------ Pade
_PADE = {}


def pade_sub(K):
    """Poles p_j and residues r_j of the (K-1, K) Pade approximant of e^z, R(z) = sum_j r_j / (z - p_j)."""
    if K in _PADE: return _PADE[K]
    import mpmath as mp
    mp.mp.dps = 50
    f = mp.factorial
    num = [f(2 * K - 1 - j) * f(K - 1) / (f(2 * K - 1) * f(j) * f(K - 1 - j)) for j in range(K)]
    den = [f(2 * K - 1 - j) * f(K) / (f(2 * K - 1) * f(j) * f(K - j)) * (-1) ** j for j in range(K + 1)]
    P = lambda z: mp.fsum(c * z ** j for j, c in enumerate(num))
    dQ = lambda z: mp.fsum(j * c * z ** (j - 1) for j, c in enumerate(den) if j)
    roots = mp.polyroots(den, maxsteps=200, extraprec=200, asc=True)
    p = np.array([complex(z) for z in roots]); r = np.array([complex(P(z) / dQ(z)) for z in roots])
    _PADE[K] = (p, r)
    return p, r


class StepOp:
    """One step size h. apply(U) returns R(hG) U, the residual norm ||r(h)||_inf of u~(tau) = R(tau G) u at tau = h,
    and a bound on the floating-point error of the step from the linear solves.
    With X_j = (hG - p_j)^-1 u and Z_j = (hG - p_j)^-1 X_j:  R(hG) u = sum r_j X_j,  R'(hG) u = -sum r_j Z_j, and
    G X_j = (u + p_j X_j)/h, G Z_j = (X_j + p_j Z_j)/h, so r(h) = G (R - R')(hG) u = (1/h) sum r_j (u + (1 + p_j) X_j
    + p_j Z_j) needs no product with G (no amplification of rounding by the largest rate).
    Solve errors: with rho = (hG - p_j) X~ - u the solve residual, ||X~ - X||_inf <= ||rho||_inf / Re p_j, because
    ||(p - hG)^-1||_inf <= 1/Re p for a generator G and Re p > 0 (all poles of the subdiagonal Pade approximant lie in
    the right half-plane). The same for Z_j (relative to X~_j). These bound the step's jump (computed end vector
    against R(hG) u_k) and the error of the computed residual."""

    def __init__(self, G, h, K):
        p, r = pade_sub(K)
        n = G.shape[0]; I = sp.identity(n, format='csc')
        self.h = h; self.terms = []
        for j in range(len(p)):
            if p[j].imag < -1e-12: continue                      # the conjugate partner of a kept pole
            assert p[j].real > 0
            cplx = abs(p[j].imag) > 1e-12
            A = ((h * G.astype(complex) - p[j] * I) if cplx else (h * G - p[j].real * I)).tocsc()
            self.terms.append((spl.splu(A, permc_spec=LU_SPEC), A.tocsr(), r[j] if cplx else r[j].real,
                               p[j] if cplx else p[j].real, cplx))

    def apply(self, U, need_step=True):
        Y = np.zeros_like(U); Rs = np.zeros_like(U)
        jump = np.zeros(U.shape[1]); rerr = np.zeros(U.shape[1])
        for lu, A, rj, pj, cplx in self.terms:
            Uin = U.astype(complex) if cplx else U
            X = lu.solve(Uin); Z = lu.solve(X)
            ex = np.abs(A @ X - Uin).max(0) / pj.real
            ez = np.abs(A @ Z - X).max(0) / pj.real
            term = rj * (Uin + (1 + pj) * X + pj * Z)
            m = 2.0 if cplx else 1.0
            Rs += m * term.real
            if need_step: Y += m * (rj * X).real
            jump += m * abs(rj) * ex
            rerr += m * abs(rj) * (abs(1 + pj) * ex + abs(pj) * (ez + ex / pj.real))
        rnorm = np.abs(Rs).max(0) / self.h
        return Y, rnorm, jump, rerr / self.h


def pa_law(blocks, t_lo, t_hi, K=K_PADE, tol_oct=TOL_OCT, state=None):
    """PA. Returns dict(ts, L[a, k], btr[a, k], bfp[a, k], info, state) at every step end in [t_lo, t_hi].
    btr: cumulative truncation part of the bound (two-node residual rule); bfp: cumulative floating-point part (solve
    residuals, worst case); btr + bfp bounds |leak_a(t_k) - L[a, k]|. 'state' (the vectors at the last octave end)
    lets a later call continue the same integration to a larger t_hi (staging), with t_lo above the old t_hi."""
    t_start = time.time()
    G, S, U = stack(blocks)
    G = G.tocsr()
    rmax = max_rate(G)
    ts, Ls, Btr, Bfp = [], [], [], []
    n_lu = 0; octs = []

    def cross(Ustart, a, b, M):
        h = (b - a) / M
        full = StepOp(G, h, K); half = StepOp(G, h / 2, K)
        Uc = Ustart; tr = np.zeros(U.shape[1]); fp = np.zeros(U.shape[1]); out = []
        for i in range(M):
            _, rh, _, eh = half.apply(Uc, need_step=False)       # residual at the mid node tau = h/2
            Un, rf, jump, ef = full.apply(Uc)
            tr += h * np.maximum(rh, rf)
            fp += jump + h * np.maximum(eh, ef)
            Uc = Un
            out.append((a + (i + 1) * h, (S * Uc.T).sum(1), tr.copy(), fp.copy()))
        return Uc, out, tr, fp, 2 * len(full.terms)

    if state is None:
        T0 = 2.0 ** math.floor(math.log2(min(1.0 / rmax, t_lo)))
        M = M_START
        U, out, tr, fp, nl = cross(U, 0.0, T0, M); n_lu += nl
        btr, bfp = tr.copy(), fp.copy()
        octs.append((0.0, M, float(tr.max()), float(fp.max())))
        T = T0
    else:
        U, btr, bfp, T, M, T0 = (state[k] for k in ('U', 'btr', 'bfp', 'T', 'M', 'T0'))
    while T < t_hi * (1 + 1e-12):
        while True:
            U1, out, tr, fp, nl = cross(U, T, 2 * T, M); n_lu += nl
            # truncation must stay below the larger of the tolerance and the floating-point part
            if tr.max() <= max(tol_oct, fp.max()) or M >= M_MAX: break
            M = min(2 * M, M_MAX)
        octs.append((T, M, float(tr.max()), float(fp.max())))
        for (t, l, ctr, cfp) in out:
            if t >= t_lo * (1 - 1e-12):
                ts.append(t); Ls.append(l); Btr.append(btr + ctr); Bfp.append(bfp + cfp)
        btr = btr + tr; bfp = bfp + fp; U = U1
        if tr.max() < 0.01 * max(tol_oct, fp.max()): M = max(M_MIN, (3 * M) // 4)
        T *= 2
    info = dict(n=G.shape[0], rmax=rmax, T0=T0, K=K, n_lu=n_lu, octaves=octs, sec=time.time() - t_start)
    return dict(ts=np.array(ts), L=np.array(Ls).T, btr=np.array(Btr).T, bfp=np.array(Bfp).T, info=info,
                state=dict(U=U, btr=btr, bfp=bfp, T=T, M=M, T0=T0))


# ------------------------------------------------------------------------------------------------ PB
def pb_law(blocks, ts, N=TAL_N):
    from . import talbot
    t_start = time.time()
    G, S, U = stack(blocks)
    Gc = G.tocsc()
    L = np.zeros((S.shape[0], len(ts)))
    for j, t in enumerate(ts):
        L[:, j] = talbot.talbot_leaks(Gc, list(S), [U[:, a] for a in range(U.shape[1])], float(t), N)
    return dict(ts=np.asarray(ts, float), L=L, info=dict(n=G.shape[0], N=N, sec=time.time() - t_start))
