"""Numerics shared by the chain models.
Stationary laws: two solvers.
  S1  ILU-preconditioned GMRES on the balance equations with pi fixed at the last state (scipy spilu + gmres).
  S2  the same system preconditioned by a different ILU (drop tolerance 10x smaller, other column ordering), started
      from zero; used as the accuracy check (L1 difference between S1 and S2 reported).
  Residual reported as |Q^T pi|_1 and as the relative residual |Q^T pi|_1 / (max exit rate * |pi|_1).
Closure exponents: two propagators.
  P1  Krylov (Arnoldi with a posteriori error control; kry.py, copied unchanged from the subject-model run).
  P2  uniformization (Jensen), chunked so that Lambda*dt <= 200 per chunk, Poisson tail below 1e-13.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.stats import poisson
from . import kry


def _solve(Q, drop, fill, order, x0=None, maxiter=40, restart=80, pivot=None):
    """balance equations with pi fixed to 1 at the pivot state (default: the last state)"""
    N = Q.shape[0]; A = Q.T.tocsc(); k = N - 1 if pivot is None else int(pivot)
    keep = np.ones(N, bool); keep[k] = False; ix = np.nonzero(keep)[0]
    B = A[ix][:, ix].tocsc(); b = -A[ix][:, [k]].toarray().ravel()
    il = sla.spilu(B, drop_tol=drop, fill_factor=fill, permc_spec=order)
    M = sla.LinearOperator(B.shape, il.solve)
    x, info = sla.gmres(B, b, x0=x0, M=M, rtol=1e-12, atol=0.0, restart=restart, maxiter=maxiter)
    pi = np.zeros(N); pi[ix] = x; pi[k] = 1.0; pi = np.maximum(pi, 0); pi /= pi.sum()
    return pi, info


def residual(Q, pi):
    lam = float(-Q.diagonal().min())
    r = float(np.abs(Q.T @ pi).sum())
    return r, r / lam


def pivot_state(Q, steps=500):
    """a state with large stationary mass: argmax after 500 uniformized steps from the uniform law"""
    Lam = float(-Q.diagonal().min()) * 1.02
    Pt = (sp.identity(Q.shape[0], format='csr') + Q.T.tocsr() / Lam).tocsr()
    p = np.full(Q.shape[0], 1.0 / Q.shape[0])
    for _ in range(steps): p = Pt @ p
    return int(np.argmax(p))


def stationary(Q, check=False, tol=1e-12):
    """S1; with check=True also S2 and their L1 difference. Raises if the relative residual exceeds tol."""
    piv = pivot_state(Q)
    pi, info = _solve(Q, 1e-4, 10, 'COLAMD', pivot=piv)
    res, rel = residual(Q, pi)
    out = dict(residual=res, rel_residual=rel, gmres_info=int(info), pivot=piv)
    if rel > tol:
        # the pivot state may carry (almost) no mass: re-pivot on the largest entry of the first attempt
        piv = int(np.argmax(pi)); pi, info = _solve(Q, 1e-5, 20, 'COLAMD', pivot=piv)
        res, rel = residual(Q, pi); out.update(residual=res, rel_residual=rel, gmres_info=int(info), retried=True, pivot=piv)
        if rel > tol: raise RuntimeError(f'stationary relative residual {rel:.2e}')
    if check:
        p2, i2 = _solve(Q, 1e-5, 20, 'MMD_AT_PLUS_A', pivot=int(np.argmax(pi)))
        out['S2_l1_diff'] = float(np.abs(pi - p2).sum()); out['S2_rel_residual'] = residual(Q, p2)[1]
    return pi, out


def keeps_krylov(Q, lab, starts, ts, tol=1e-11):
    A = Q.T.tocsr(); out = []
    for a in (0, 1):
        vs = kry.propagate(A, starts[a], ts, m=40, tol=tol)
        out.append([float(v[lab == a].sum()) for v in vs])
    return np.array(out)


def _unif(Pt, p, lt, tol=1e-13):
    kmax = int(poisson.isf(tol, lt)) + 5
    out = np.zeros_like(p); v = p.copy(); logw = -lt
    for k in range(kmax + 1):
        if k > 0:
            v = Pt @ v; logw += np.log(lt) - np.log(k)
        w = np.exp(logw)
        if w > 1e-300: out += w * v
    return out


def keeps_unif(Q, lab, starts, ts, chunk=200.0):
    Lam = float(-Q.diagonal().min()) * 1.02
    Pt = (sp.identity(Q.shape[0], format='csr') + Q.T.tocsr() / Lam).tocsr(); out = []
    for a in (0, 1):
        p = starts[a].copy(); t0 = 0.0; row = []
        for t in ts:
            dt = t - t0
            if dt > 0:
                n = int(np.ceil(Lam * dt / chunk)); h = dt / n
                for _ in range(n): p = _unif(Pt, p, Lam * h)
            t0 = t; row.append(float(p[lab == a].sum()))
        out.append(row)
    return np.array(out)


def Dexp(keeps):
    return -np.log(np.maximum(1 - np.min(keeps, axis=0), 1e-300))


def closures(Q, lab, starts, ts, prop='krylov'):
    ts = list(ts)
    k = keeps_krylov(Q, lab, starts, ts) if prop == 'krylov' else keeps_unif(Q, lab, starts, ts)
    return Dexp(k), k


def starts_of(pi, lab):
    return [np.where(lab == a, pi, 0.0) / pi[lab == a].sum() for a in (0, 1)]
