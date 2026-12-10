"""The toggle switch's truncation: stationary mass and flux at the copy-number cap (80), regimes R1 and R2, from a
sparse direct stationary solve of the chain as Appendix C.4 states it (independent of chain.py's builder)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla

M = 80


def build(g, h, f):
    n = M + 1; N = n * n * 4
    idx = lambda u, v, ou, ov: ((u * n + v) * 2 + ou) * 2 + ov
    r, c, w = [], [], []
    for u in range(n):
        for v in range(n):
            for ou in (0, 1):
                for ov in (0, 1):
                    i = idx(u, v, ou, ov)
                    def add(j, rate):
                        if rate > 0: r.append(i); c.append(j); w.append(rate)
                    if ou == 0 and u < M: add(idx(u + 1, v, ou, ov), g)
                    if u > 0: add(idx(u - 1, v, ou, ov), u)
                    if ov == 0 and v < M: add(idx(u, v + 1, ou, ov), g)
                    if v > 0: add(idx(u, v - 1, ou, ov), v)
                    add(idx(u, v, 1 - ou, ov), h * v * (v - 1) / 2 if ou == 0 else f)
                    add(idx(u, v, ou, 1 - ov), h * u * (u - 1) / 2 if ov == 0 else f)
    Q = sp.csr_matrix((w, (r, c)), shape=(N, N)); Q = Q - sp.diags(np.asarray(Q.sum(1)).ravel())
    return Q, n


def masses():
    out = {}
    for name, h in (('R1', 125.0), ('R2', 7.8125)):
        Q, n = build(40.0, h, 1000.0)
        N = Q.shape[0]; A = Q.T.tolil(); A[0, :] = np.ones(N); b = np.zeros(N); b[0] = 1
        pi = sla.spsolve(A.tocsc(), b); pi = np.maximum(pi, 0); pi /= pi.sum()
        res = float(np.abs(Q.T @ pi).sum())
        P = pi.reshape(n, n, 2, 2)
        mU = P.sum(axis=(1, 2, 3)); mV = P.sum(axis=(0, 2, 3))
        at_cap = float(mU[M] + mV[M] - P[M, M].sum())
        tail70 = float(mU[70:].sum() + mV[70:].sum())
        flux = float((P[M - 1, :, 0, :].sum() + P[:, M - 1, :, 0].sum()) * 40.0)
        out[name] = dict(residual=res, mass_at_cap=at_cap, mass_70_or_more=tail70, rate_into_cap=flux,
                         mean_U=float((np.arange(n) * mU).sum()))
    return out
