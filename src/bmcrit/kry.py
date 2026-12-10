"""Krylov propagation p(t) = p(0) exp(tQ) (as v(t) = exp(t A) v, A = Q^T) at a list of output times, with the
standard a posteriori error estimate of the Arnoldi approximation (Saad 1992; Sidje 1998, Expokit) and step-size
control. Output: the vector at each requested time."""
import math
import numpy as np
import scipy.linalg as la


def arnoldi(A, v, m):
    n = v.shape[0]
    V = np.zeros((m + 1, n)); H = np.zeros((m + 1, m))
    beta = np.linalg.norm(v)
    V[0] = v / beta
    for j in range(m):
        w = A @ V[j]
        for _ in range(2):  # reorthogonalize once
            h = V[:j + 1] @ w
            w = w - h @ V[:j + 1]
            H[:j + 1, j] += h
        H[j + 1, j] = np.linalg.norm(w)
        if H[j + 1, j] < 1e-14 * beta:
            return V[:j + 1], H[:j + 1, :j + 1], beta, 0.0, j + 1
        V[j + 1] = w / H[j + 1, j]
    return V, H, beta, H[m, m - 1], m


def propagate(A, v0, times, m=40, tol=1e-12, h0=None):
    """Return list of vectors exp(t A) v0 for sorted times (t >= 0)."""
    times = list(times)
    out = []
    v = v0.astype(float).copy(); t = 0.0
    h = h0 or 0.01
    i = 0
    while i < len(times) and times[i] <= 0:
        out.append(v.copy()); i += 1
    while i < len(times):
        target = times[i]
        V, H, beta, hnext, mm = arnoldi(A, v, m)
        Hm = H[:mm, :mm]
        while True:
            hs = min(h, target - t)
            E = la.expm(hs * Hm)
            y = beta * E[:, 0]
            err = abs(hnext * hs * y[-1]) if hnext > 0 else 0.0
            if err <= tol * max(1.0, beta) or hs < 1e-12:
                break
            h = hs * 0.5
        v = y @ V[:mm]
        t += hs
        # grow the step when the error is comfortably small
        if err < 0.01 * tol * max(1.0, beta):
            h = hs * 1.6
        elif hs == h:
            h = hs * 1.1
        if abs(t - target) < 1e-12 * max(1.0, target):
            t = target
            out.append(v.copy()); i += 1
    return out
