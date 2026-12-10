import math, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
def talbot_leaks(Gs, sts, nas, t, N=32):
    """s_p exp(G t) na_p by the optimized Talbot contour (Weideman 2006); Gs sparse csc."""
    n = Gs.shape[0]; I = sp.identity(n, format='csc', dtype=complex)
    th = -math.pi + (np.arange(N) + 0.5) * 2 * math.pi / N; th = th[th > 0]
    c = 0.6407 * th
    z = N / t * (0.5017 * th / np.tan(c) - 0.6122 + 0.2645j * th)
    dz = N / t * (0.5017 / np.tan(c) - 0.5017 * c / np.sin(c) ** 2 + 0.2645j)
    out = np.zeros(len(sts))
    NA = np.stack(nas, 1).astype(complex)
    for zk, dk in zip(z, dz):
        lu = spl.splu((zk * I - Gs).tocsc()); X = lu.solve(NA)
        w = np.exp(zk * t) * dk
        for p in range(len(sts)): out[p] += (w * (sts[p] @ X[:, p])).imag
    return out * 2.0 / N
