"""Breaking rates under the compared laws, and the asymmetric switch (criterion paper, Appendix F.3 and F.4).

The limits of own return (the replaced law) and of interaction (the cut law) are set by the first-order rates kappa at
which each law breaks the label."""
import math
import numpy as np

from .criterion import Region, sector_laws, closed_classes, longrun, stat_on, evaluate, direct, slow_weights
from . import models

ASYM_EPS = [0.05, 0.2]
ASYM_DS = [1e-2, 1e-3, 1e-4]


def kappa(M0, M1, lab):
    """first-order slow rates of M0 + d*M1 from each value: sum_x pi^a(x) sum_y V(x,y) h_{not a}(y)"""
    cls = closed_classes(M0); N = M0.shape[0]; out = []
    for a in (0, 1):
        ca = [c for c in cls if lab[c[0]] == a]; cb = [c for c in cls if lab[c[0]] != a]
        p = np.zeros(N); p[ca[0]] = stat_on(M0, ca[0])
        h = np.zeros(N); rec = np.concatenate(cls); tr = np.setdiff1d(np.arange(N), rec)
        for c in cb: h[c] = 1
        if len(tr): h[tr] = np.linalg.solve(-M0[np.ix_(tr, tr)], M0[np.ix_(tr, np.concatenate(cb))].sum(1))
        V = M1.copy(); np.fill_diagonal(V, 0)
        out.append(float(p @ V @ h))
    return out


def residual(mk, d=1e-6):
    """kappa under Q, under the replaced law of {x} and under the cut law of the two-atom region of x and atom 1,
    with the log ratios to Q's (the residual gaps). mk(d) builds the chain."""
    ch0, chd = mk(0.0), mk(d)
    p0, p1 = sector_laws(ch0); pi0 = 0.5 * p0 + 0.5 * p1
    pid = longrun(chd.Q, np.ones(chd.N) / chd.N)
    k = kappa(ch0.Q, (chd.Q - ch0.Q) / d, ch0.lab)
    R0 = Region(ch0, [0], pi0).replaced(); Rd = Region(chd, [0], pid).replaced()
    kr = kappa(R0, (Rd - R0) / d, ch0.lab)
    Rg0 = Region(ch0, [0, 1], pi0); Rgd = Region(chd, [0, 1], pid)
    C0 = list(Rg0.cut_laws().values())[0]; Cd = list(Rgd.cut_laws().values())[0]
    kc = kappa(C0, (Cd - C0) / d, ch0.lab)
    return dict(kappa=k, kappa_replaced=kr, gap_replaced=math.log(kr[0] / k[0]), kappa_cut=kc,
                gap_cut=math.log(kc[0] / k[0]))


def residuals():
    """The guard under both breakings and the stuck door."""
    return dict(guard_neutral=residual(lambda d: models.guard(d, 1.0)),
                guard_shielded=residual(lambda d: models.guard(d, 0.05)),
                stuck_door=residual(models.stuck_door))


def asymmetric():
    """The follower whose switch flips at d and 3d: w*, the direct statement at w* with the interaction gap it gives at
    the band's top, ln(max_a w_a l_a / (eps w_min)), and the criterion's gap at the top at each breaking size."""
    mk = models.follower_asym
    w, kap = slow_weights(mk(0.0), mk(1e-6), 1e-6)
    out = dict(w_star=list(w), kappa=kap, direct=[], leaky={})
    for row in direct(mk(0.0), [0, 1], ASYM_EPS, w):
        row['top_gap'] = math.log(max(row['cut_flux'].values()) / (row['eps'] * min(w)))
        out['direct'].append(row)
    for d in ASYM_DS:
        ch = mk(d); pi = longrun(ch.Q, np.ones(ch.N) / ch.N)
        out['leaky'][str(d)] = dict(mass=[float(pi[ch.lab == a].sum()) for a in (0, 1)],
                                    rows=evaluate(ch, [0, 1], ASYM_EPS, pi=pi))
    return out
