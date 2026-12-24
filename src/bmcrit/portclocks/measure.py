"""What is measured on an arm: the lower edge of each region that can hold the label, the band tops, a region's full
verdict, and, on the arms too stiff for a band-top solve, the leak already reached by a given span."""
import json, os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from . import arms as A
from .. import engine as ENG, linalg as LA, paths
from ..regulator import crit as C

EPS = [0.01, 0.05, 0.1]
# the regions whose lower edge is screened; all but B+R+Y hold the rule's variable
SCREEN = [['B', 'Sg'], ['B', 'R', 'Y'], ['B', 'Y', 'Sg'], ['B', 'R', 'Sg'], ['B', 'R', 'Y', 'Sg']]
REGIONS = [['B'], ['B', 'R'], ['B', 'Y'], ['B', 'Sg'], ['B', 'R', 'Y'], ['B', 'R', 'Sg'], ['B', 'Y', 'Sg'],
           ['B', 'R', 'Y', 'Sg']]


class Arm:
    def __init__(self, name):
        self.name = name
        Q, G, info = A.build(name); lab = info['lab']
        self.la = A.Linalg(A.Quotient(G, info['NX'], info['sizes']))
        pi = self.la.stationary(Q)[0]
        # levels of the variable that the rule never visits carry no mass and would make the lower edge infinite
        keep = np.bincount(G[4], weights=pi)[G[4]] > 1e-14
        if not keep.all():
            ix = np.nonzero(keep)[0]; Q = Q[ix][:, ix].tocsr(); Q = Q - sp.diags(Q.diagonal())
            Q = (Q - sp.diags(np.asarray(Q.sum(1)).ravel())).tocsr(); G = G[:, ix]; lab = lab[ix]
            pi = pi[ix] / pi[ix].sum(); self.la = A.Linalg(A.Quotient(G, info['NX'], info['sizes']))
        self.Q, self.G, self.lab, self.pi = Q, G, lab, pi

    def lower_edge(self, parts):
        return float(C.Region(self.Q, self.G, self.lab, self.pi, parts).edge()['t_mix'])

    def leak(self, ts):
        """(2, len(ts)) probability that each label value has changed by each span."""
        keeps = self.la.keeps_krylov(self.Q, self.lab, LA.starts_of(self.pi, self.lab), ts)
        return 1 - np.asarray(keeps)

    def leak_implicit(self, t, steps=40):
        """Probability that the label's value 0 has changed by span t, by implicit Euler steps (preconditioned
        solves): for arms whose fastest rate makes explicit propagation take hours."""
        q = self.la.q; B = q.chain(self.Q); lab = self.lab[q.reps]
        M = (sp.identity(q.n, format='csc') - (t / steps) * B.T).tocsc()
        ilu = sla.spilu(M, drop_tol=1e-4, fill_factor=10); pre = sla.LinearOperator(M.shape, ilu.solve)
        p = q.fold(LA.starts_of(self.pi, self.lab))[0]
        for _ in range(steps):
            p, info = sla.gmres(M, p, x0=p, M=pre, rtol=1e-10, atol=0., restart=60)
            assert info == 0, info
        return float(p[lab != 0].sum())

    def region(self, parts, thi=None, eps=EPS):
        """The criterion on one region; thi {eps string: band top}, the stored ones by default."""
        thi = thi or stored(self.name, 'tau.json')
        starts = LA.starts_of(self.pi, self.lab)
        return ENG.evaluate(C, self.la, self.Q, self.G, self.lab, self.pi, parts, list(eps),
                            {str(e): thi[str(e)] for e in eps},
                            lambda ts: self.la.keeps_krylov(self.Q, self.lab, starts, ts), log=lambda *a: None)


def stored(arm, name=None):
    """One stored file of an arm; without a name, {file name: contents} of all of them."""
    d = paths.outputs('criterion', 'port-clocks', arm)
    if name: return json.load(open(os.path.join(d, name)))
    return {f: json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith('.json')}
