"""The arms. An arm is named KIND_RULE_K: the rule's variable has its clock changed by the factor K.

T_<rule>_K  clock only: besides the port's joint moves at Y's refreshes, the variable applies the same kernel to
            K - 1 further independent draws of the reading law per refresh, Y unmoved. K = 1 is the stored port.
M_<rule>_K  memory: the rule's own learning rate times K, everything else as in the port.
S_own_K     control: the regulator's own Sigma with every refresh move made with probability 1/K.

Rules: sh (Sage-Husa), rb (Bogacz, Eq. 55), aif (Feldman-Friston)."""
import numpy as np
import scipy.sparse as sp

from .. import linalg as LA
from ..ports import rules, rmodel
from ..regulator import model as M, loop as LP

RATE = {'sh': 'd', 'rb': 'alpha', 'aif': 'a'}          # the attribute of each rule that sets its learning rate
RULES = ['sh', 'rb', 'aif']
ARMS = (['S_own_%d' % k for k in (1, 4, 16, 64, 256)]
        + ['T_%s_%d' % (r, k) for r in ('rb', 'sh') for k in (1, 4, 16, 64, 256)]
        + ['T_aif_%d' % k for k in (1, 16, 256)]
        + ['M_%s_%d' % (r, k) for r in ('rb', 'sh') for k in (4, 16, 64, 256)]
        + ['M_aif_%d' % k for k in (16, 256)])


def parse(arm):
    kind, rule, k = arm.split('_')
    return kind, rule, int(k)


def port_kernel(rule, k=1):
    """(kernel of Sigma's moves, parameter overrides) of one rule with its learning rate times k."""
    gy = M.grids(M.params())[2]; r = rules.make(rule)
    if k != 1: setattr(r, RATE[rule], getattr(r, RATE[rule]) * k)
    return rules.kernel(r, gy), dict(Ks=[float(x) for x in rules.gains(name=rule)])


def build(arm):
    """(Q, G, info) of one arm."""
    kind, rule, k = parse(arm)
    if kind == 'S':
        P = LP.P_of(LP.ARMS['design']); K0 = rules.design_kernel(P, M.grids(P)[2]); still = np.zeros_like(K0)
        for s in range(K0.shape[1]): still[:, s, :, :, s] = 1
        return rmodel.build(P, still + (K0 - still) / k)
    if kind == 'M':
        KER, over = port_kernel(rule, k); return rmodel.build(M.params(over), KER)
    KER, over = port_kernel(rule); P = M.params(over); Q, G, info = rmodel.build(P, KER)
    if k == 1: return Q, G, info
    # the further readings: Sigma moves from its level to level t at rate (k - 1) ry P(t | x, C)
    gd, gx, gy = M.grids(P); NX = len(gx); N = Q.shape[0]; assert N == np.prod(info['sizes'])
    x = np.where(G[0] == NX, 0.0, gx[np.minimum(G[0], NX - 1)]); rn = np.array(P['rn'])[G[3]]
    p = np.einsum('nk,nkt->nt', M.ydist(x, rn, gy), KER[0][G[4], G[6]])      # P(level t) at one fresh reading
    full = np.ravel_multi_index(G, info['sizes']); lut = np.full(int(np.prod(info['sizes'])), -1)
    lut[full] = np.arange(N); stride = int(np.prod(info['sizes'][5:])); R, C, V = [], [], []
    for t in range(KER.shape[1]):
        i = np.nonzero((G[5] == 1) & (G[4] != t) & (p[:, t] > 0))[0]
        R.append(i); C.append(lut[full[i] + (t - G[4][i]) * stride]); V.append((k - 1) * P['ry'] * p[i, t])
    X = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(N, N))
    X = X - sp.diags(np.asarray(X.sum(1)).ravel())
    return (Q + X).tocsr(), G, info


class Quotient:
    """Every chain here is unchanged when the signs of X, D, R and Y are flipped together, and so is every start law.
    Laws are solved and propagated on the quotient by that symmetry, which is checked for each chain."""

    def __init__(self, G, NX, sizes):
        F = G.copy(); F[0] = np.where(G[0] < NX, NX - 1 - G[0], NX)
        for i in (1, 2, 6): F[i] = sizes[i] - 1 - G[i]
        a = np.ravel_multi_index(G, sizes); b = np.ravel_multi_index(F, sizes)
        lut = np.full(int(np.prod(sizes)), -1); lut[a] = np.arange(len(a)); self.flip = lut[b]
        assert (self.flip >= 0).all()
        self.reps, self.orbit = np.unique(np.minimum(np.arange(len(a)), self.flip), return_inverse=True)
        self.n = len(self.reps); self.count = np.bincount(self.orbit); N = len(a)
        self.P = sp.csr_matrix((np.ones(N), (np.arange(N), self.orbit)), shape=(N, self.n))

    def chain(self, Q):
        A = (Q @ self.P).tocsr(); B = A[self.reps]
        err = abs(A[self.flip[self.reps]] - B).max() / abs(Q.diagonal()).max()
        assert err < 1e-12, ('the chain is not symmetric', err)
        return B

    def lift(self, p): return (p / self.count)[self.orbit]
    def fold(self, starts): return [self.P.T @ p for p in starts]


class Linalg:
    """bmcrit.linalg with the stationary solve and both propagators on the quotient."""
    residual = staticmethod(LA.residual)
    Dexp = staticmethod(LA.Dexp)

    def __init__(self, quotient): self.q = quotient

    def stationary(self, Q, check=False):
        p, info = LA.stationary(self.q.chain(Q)); return self.q.lift(p), info

    def keeps_krylov(self, Q, lab, starts, ts, tol=1e-11):
        return LA.keeps_krylov(self.q.chain(Q), lab[self.q.reps], self.q.fold(starts), list(ts), tol=tol)

    def keeps_unif(self, Q, lab, starts, ts):
        return LA.keeps_unif(self.q.chain(Q), lab[self.q.reps], self.q.fold(starts), list(ts))
