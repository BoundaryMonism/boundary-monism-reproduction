"""The designed cases' chains and the small-chain helpers the dense criterion uses.

The designed cases are small spin systems and recorders whose structure fixes the answer (criterion paper,
Appendix C.2). Their generators are stored as data in outputs/criterion/designed/chains/CASE.npz (Q, atom names,
sizes and each state's atom values), exported once from the engine they were first built with; build() reads them.
Each record in window_records.json holds the label window's fast and slow times and the stage-2 lag positions of
the earlier engine, which the expected answers' lower-edge rule uses.

Labels: the spin sign of the region's majority (tie when the sum is zero); the record's derived level B >= 6 for A2
and A5. Parents: environment atoms on which some S-half rate depends, with each parent's rate-equivalence classes."""
import os, json, math
import numpy as np, scipy.linalg as la

from ..paths import outputs

ROWS = [('T4g', 'M4_fed_rs2', 'u1 u2 u3', 'self'), ('T4g', 'M4_loop', 'u1 u2 u3', 'held'),
        ('T4g', 'M4_slaved', 'u1 u2 u3', 'held'), ('T4g', 'M3_follower', 'm1 m2', 'held'),
        ('T4g', 'M3_follower', 'h1 h2 h3 h4', 'self'), ('T4g', 'M2_Jp0', 'a1 a2 a3 a4', 'self'),
        ('T4g', 'M2_Jp0', 'b1 b2 b3 b4', 'self'), ('T4g', 'A2', 'B', 'held'),
        ('Q1', 'P1_blocks', 'a1 a2 a3 a4 a5 a6', 'self'), ('Q1', 'P1_blocks', 'b1 b2 b3', 'self'),
        ('Q1', 'P2_modulated', 'u1 u2 u3', 'self'), ('Q1', 'N1_loop', 'u1 u2 u3 u4 u5', 'held'),
        ('Q1', 'N2_follower', 'u1 u2 u3', 'held'), ('Q1', 'N2b_follower_weak', 'u1 u2 u3', 'held'),
        ('T4g', 'A5', 'B', 'self (Tier B, reported)'), ('T4g', 'M3_memory', 'm1 m2', 'Tier B')]


_CH = {}


def chain(case):
    """the stored generator of a designed case: dict(Q, names, sizes, c, Qr_reservoir by region)"""
    if case not in _CH:
        z = np.load(outputs('criterion', 'designed', 'chains', case + '.npz'))
        names = [str(a) for a in z['names']]
        _CH[case] = dict(Q=z['Q'], names=names, sizes=dict(zip(names, [int(s) for s in z['sizes']])),
                         c={a: z['c_' + a] for a in names},
                         Qr_reservoir={k[len('Qr_reservoir_'):].replace('_', ' '): z[k] for k in z.files if k.startswith('Qr_reservoir_')})
    return _CH[case]


class _Records(dict):
    """REC[(case, region)] -> the label window's record, read on first use"""
    def _load(self):
        if not self:
            for k, v in json.load(open(outputs('criterion', 'designed', 'window_records.json'))).items():
                self[tuple(k.split('|'))] = v

    def get(self, k, d=None): self._load(); return dict.get(self, k, d)

    def __getitem__(self, k): self._load(); return dict.__getitem__(self, k)


REC = _Records()


def stationary(Q):
    w, V = la.eig(Q.T); k = np.argmin(abs(w)); p = np.abs(V[:, k].real); return p / p.sum()


class Spec:
    def __init__(self, Q):
        self.lam, self.R = la.eig(Q); self.L = la.inv(self.R)
        self.tr = np.where(abs(self.lam) > 1e-12, -1 / np.minimum(self.lam.real, -1e-300), np.inf)

    def prop(self, mu, f, t):
        return float(((mu @ self.R) * np.exp(self.lam * t) @ (self.L @ f)).real)


def closure(sp_, starts, lab, t):
    return -math.log(max(1 - min(sp_.prop(starts[a], (lab == a).astype(float), t) for a in (0, 1)), 1e-300))


def first_crossing(f, target):
    ts = np.logspace(-4, 7, 2201)
    for i, t in enumerate(ts):
        if f(t) < target:
            if i == 0: return 0.0
            lo, hi = ts[i - 1], t
            for _ in range(60):
                m = math.sqrt(lo * hi)
                if f(m) >= target: lo = m
                else: hi = m
            return lo
    return math.inf


def reversible(Q, p):
    F = p[:, None] * Q
    return bool(np.allclose(F, F.T, atol=1e-12 * max(1.0, abs(F).max())))


def build(src, case, region):
    ch = chain(case); Q = ch['Q']; N = Q.shape[0]
    pi = stationary(Q)
    names = ch['names']; R = region.split(); Env = [a for a in names if a not in R]
    c = ch['c']; sizes = ch['sizes']
    if case in ('A2', 'A5'):
        lab = (c['B'] >= 6).astype(int)
    else:
        m = sum(2 * c[a] - 1 for a in R); lab = np.where(m > 0, 0, np.where(m < 0, 1, -1))
    piA = [pi[lab == a].sum() for a in (0, 1)]
    starts = [np.where(lab == a, pi, 0) / piA[a] for a in (0, 1)]
    cw = (starts[0] + starts[1]) / 2
    Qr = ch['Qr_reservoir'][region]   # the earlier reservoir construction; criterion.build replaces it
    pir = stationary(Qr)
    # S-half rates and parents
    def key(atoms):
        k = np.zeros(N, np.int64)
        for a in atoms: k = k * sizes[a] + c[a]
        return k
    kS = key(R); kE = key(Env); uS = np.unique(kS); sidx = np.searchsorted(uS, kS)
    rho = np.zeros((N, len(uS)))
    off = Q.copy(); np.fill_diagonal(off, 0)
    np.add.at(rho, (np.repeat(np.arange(N), N), np.tile(sidx, N)), off.ravel())
    rho[np.arange(N), sidx] = 0.0
    index = {(int(kS[i]), int(kE[i])): i for i in range(N)}
    estr = {a: int(np.prod([sizes[b] for b in Env[Env.index(a) + 1:]])) for a in Env}
    par, classes = [], {}
    for j in Env:
        vals = list(range(sizes[j]))
        sig = {}
        for v in vals:
            rows = []
            for i in range(N):
                e2 = int(kE[i]) + (v - int(c[j][i])) * estr[j]
                k2 = index.get((int(kS[i]), e2))
                rows.append(rho[k2] if k2 is not None else np.full(len(uS), np.nan))
            sig[v] = np.array(rows)
        cls = []
        for v in vals:
            for g in cls:
                if np.allclose(np.nan_to_num(sig[v], nan=-1), np.nan_to_num(sig[g[0]], nan=-1), rtol=1e-10, atol=1e-14):
                    g.append(v); break
            else:
                cls.append([v])
        if len(cls) > 1:
            par.append(j); classes[j] = cls
    return dict(rho=rho, sidx=sidx, kS=kS, kE=kE, uS=uS, index=index,
                Q=Q, pi=pi, Qr=Qr, pir=pir, lab=lab, starts=starts, c=c, par=par, classes=classes, N=N,
                spQ=Spec(Q), spR=Spec(Qr), rev=reversible(Qr, pir), Env=Env, sizes=sizes)


def Pe(B, mu):
    N = B['N']; k = np.zeros(N, np.int64)
    for a in B['par']: k = k * B['sizes'][a] + B['c'][a]
    labs = np.unique(B['lab'])
    J = np.stack([np.bincount(k, weights=mu * (B['lab'] == l), minlength=k.max() + 1) for l in labs], 1)
    return float(1 - J.max(1).sum()), [float(mu[B['lab'] == a].sum()) for a in (0, 1)]
