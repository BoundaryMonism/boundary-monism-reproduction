"""A second implementation of the criterion, for checking the first (criterion paper, Section 8.9 and Appendix D.5).

Written from the criterion's specification (the paper's Appendix A) alone, and fixed before any comparison with the
package's own engine. It shares no code with bmcrit.dense: cases.py takes only the chains' definitions from there.

Chain: product space over atoms; generator Q (scipy.sparse CSR, rows sum to 0); parts; label array over full states with
values 0, 1, -1 (tie). Regions are lists of atom indices (unions of parts). Propagators: dense Pade, Krylov, and an
eigendecomposition in 40-digit arithmetic.
"""
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components
from itertools import combinations
import math


# ---------------------------------------------------------------- utilities
def fix_diag(G):
    G = sp.csr_matrix(G, dtype=float)
    G.setdiag(0.0)
    G.eliminate_zeros()
    d = np.asarray(G.sum(axis=1)).ravel()
    return (G - sp.diags(d)).tocsr()


def stationary(G):
    """stationary law of an irreducible generator."""
    n = G.shape[0]
    if n == 1:
        return np.ones(1)
    if n > 3000:
        # pin pi_0 = 1 and solve the sparse system (no dense row)
        GT = sp.csc_matrix(G.T)
        A = GT[1:, 1:].tocsc(); b = -np.asarray(GT[1:, 0].todense()).ravel()
        p = np.concatenate([[1.0], spla.splu(A, permc_spec='MMD_AT_PLUS_A').solve(b)])
        p = np.maximum(p, 0)
        return p / p.sum()
    A = sp.csr_matrix(G.T).tolil()
    A[n - 1, :] = np.ones(n)
    b = np.zeros(n); b[-1] = 1.0
    p = spla.spsolve(A.tocsc(), b)
    p = np.maximum(p, 0)
    return p / p.sum()


def cesaro(G, p0):
    """long-run (Cesaro) law of generator G started from p0; handles reducible G."""
    G = sp.csr_matrix(G)
    n = G.shape[0]
    if n == 1:
        return np.array([p0.sum()])
    off = G.copy(); off.setdiag(0); off.eliminate_zeros()
    nc, comp = connected_components(off, directed=True, connection='strong')
    if nc == 1:
        return stationary(G) * p0.sum()
    # closed classes: no edge leaving the component
    rows, cols = off.nonzero()
    leaving = np.zeros(nc, bool)
    m = comp[rows] != comp[cols]
    leaving[comp[rows[m]]] = True
    closed = [c for c in range(nc) if not leaving[c]]
    trans = np.where(np.isin(comp, [c for c in range(nc) if leaving[c]]))[0]
    out = np.zeros(n)
    GT = G[trans][:, trans].tocsc() if len(trans) else None
    for c in closed:
        idx = np.where(comp == c)[0]
        pc = stationary(G[idx][:, idx])
        mass = p0[idx].sum()
        if len(trans):
            rhs = -np.asarray(G[trans][:, idx].sum(axis=1)).ravel()
            h = spla.spsolve(GT, rhs) if len(trans) > 1 else rhs / GT.toarray().ravel()
            mass += p0[trans] @ h
        out[idx] += mass * pc
    return out


def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


# ---------------------------------------------------------------- propagators
def leaks(G, starts, outs, taus, method):
    """leak_a(tau) = mu_a exp(tau G) 1_{out_a}; returns array (len(taus), len(starts)).
    method: 'pade' (dense scipy.linalg.expm per tau), 'krylov' (expm_multiply per tau, sparse),
    'unif' (uniformization, incremental)."""
    taus = np.asarray(taus, float)
    res = np.zeros((len(taus), len(starts)))
    if method == 'pade':
        Gd = G.toarray() if sp.issparse(G) else np.asarray(G)
        O = np.stack(outs, 1).astype(float)
        M = np.stack(starts, 0)
        for i, t in enumerate(taus):
            E = sla.expm(t * Gd)
            res[i] = np.einsum('an,na->a', M @ E, O)
    elif method == 'krylov':
        GT = sp.csr_matrix(G).T.tocsr()
        M = np.stack(starts, 1)
        for i, t in enumerate(taus):
            V = spla.expm_multiply(t * GT, M)
            res[i] = [V[:, a] @ outs[a] for a in range(len(starts))]
    elif method == 'eig':
        # [added after unblinding: numerical method only] double-precision eigendecomposition, cached per generator
        import hashlib
        Gd = G.toarray() if sp.issparse(G) else np.asarray(G)
        h = hashlib.sha1(Gd.tobytes()).hexdigest()
        if h not in _EIGCACHE:
            lam, R = np.linalg.eig(Gd); _EIGCACHE[h] = (lam, R, np.linalg.inv(R))
        lam, R, Li = _EIGCACHE[h]
        cs = [np.asarray(s) @ R for s in starts]; ds = [Li @ np.asarray(o) for o in outs]
        for i, t in enumerate(taus):
            e = np.exp(lam * t)
            res[i] = [float(np.real((cs[a] * e) @ ds[a])) for a in range(len(starts))]
    elif method == 'mpeig':
        # [added after unblinding: numerical method only] high-precision eigendecomposition (mpmath, 40 digits),
        # cached per generator; for small stiff chains where expm_multiply cannot run.
        W, lam = _mpeig(G, starts, outs)
        import mpmath as mp
        for i, t in enumerate(taus):
            ex = [mp.exp(l * t) for l in lam]
            for a in range(len(starts)):
                res[i, a] = float(mp.re(mp.fsum(W[a][k] * ex[k] for k in range(len(lam)))))
    elif method == 'unif':
        G = sp.csr_matrix(G)
        Lam = 1.05 * np.max(-G.diagonal())
        PT = (sp.identity(G.shape[0], format='csr') + G / Lam).T.tocsr()
        order = np.argsort(taus)
        M = np.stack(starts, 1).copy()
        tprev = 0.0
        for i in order:
            dt = taus[i] - tprev
            M = _unif_step(PT, M, Lam * dt)
            tprev = taus[i]
            res[i] = [M[:, a] @ outs[a] for a in range(len(starts))]
    return res


_MPCACHE = {}
_EIGCACHE = {}


def _mpeig(G, starts, outs):
    import mpmath as mp, hashlib
    mp.mp.dps = 40
    Gd = G.toarray() if sp.issparse(G) else np.asarray(G)
    h = hashlib.sha1(Gd.tobytes() + b''.join(np.asarray(s).tobytes() for s in starts)
                     + b''.join(np.asarray(o).tobytes() for o in outs)).hexdigest()
    if h in _MPCACHE:
        return _MPCACHE[h]
    A = mp.matrix(Gd.tolist())
    lam, ER = mp.eig(A)
    EL = mp.inverse(ER)
    n = Gd.shape[0]
    W = []
    for s, o in zip(starts, outs):
        c = mp.matrix([list(map(float, s))]) * ER
        d = EL * mp.matrix(list(map(float, o)))
        W.append([c[0, k] * d[k, 0] for k in range(n)])
    _MPCACHE[h] = (W, lam)
    return W, lam


def _unif_step(PT, M, lt):
    if lt == 0:
        return M
    # split long steps to keep Poisson weights tame
    nsub = max(1, int(np.ceil(lt / 500.0)))
    lts = lt / nsub
    for _ in range(nsub):
        kmax = int(lts + 12 * np.sqrt(lts) + 30)
        logw = -lts
        acc = np.zeros_like(M)
        V = M.copy()
        w = math.exp(logw)
        acc += w * V
        for k in range(1, kmax + 1):
            V = PT @ V
            logw += math.log(lts) - math.log(k)
            acc += math.exp(logw) * V
        M = acc
    return M


# ---------------------------------------------------------------- chain + region
class Chain:
    def __init__(self, sizes, names, Q, parts, label, K):
        self.sizes = list(sizes); self.names = list(names)
        self.N = int(np.prod(sizes))
        self.Q = fix_diag(Q)
        assert self.Q.shape == (self.N, self.N)
        self.parts = parts            # dict name -> list of atom idx
        self.label = np.asarray(label)
        self.K = list(K)
        self.coords = np.array(np.unravel_index(np.arange(self.N), self.sizes)).T
        self.pi = stationary(self.Q)
        Qo = self.Q.copy(); Qo.setdiag(0); Qo.eliminate_zeros()
        Qo = Qo.tocoo()
        self.trows, self.tcols, self.trates = Qo.row, Qo.col, Qo.data

    def sub_index(self, atoms, x=None):
        c = self.coords if x is None else self.coords[x]
        if len(atoms) == 0:
            return np.zeros(len(c), int), 1
        sz = [self.sizes[i] for i in atoms]
        return np.ravel_multi_index(tuple(c[:, atoms].T), sz), int(np.prod(sz))


class Region:
    def __init__(self, ch, S, method_small='pade'):
        self.ch = ch
        self.S = sorted(S)
        self.E = [i for i in range(len(ch.sizes)) if i not in self.S]
        self.sidx, self.nS = ch.sub_index(self.S)
        self.eidx, self.nE = ch.sub_index(self.E)
        self.full = -np.ones((self.nS, self.nE), int)
        self.full[self.sidx, self.eidx] = np.arange(ch.N)
        lab = ch.label
        self.lab_s = -np.ones(self.nS, int)
        self.lab_s[self.sidx] = lab        # label is a function of K subset of S
        assert np.all(self.lab_s[self.sidx] == lab)
        # half rates
        r, c, w = ch.trows, ch.tcols, ch.trates
        sch = self.sidx[r] != self.sidx[c]
        ech = self.eidx[r] != self.eidx[c]
        self.RS = sp.csr_matrix((w[sch], (r[sch], self.sidx[c[sch]])), shape=(ch.N, self.nS))
        self.RE = sp.csr_matrix((w[ech], (r[ech], self.eidx[c[ech]])), shape=(ch.N, self.nE))
        pi = ch.pi
        self.mu = []
        for a in (0, 1):
            m = pi * (lab == a)
            self.mu.append(m / m.sum())
        self.out = [(lab != a).astype(float) for a in (0, 1)]
        half = 0.5 * (self.mu[0] + self.mu[1])
        self.cS = np.bincount(self.sidx, weights=half, minlength=self.nS)
        self._build_Qr()

    # ---- D6
    def _build_Qr(self):
        ch = self.ch
        # S moves
        RSc = self.RS.tocoo()
        rows = [RSc.row]; cols = [self.full[RSc.col, self.eidx[RSc.row]]]; vals = [RSc.data]
        assert np.all(cols[0] >= 0)
        # drive chain
        REc = self.RE.tocoo()
        wts = self.cS[self.sidx[REc.row]] * REc.data
        QE = sp.csr_matrix((wts, (self.eidx[REc.row], REc.col)), shape=(self.nE, self.nE))
        self.QE = fix_diag(QE)
        QEo = self.QE.copy(); QEo.setdiag(0); QEo.eliminate_zeros(); QEo = QEo.tocoo()
        for s in range(self.nS):
            rows.append(self.full[s, QEo.row]); cols.append(self.full[s, QEo.col]); vals.append(QEo.data)
        rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
        self.Qr = fix_diag(sp.csr_matrix((vals, (rows, cols)), shape=(ch.N, ch.N)))
        self.piE = np.bincount(self.eidx, weights=ch.pi, minlength=self.nE)
        self.piES = cesaro(self.QE, self.piE)
        self.pir = cesaro(self.Qr, ch.pi)

    # ---- D19
    def parents(self, tol=1e-12):
        ch = self.ch
        RSd = self.RS.toarray().reshape(ch.sizes + [self.nS])
        par = []
        scale = max(1.0, np.abs(RSd).max())
        for j in self.E:
            if np.ptp(RSd, axis=j).max() > tol * scale:
                par.append(j)
        return par

    # ---- D8
    def Qr_frozen(self, F):
        """Q_r^{|F}: Q_r with every move changing an atom of F removed (full space)."""
        if not F:
            return self.Qr
        ch = self.ch
        Qo = self.Qr.copy(); Qo.setdiag(0); Qo.eliminate_zeros(); Qo = Qo.tocoo()
        ch_F = np.zeros(len(Qo.row), bool)
        for j in F:
            ch_F |= ch.coords[Qo.row, j] != ch.coords[Qo.col, j]
        k = ~ch_F
        return fix_diag(sp.csr_matrix((Qo.data[k], (Qo.row[k], Qo.col[k])), shape=Qo.shape))

    def QF(self, F):
        """Q_F on (s, e_F), with starts mu_a marginalized; returns (G, starts, outs)."""
        ch = self.ch
        F = sorted(F)
        Epos = {a: k for k, a in enumerate(self.E)}
        if F:
            fsz = [ch.sizes[j] for j in F]
            nF = int(np.prod(fsz))
            ecoords = np.array(np.unravel_index(np.arange(self.nE), [ch.sizes[j] for j in self.E])).T
            fofe = np.ravel_multi_index(tuple(ecoords[:, [Epos[j] for j in F]].T), fsz)
        else:
            nF = 1; fofe = np.zeros(self.nE, int)
        # w_f: Cesaro limit of piES|slice under QE restricted to slice, F moves removed
        w = np.zeros(self.nE)
        QEo = self.QE.copy(); QEo.setdiag(0); QEo.eliminate_zeros(); QEo = QEo.tocoo()
        keep = fofe[QEo.row] == fofe[QEo.col]
        QEs = fix_diag(sp.csr_matrix((QEo.data[keep], (QEo.row[keep], QEo.col[keep])), shape=(self.nE, self.nE)))
        for f in range(nF):
            idx = np.where(fofe == f)[0]
            p0 = self.piES[idx]
            if p0.sum() <= 0:
                p0 = np.ones(len(idx))
            p0 = p0 / p0.sum()
            w[idx] = cesaro(QEs[idx][:, idx], p0)
        # rho_bar(s, s' | f) = sum_{e in slice f} w(e) RS[(s,e), s']
        RSc = self.RS.tocoo()
        s0 = self.sidx[RSc.row]; e0 = self.eidx[RSc.row]
        vals = w[e0] * RSc.data
        n = self.nS * nF
        G = sp.csr_matrix((vals, (s0 * nF + fofe[e0], RSc.col * nF + fofe[e0])), shape=(n, n))
        G = fix_diag(G)
        sf = self.sidx * nF + fofe[self.eidx]
        starts = [np.bincount(sf, weights=m, minlength=n) for m in self.mu]
        lab_sf = np.repeat(self.lab_s, nF)
        outs = [(lab_sf != a).astype(float) for a in (0, 1)]
        return G, starts, outs

    # ---- D9 cut law
    def cut_law(self, S1):
        """S1 subset of S containing K (atom list); S2 = S minus S1."""
        ch = self.ch
        S2 = [i for i in self.S if i not in S1]
        i1, n1 = ch.sub_index(S1); i2, n2 = ch.sub_index(S2)
        p1 = np.bincount(i1, weights=ch.pi, minlength=n1)
        p2 = np.bincount(i2, weights=ch.pi, minlength=n2)
        r, c, w = ch.trows, ch.tcols, ch.trates
        rest = [i for i in range(len(ch.sizes)) if i not in S1]      # S2 + E for S1's moves
        rest2 = [i for i in range(len(ch.sizes)) if i not in S2]
        rows = []; cols = []; vals = []
        for (A, B, pB, iA, iB, nA) in ((S1, S2, p2, i1, i2, n1), (S2, S1, p1, i2, i1, n2)):
            ch_A = iA[r] != iA[c]
            # half rate of A at x toward a': aggregated; averaged over B's marginal at fixed other coords
            rr, cc, ww = r[ch_A], iA[c[ch_A]], w[ch_A]
            # key: (a, others-except-B, a') -> sum_b pB(b) rate((a,b,others), a')
            others = [i for i in range(len(ch.sizes)) if i not in A and i not in B]
            io, no = ch.sub_index(others)
            key_src = iA[rr] * no + io[rr]
            acc = {}
            np.add.at  # noqa
            kk = (key_src * nA + cc)
            wt = pB[iB[rr]] * ww
            uk, inv = np.unique(kk, return_inverse=True)
            sums = np.bincount(inv, weights=wt)
            # apply to every full state x with (a, others) = key_src, any b
            src_a = uk // nA // no; src_o = (uk // nA) % no; dst_a = uk % nA
            # map: full state from (a, b, others)
            fullmap = -np.ones((nA, max(1, int(np.prod([ch.sizes[i] for i in B]))), no), int)
            fullmap[iA, iB, io] = np.arange(ch.N)
            nb = fullmap.shape[1]
            for b in range(nb):
                rows.append(fullmap[src_a, b, src_o]); cols.append(fullmap[dst_a, b, src_o]); vals.append(sums)
        # E halves unchanged
        REc = self.RE.tocoo()
        rows.append(REc.row); cols.append(self.full[self.sidx[REc.row], REc.col]); vals.append(REc.data)
        rows = np.concatenate(rows); cols = np.concatenate(cols); vals = np.concatenate(vals)
        return fix_diag(sp.csr_matrix((vals, (rows, cols)), shape=(ch.N, ch.N)))

    # ---- generic D on full space
    def full_starts(self):
        return self.mu, self.out


# ---------------------------------------------------------------- closure exponent and tau_hi
def Dfrom(leakarr):
    return -np.log(np.max(leakarr, axis=1))


def tau_hi(G, starts, outs, eps, method, t_init=1e-6, fac=1.2, tmax=1e9):
    """first crossing of max leak >= eps (D_cl <= ln 1/eps)."""
    t = t_init
    lo = 0.0
    while t < tmax:
        lk = leaks(G, starts, outs, [t], method)[0].max()
        if lk >= eps:
            break
        lo = t; t *= fac
    hi = t
    f = lambda tt: leaks(G, starts, outs, [tt], method)[0].max() - eps
    from scipy.optimize import brentq
    if lo == 0.0:
        lo = hi / fac / 1e3
    return brentq(f, lo, hi, xtol=1e-12 * hi, rtol=1e-12)


def grid(thi, t0, eps, cap=400):
    if thi < t0:
        return None
    L = math.log(1 + eps)
    n = int(math.floor(math.log(thi / t0) / L)) if t0 > 0 else cap
    if n + 2 > cap:
        g = np.geomspace(t0, thi, cap)
    else:
        g = np.array(sorted(set([thi * (1 + eps) ** (-i) for i in range(n + 1)] + [t0])))
    return g


# ---------------------------------------------------------------- projected chain (D13, D24)
def projected(reg):
    ch = reg.ch
    pS = np.bincount(reg.sidx, weights=ch.pi, minlength=reg.nS)
    RSc = reg.RS.tocoo()
    wt = ch.pi[RSc.row] / pS[reg.sidx[RSc.row]] * RSc.data
    Qb = sp.csr_matrix((wt, (reg.sidx[RSc.row], RSc.col)), shape=(reg.nS, reg.nS))
    return fix_diag(Qb).toarray(), pS


def tmix(reg):
    Qb, pS = projected(reg)
    res = {}
    tm = 0.0; epsR = 0.0
    allsingle = True
    for a in (0, 1):
        idx = np.where(reg.lab_s == a)[0]
        if len(idx) < 2:
            continue
        allsingle = False
        sub = Qb[np.ix_(idx, idx)]
        lam = np.sort(np.real(-np.linalg.eigvals(sub)))
        tm = max(tm, 1.0 / (lam[1] - lam[0]))
        refl = sub.copy(); np.fill_diagonal(refl, 0); np.fill_diagonal(refl, -refl.sum(1))
        lr = np.sort(np.real(-np.linalg.eigvals(refl)))
        gam = lr[lr > 1e-12 * max(1, lr.max())][0]
        epsR = max(epsR, lam[0] / gam)
    if allsingle:
        lam = np.real(-np.linalg.eigvals(Qb))
        t0 = 1.0 / lam.max()
        return 0.0, t0, epsR
    return tm, tm, epsR


def floor_Dk(reg):
    Qb, pS = projected(reg)
    w, V = np.linalg.eig(Qb)
    rates = -np.real(w)
    ind = (reg.lab_s == 1).astype(float)
    ind = ind - pS @ ind
    corr = []
    for k in range(len(w)):
        v = np.real(V[:, k])
        nv = math.sqrt(pS @ (v * v)); ni = math.sqrt(pS @ (ind * ind))
        corr.append(abs(pS @ (v * ind)) / (nv * ni) if rates[k] > 1e-10 * max(1, rates.max()) else -1)
    k = int(np.argmax(corr))
    tL = 1 / rates[k]
    faster = sorted([1 / r for r in rates if r > rates[k] * (1 + 1e-3)], reverse=True)
    tf = faster[0] if faster else float('nan')
    return math.log(tL / tf), tL, tf


# ---------------------------------------------------------------- full evaluation of a region at eps
def TV_F(reg, par, F):
    ch = reg.ch
    Yb = [j for j in par if j not in F]
    iy, ny = ch.sub_index(Yb)
    ifF, nf = ch.sub_index(sorted(F))
    pr = reg.pir; lab = ch.label
    tot = 0.0
    for f in range(nf):
        m = ifF == f
        p0 = np.bincount(iy[m & (lab == 0)], weights=pr[m & (lab == 0)], minlength=ny)
        p1 = np.bincount(iy[m & (lab == 1)], weights=pr[m & (lab == 1)], minlength=ny)
        if p0.sum() > 1e-300 and p1.sum() > 1e-300:
            tot += pr[m].sum() * tv(p0 / p0.sum(), p1 / p1.sum())
    return tot


def P_e(reg, par):
    ch = reg.ch
    iy, ny = ch.sub_index(par)
    pr = reg.pir; lab = ch.label
    mx = np.zeros(ny)
    for a in (0, 1, -1):
        mx = np.maximum(mx, np.bincount(iy[lab == a], weights=pr[lab == a], minlength=ny))
    return 1 - mx.sum(), min(pr[lab == 0].sum(), pr[lab == 1].sum())


def evaluate(reg, eps, methods=('pade', 'krylov'), splits=None, verbose=False, thi=None, t0=None,
             Fsets=None, Dcl_method=None):
    """Return dict with all clause quantities at eps. methods[0] is primary; eta from methods[1]."""
    ch = reg.ch
    L = math.log(1 + eps)
    out = {'eps': eps}
    par = reg.parents(); out['parents'] = [ch.names[j] for j in par]
    mu, outs = reg.mu, reg.out
    m0, m1 = methods
    # tau_hi from Q (two methods)
    if thi is None:
        thi = tau_hi(ch.Q, mu, outs, eps, m0)
        out['tau_hi_m1'] = tau_hi(ch.Q, mu, outs, eps, m1)
    out['tau_hi'] = thi
    tm, tt0, epsR = tmix(reg) if t0 is None else (None, t0, None)
    out['t_mix'] = tm; out['t0'] = tt0; out['epsR'] = epsR
    out['minpi'] = min(ch.pi[ch.label == 0].sum(), ch.pi[ch.label == 1].sum())
    pe, minpir = P_e(reg, par); out['P_e'] = pe; out['minpir'] = minpir
    out['TV0'] = TV_F(reg, par, [])
    g = grid(thi, tt0, eps)
    if g is None:
        out['band'] = None; out['reason'] = 'tau_hi < t0'
        return out
    out['ngrid'] = len(g)
    res = {}
    def Dlaw(G, st, ou, key):
        if key in res:
            return res[key]
        A = Dfrom(leaks(G, st, ou, g, m0)); B = Dfrom(leaks(G, st, ou, g, m1))
        res[key] = (A, np.abs(A - B).max())
        return res[key]
    Dcl, e1 = Dlaw(ch.Q, mu, outs, 'cl')
    Dr, e2 = Dlaw(reg.Qr, mu, outs, 'r')
    eta = max(e1, e2)
    out['Delta_law'] = Dcl - Dr
    out['Delta_law_range'] = (float((Dcl - Dr).min()), float((Dcl - Dr).max()))
    out['own_return'] = bool(np.all(Dcl - Dr <= L))
    out['own_return_margin'] = float(L - (Dcl - Dr).max())
    leak_r = np.exp(-Dr)
    rate = np.log(leak_r / g)
    plateau_dev = np.abs(rate - rate[-1])
    E = reg.E
    Epar = [j for j in E]
    if Fsets is None:
        Fsets = [list(c) for k in range(len(E) + 1) for c in combinations(E, k)]
    placements = []
    gaps_top = {}
    for F in Fsets:
        G, st, ou = reg.QF(F)
        DF, eF = Dlaw(G, st, ou, ('F', tuple(F)))
        eta = max(eta, eF)
        gapF = DF - Dr
        if F and len(F) < len(E):
            Dfz, ez = Dlaw(reg.Qr_frozen(F), mu, outs, ('rF', tuple(F)))
            eta = max(eta, ez)
            gapz = Dfz - Dr
        elif len(F) == len(E) and F:
            gapz = gapF  # Q_r^{|E} = Q_frz
        else:
            gapz = np.zeros_like(gapF)
        gaps_top[tuple(ch.names[j] for j in F)] = (float(gapF[-1]), float(gapz[-1]))
        holds_a = (np.abs(gapF) <= L) & ((np.abs(gapz) <= L) if (F and len(F) < len(E)) else True)
        tvf = TV_F(reg, par, F)
        holds_b = (tvf <= eps) & (plateau_dev <= L) & ((np.abs(gapz) <= L) if F else True)
        # margins
        marg_a = np.minimum(L - np.abs(gapF), (L - np.abs(gapz)) if (F and len(F) < len(E)) else np.inf)
        marg_b = np.minimum(L - plateau_dev, (L - np.abs(gapz)) if F else np.inf)
        for kind, h, mg in (('a', holds_a, marg_a), ('b', holds_b, marg_b)):
            h = np.broadcast_to(h, g.shape)
            if not h[-1]:
                start = None
            else:
                i = len(g) - 1
                while i > 0 and h[i - 1]:
                    i -= 1
                start = i
            npar = len([j for j in F if j in par])
            placements.append(dict(kind=kind, F=[ch.names[j] for j in F], Fidx=F, npar=npar, start=start,
                                   tvf=tvf, min_margin=float(np.min(np.abs(np.broadcast_to(mg, g.shape))))))
    out['eta'] = eta; out['eta_units'] = eta / L
    out['gaps_top'] = gaps_top
    ok = [p for p in placements if p['start'] is not None]
    if not ok:
        out['band'] = None; out['reason'] = 'no placement at tau_hi'
        out['placements'] = placements
        return out
    smin = min(p['start'] for p in ok)
    cands = [p for p in ok if p['start'] == smin]
    cands.sort(key=lambda p: (p['npar'], 0 if p['kind'] == 'b' else 1, len(p['Fidx'])))
    best = cands[0]
    out['band'] = (float(g[smin]), thi)
    out['placement'] = best['kind']; out['F'] = best['F']
    out['named'] = [ch.names[j] for j in best['Fidx'] if j in par]
    out['ties'] = [(p['kind'], p['F']) for p in cands]
    out['tied_with_best'] = [(p['kind'], p['F']) for p in cands
                             if (p['npar'], p['kind'], len(p['Fidx'])) == (best['npar'], best['kind'], len(best['Fidx']))]
    out['placements'] = placements
    out['plateau_from'] = None
    # interaction on band grid
    gb = g[smin:]
    if splits:
        dmin = np.full(len(gb), np.inf)
        for S1 in splits:
            Gc = reg.cut_law(S1)
            A = Dfrom(leaks(Gc, mu, outs, gb, m0)); B = Dfrom(leaks(Gc, mu, outs, gb, m1))
            eta = max(eta, np.abs(A - B).max())
            dmin = np.minimum(dmin, Dcl[smin:] - A)
        out['delta_range'] = (float(dmin.min()), float(dmin.max()))
        out['interaction'] = bool(np.all(dmin >= L))
        out['eta'] = eta; out['eta_units'] = eta / L
    held = (minpir > eps) and (pe <= eps)
    out['env_held'] = held
    out['nondeg'] = out['minpi'] > eps
    out['admitted'] = bool(out['nondeg'] and out['own_return'] and not held and out.get('interaction', True))
    return out
