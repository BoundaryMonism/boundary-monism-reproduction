"""The laws the textbook cases' criterion compares, and the clause pieces read from them.

replaced_law      the replaced law: the region's half rates kept, the environment's half rates averaged over the region
                  with the S-marginal of the label-balanced restricted ensemble (pi|A_0 + pi|A_1)/2; joint moves
                  contribute to both halves.
drive, FLaw       drive laws: a set F of environment atoms frozen at their starting values, the rest averaged over
                  their stationary law given F; one block generator on the region per frozen value.
qsd_check         the lower edge t0: the region's pi-projected chain killed on leaving each label value, 1/(l2 - l1).
span_grid         the candidate spans: tau_hi (1+eps)^-i down to t0, plus t0.
tv_gate           the gate on placement (b): total variation between the unfrozen parents' laws given each label value.
"""
import math
import numpy as np, scipy.linalg as la


def stationary(Q):
    w, V = la.eig(Q.T); k = np.argmin(abs(w)); p = np.abs(V[:, k].real); return p / p.sum()


def replaced_law(B):
    """Q_r from the half rates: S halves keep rho_S; E halves averaged over S with c_S, the S-marginal of
    the label-balanced restricted ensemble (pi|A_0 + pi|A_1)/2. Joint moves contribute to both halves."""
    Q, N, sidx, kE = B['Q'], B['N'], B['sidx'], B['kE']
    nS = len(B['uS']); uE = np.unique(kE); eidx = np.searchsorted(uE, kE); nE = len(uE)
    idx = np.full((nS, nE), -1); idx[sidx, eidx] = np.arange(N)
    assert (idx >= 0).all(), 'state space is not a product'
    off = Q.copy(); np.fill_diagonal(off, 0)
    rhoE = np.zeros((N, nE))
    np.add.at(rhoE, (np.repeat(np.arange(N), N), np.tile(eidx, N)), off.ravel())
    rhoE[np.arange(N), eidx] = 0.0
    cw = (B['starts'][0] + B['starts'][1]) / 2
    cS = np.bincount(sidx, weights=cw, minlength=nS); cS /= cS.sum()
    avgE = np.zeros((nE, nE))
    for e in range(nE):
        avgE[e] = cS @ rhoE[idx[:, e], :]
    Qr = np.zeros((N, N))
    for x in range(N):
        s, e = sidx[x], eidx[x]
        Qr[x, idx[:, e]] += B['rho'][x]
        Qr[x, idx[s, :]] += avgE[e]
    np.fill_diagonal(Qr, 0); np.fill_diagonal(Qr, -Qr.sum(1))
    return Qr


def stat_limit(M, p0):
    """Cesaro limit of p0 exp(tM) for a small generator M."""
    if M.shape[0] == 1:
        return np.ones(1)
    w, V = la.eig(M.T)
    Vi = la.inv(V)
    z = np.abs(w) < 1e-10
    lim = (V[:, z] @ (Vi[z, :] @ p0)).real
    lim = np.maximum(lim, 0)
    return lim / lim.sum()


def drive(B):
    """Drive chain Q_E (E moves of Q_r, identical at every s), E-state atom values, pi_E."""
    Qr, kS, kE = B['Qr'], B['kS'], B['kE']
    uE = np.unique(kE); eidx = np.searchsorted(uE, kE); nE = len(uE)
    s0 = kS[0]
    QE = np.zeros((nE, nE))
    rows = np.nonzero(kS == s0)[0]
    for i in rows:
        for j in np.nonzero(Qr[i])[0]:
            if j != i and kS[j] == s0:
                QE[eidx[i], eidx[j]] += Qr[i, j]
    np.fill_diagonal(QE, -QE.sum(1))
    rep = np.zeros(nE, int)
    rep[eidx[rows]] = rows
    vals = {a: B['c'][a][rep] for a in B['Env']}
    piE = stationary(QE) if nE > 1 else np.ones(1)
    return dict(QE=QE, eidx=eidx, nE=nE, vals=vals, piE=piE)


USE_EXPM = False


class FLaw:
    """F frozen, the rest averaged given F; block generators on S per frozen value."""
    def __init__(self, B, Dr, F):
        nS = len(B['uS']); sidx = B['sidx']; eidx = Dr['eidx']; nE = Dr['nE']
        fcode = np.zeros(nE, np.int64)
        for a in F:
            fcode = fcode * B['sizes'][a] + Dr['vals'][a]
        uf = np.unique(fcode)
        # weights over E given f: stationary law of the slice chain (moves that change F removed)
        w = np.zeros(nE)
        for f in uf:
            sl = np.nonzero(fcode == f)[0]
            M = Dr['QE'][np.ix_(sl, sl)].copy(); np.fill_diagonal(M, 0); np.fill_diagonal(M, -M.sum(1))
            p0 = Dr['piE'][sl] / Dr['piE'][sl].sum()
            w[sl] = stat_limit(M, p0)
        # rho over (s, e)
        idx = np.full((nS, nE), -1)
        idx[sidx, eidx] = np.arange(B['N'])
        assert (idx >= 0).all(), 'state space is not a product'
        self.blocks = []
        labS = np.full(nS, -9); labS[sidx] = B['lab']
        self.labS = labS
        for f in uf:
            es = np.nonzero(fcode == f)[0]
            G = np.zeros((nS, nS))
            for e in es:
                G += w[e] * B['rho'][idx[:, e], :]
            np.fill_diagonal(G, 0); np.fill_diagonal(G, -G.sum(1))
            # starts: pi|A_a marginal on (s, f)
            mus = []
            for a in (0, 1):
                m = np.zeros(nS)
                sel = np.isin(eidx, es)
                np.add.at(m, sidx[sel], B['starts'][a][sel])
                mus.append(m)
            if USE_EXPM:
                self.blocks.append((None, G, None, mus))
            else:
                lam, V = la.eig(G); Vi = la.inv(V)
                coef = [(mus[a] @ V) * (Vi @ (labS == a).astype(float)) for a in (0, 1)]
                self.blocks.append((lam, coef, None, mus))

    def keep(self, t):
        k = [0.0, 0.0]
        for lam, V, Vi, mus in self.blocks:
            if lam is None:
                E = la.expm(V * t)
                for a in (0, 1):
                    k[a] += float(mus[a] @ E @ (self.labS == a).astype(float))
            else:
                for a in (0, 1):
                    k[a] += float((V[a] * np.exp(lam * t)).sum().real)
        return k

    def D(self, t):
        k = self.keep(t)
        return -math.log(max(1 - min(k), 1e-300))


def qsd_check(B):
    """Region's pi-projected chain killed on leaving A_a: lambda1, lambda2, t_mix = 1/(l2-l1); reflected gap;
    eps*_R = l1 / gap. Also the full chain killed (label-wide)."""
    N = B['N']; sidx = B['sidx']; nS = len(B['uS']); Q, pi = B['Q'], B['pi']
    piS = np.bincount(sidx, weights=pi, minlength=nS)
    off = Q.copy(); np.fill_diagonal(off, 0)
    M = np.zeros((nS, nS))
    np.add.at(M, (np.repeat(sidx, N), np.tile(sidx, N)), (pi[:, None] * off).ravel())
    np.fill_diagonal(M, 0); M = M / piS[:, None]
    labS = np.full(nS, -9); labS[sidx] = B['lab']
    res = []
    for a in (0, 1):
        A = np.nonzero(labS == a)[0]
        K = M[np.ix_(A, A)].copy(); K -= np.diag(M[A].sum(1))
        ev = np.sort(-la.eigvals(K).real)
        Rf = M[np.ix_(A, A)].copy(); np.fill_diagonal(Rf, 0); np.fill_diagonal(Rf, -Rf.sum(1))
        er = np.sort(-la.eigvals(Rf).real)
        l1, l2 = ev[0], (ev[1] if len(ev) > 1 else math.inf)
        gap = er[1] if len(er) > 1 else math.inf
        # full chain killed on leaving A_a
        Af = np.nonzero(B['lab'] == a)[0]
        Kf = Q[np.ix_(Af, Af)]
        evf = np.sort(-la.eigvals(Kf).real)
        res.append(dict(a=a, l1=l1, l2=l2, t_exit=1 / l1, t_mix=1 / (l2 - l1) if l2 < math.inf else 0.0,
                        gap_reflected=gap, eps_star=l1 / gap, full_t_mix=1 / (evf[1] - evf[0]) if len(evf) > 1 else 0.0))
    tmin = 1 / max(-la.eigvals(M - np.diag(M.sum(1))).real)
    return dict(t_mix=max(r['t_mix'] for r in res), eps_star=max(r['eps_star'] for r in res), t_min=tmin,
                full_t_mix=max(r['full_t_mix'] for r in res), per_value=res)


def span_grid(thi, t0, eps, cap=400):
    """Gamma0: tau_hi (1+eps)^-i down to t0, plus t0 (top-down, so tau_hi is always sampled)."""
    n = int(math.floor(math.log(thi / t0) / math.log(1 + eps))) if thi > t0 else 0
    if n + 1 > cap:
        return sorted(set(list(np.geomspace(t0, thi, cap)) + [thi]))
    return sorted(set([thi / (1 + eps) ** i for i in range(n + 1)] + [t0]))


EXT_GATE = True   # placement (b) with F frozen is gated on the unfrozen parents given F


def tv_gate(B, F=()):
    """Sum over values f of the frozen atoms F (weight pi_r(e_F = f)) of the total variation between the laws of the
    unfrozen parents given L = 0 and given L = 1 (tie states excluded). F = () gives TV(pi_r(Y|L=0), pi_r(Y|L=1))."""
    key = ('tv', F)
    if key in B: return B[key]
    pir, lab, N = B['pir'], B['lab'], B['N']
    Y = [a for a in B['par'] if a not in F]
    cy = np.zeros(N, np.int64)
    for a in Y: cy = cy * B['sizes'][a] + B['c'][a]
    cf = np.zeros(N, np.int64)
    for a in F: cf = cf * B['sizes'][a] + B['c'][a]
    tot = 0.0
    for f in np.unique(cf):
        m = cf == f
        p0 = np.bincount(cy[m & (lab == 0)], weights=pir[m & (lab == 0)], minlength=cy.max() + 1)
        p1 = np.bincount(cy[m & (lab == 1)], weights=pir[m & (lab == 1)], minlength=cy.max() + 1)
        if p0.sum() <= 0 or p1.sum() <= 0: continue
        tot += pir[m].sum() * 0.5 * np.abs(p0 / p0.sum() - p1 / p1.sum()).sum()
    B[key] = float(tot)
    return B[key]
