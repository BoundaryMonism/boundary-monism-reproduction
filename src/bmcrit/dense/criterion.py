"""The criterion on small chains held as dense matrices: the designed cases, the holder cases, and the laws the
textbook, grain and disjointness engines compare.

Band: tau_hi is the first crossing of D_cl = ln(1/eps); the candidate spans Gamma0 run from tau_hi down by factors
(1+eps) to the lower edge t0; the drive test places the drive at each span by comparing D under Q_r with D under the
drive laws (a set F of environment atoms frozen, the rest averaged over their stationary law given F), or lets the
label place itself (a plateau of D(Q_r) against ln(tau_hi / tau), gated on the parents' total variation); tau_lo is
the smallest span from which one placement holds at every span up to tau_hi. Own return: Delta_law <= ln(1+eps) on
Gamma0. Copy test: Bayes error on the parents under pi_r, with the non-degeneracy guard. Interaction is evaluated
by the engines that use these laws, not here. Own return is read through the larger leak; every label these
functions are used on is symmetric or has Q_r = Q, where that reading equals the per-value one
(outputs/criterion/per-value-evaluation/local.*.json).

Module flags (USE_EXPM, ExpmSpec, stat_limit, FLaw.keep) select numerics; set them only through numerics(), which
restores them, so that callers in one process do not change each other's results.

    run_designed()   every designed row at the grid tolerances, with admission intervals"""
import sys, json, math, itertools, contextlib
import numpy as np, scipy.linalg as la
from . import rows as R

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]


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


@contextlib.contextmanager
def numerics(**patches):
    """Temporarily set module-level numerics: numerics(USE_EXPM=True), numerics(stat_limit=f), ... Names may also be
    'FLaw.keep'. Restores every value on exit."""
    mod = sys.modules[__name__]; old = {}
    try:
        for k, v in patches.items():
            obj, name = (FLaw, 'keep') if k == 'FLaw.keep' else (mod, k)
            old[k] = (obj, name, getattr(obj, name)); setattr(obj, name, v)
        yield
    finally:
        for obj, name, v in old.values(): setattr(obj, name, v)


def build(src, case, region):
    _CACHE.clear()
    B = R.build(src, case, region)
    B['Qr_reservoir'] = B['Qr']
    B['Qr'] = replaced_law(B)
    B['pir'] = R.stationary(B['Qr']); B['spR'] = R.Spec(B['Qr']); B['rev'] = R.reversible(B['Qr'], B['pir'])
    return B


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
    piE = R.stationary(QE) if nE > 1 else np.ones(1)
    return dict(QE=QE, eidx=eidx, nE=nE, vals=vals, piE=piE)


class ExpmSpec:
    """Drop-in for rows.Spec using scipy.linalg.expm (for chains whose eigenvectors are ill-conditioned)."""
    def __init__(self, Q):
        self.Q = Q; self.cache = {}

    def prop(self, mu, f, t):
        k = round(math.log(t), 12) if t > 0 else -1e9
        if k not in self.cache:
            self.cache[k] = la.expm(self.Q * t)
        return float(mu @ self.cache[k] @ f)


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


def frozen_only(B, F):
    """Q_r with every move that changes an atom of F removed: F held at its starting value, the rest of the chain
    (S and the other environment atoms) as under Q_r."""
    Qr = B['Qr'].copy()
    if F:
        ch = np.zeros_like(Qr, dtype=bool)
        for a in F:
            v = B['c'][a]
            ch |= v[:, None] != v[None, :]
        Qr[ch] = 0.0
        np.fill_diagonal(Qr, 0); np.fill_diagonal(Qr, -Qr.sum(1))
    return Qr


def flaws(B):
    Dr = drive(B)
    out = {}
    for r in range(len(B['Env']) + 1):
        for F in itertools.combinations(B['Env'], r):
            out[F] = FLaw(B, Dr, F)
    return out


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


_CACHE = {}


class FastClosure:
    """D(t) for a rows.Spec with the start and label vectors folded into one coefficient vector per value."""
    def __init__(self, sp_, starts, lab):
        self.lam = sp_.lam
        self.coef = [(starts[a] @ sp_.R) * (sp_.L @ (lab == a).astype(float)) for a in (0, 1)]

    def __call__(self, t):
        k = [float((c * np.exp(self.lam * t)).sum().real) for c in self.coef]
        return -math.log(max(1 - min(k), 1e-300))


def fast(B):
    if 'fcl' not in B and isinstance(B['spQ'], R.Spec):
        B['fcl'] = FastClosure(B['spQ'], B['starts'], B['lab']); B['fr'] = FastClosure(B['spR'], B['starts'], B['lab'])


def Dval(B, key, t):
    k = (id(B), key, round(math.log(t), 12))
    if k not in _CACHE:
        fast(B)
        if key == 'cl':
            _CACHE[k] = B['fcl'](t) if 'fcl' in B else R.closure(B['spQ'], B['starts'], B['lab'], t)
        elif key == 'r':
            _CACHE[k] = B['fr'](t) if 'fr' in B else R.closure(B['spR'], B['starts'], B['lab'], t)
        elif isinstance(key, tuple) and len(key) == 2 and key[0] == 'frz':
            fz = B.setdefault('frz', {})
            if key[1] not in fz:
                Qf = frozen_only(B, key[1])
                fz[key[1]] = FastClosure(R.Spec(Qf), B['starts'], B['lab']) if not USE_EXPM else ExpmSpec(Qf)
            f = fz[key[1]]
            _CACHE[k] = f(t) if isinstance(f, FastClosure) else R.closure(f, B['starts'], B['lab'], t)
        else:
            _CACHE[k] = B['FL'][key].D(t)
    return _CACHE[k]


def tau_hi(B, eps):
    k = (id(B), 'thi', eps)
    if k not in _CACHE:
        fast(B)
        f = B['fcl'] if 'fcl' in B else (lambda t: R.closure(B['spQ'], B['starts'], B['lab'], t))
        _CACHE[k] = R.first_crossing(f, math.log(1 / eps))
    return _CACHE[k]


def span_grid(thi, t0, eps, cap=400):
    """Gamma0: tau_hi (1+eps)^-i down to t0, plus t0 (top-down, so tau_hi is always sampled)."""
    n = int(math.floor(math.log(thi / t0) / math.log(1 + eps))) if thi > t0 else 0
    if n + 1 > cap:
        return sorted(set(list(np.geomspace(t0, thi, cap)) + [thi]))
    return sorted(set([thi / (1 + eps) ** i for i in range(n + 1)] + [t0]))


EXT_GATE = True   # (b_F): label placement with F frozen, gated on the unfrozen parents given F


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


def evaluate(B, eps, t0):
    """Clauses at eps. Placements at a span: ('F', F) drive placed by F (both conditions of a);
    ('L', F) the label placing itself (plateau of l(tau)/tau against tau_hi) with F frozen (frozen-only condition for
    F != ()) and the TV gate on the unfrozen parents given F. Own return on all of Gamma0 from t0."""
    FL = B['FL']
    thi = tau_hi(B, eps)
    pe, mass_r = B['Pe_r']
    nd_pi = min(B['pi'][B['lab'] == a].sum() for a in (0, 1)) > eps
    held = min(mass_r) > eps and pe <= eps
    out = dict(eps=eps, tau_hi=thi, edge=t0, P_e=pe, nondeg=nd_pi, held=held, band=None, F=None, R4p=None,
               dlaw_range=None, placed_top=None, TV=tv_gate(B))
    tol = math.log(1 + eps)
    if not nd_pi:
        out['admitted'] = False; out['why'] = 'degenerate'; return out
    if not (math.isfinite(thi) and thi >= t0):
        out['admitted'] = False; out['why'] = 'tau_hi < edge'; return out
    g0 = span_grid(thi, t0, eps)
    dr = np.array([Dval(B, 'r', t) for t in g0])
    dl0 = [Dval(B, 'cl', t) - Dval(B, 'r', t) for t in g0]
    out['R4p'] = bool(max(dl0) <= tol); out['dlaw_range'] = [min(dl0), max(dl0)]
    lg = np.log(np.array(g0))
    plateau = np.abs((dr - dr[-1]) - (np.log(thi) - lg)) <= tol
    frz_ok = {(): np.ones(len(g0), bool)}
    for F in FL:
        if 0 < len(F) < len(B['Env']):
            frz_ok[F] = np.abs(dr - np.array([Dval(B, ('frz', F), t) for t in g0])) <= tol
    frz_ok[tuple(B['Env'])] = np.abs(dr - np.array([Dval(B, tuple(B['Env']), t) for t in g0])) <= tol
    cands = {}
    for F in FL:
        ok = np.abs(dr - np.array([Dval(B, F, t) for t in g0])) <= tol
        if 0 < len(F) < len(B['Env']): ok &= frz_ok[F]
        cands[('F', F)] = ok
        if F == () or EXT_GATE:
            if tv_gate(B, F) <= eps:
                cands[('L', F)] = plateau & frz_ok.get(F, np.ones(len(g0), bool))
    def npar(k): return len([a for a in k[1] if a in B['par']])
    best = None; per = {}
    for k, ok in cands.items():
        if not ok[-1]: continue
        i = len(g0) - 1
        while i > 0 and ok[i - 1]: i -= 1
        per[k[0] + ':' + ('+'.join(k[1]) or '-')] = g0[i]
        rank = (g0[i], npar(k), 0 if k[0] == 'L' else 1, len(k[1]))
        if best is None or rank < best[0]: best = (rank, k)
    out['placed_top'] = best is not None; out['tau_lo_by'] = per
    if best is None:
        out['admitted'] = False; out['why'] = 'own return' if not out['R4p'] else 'no placement at tau_hi'
        out['top_gaps'] = {('+'.join(F) or '-'): Dval(B, F, thi) - dr[-1] for F in FL}
        return out
    lo = best[0][0]; kind, F = best[1]
    out.update(band=[lo, thi], placement=kind, F=list(F), conditions=[a for a in F if a in B['par']],
               n_spans=len([t for t in g0 if t >= lo]))
    out['admitted'] = bool(out['R4p'] and not held)
    out['why'] = 'admitted' if out['admitted'] else ('own return' if not out['R4p'] else 'held')
    return out


def interval(B, t0, lo=0.005, hi=0.499, n=120):
    es = np.geomspace(lo, hi, n)
    adm = [evaluate(B, e, t0)['admitted'] for e in es]
    segs = []
    def bis(a, b, want_a):
        for _ in range(25):
            m = math.sqrt(a * b)
            if evaluate(B, m, t0)['admitted'] == want_a: a = m
            else: b = m
        return a, b
    for i in range(n):
        if adm[i] and (i == 0 or not adm[i - 1]):
            start = es[0] if i == 0 else bis(es[i - 1], es[i], False)[1]
        if adm[i] and (i == n - 1 or not adm[i + 1]):
            end = es[-1] if i == n - 1 else bis(es[i], es[i + 1], True)[0]
            segs.append([float(start), float(end)])
    return segs


def run_designed(epss=None, intervals=True, rows=None):
    """Every designed row (rows.ROWS): verdicts at epss (default the grid), the lower edge t0, the copy test's P_e
    under pi, the entry tolerance e^{-D_cl(t0)} and the admission interval on [0.005, 0.499). Returns a list of
    records, one per row, in the form of the stored designed-rows output."""
    epss = epss or GRID; out = []
    for src, case, region, truth in (rows or R.ROWS):
        B = build(src, case, region)
        rec = R.REC.get((case, region)); tf = rec['t_fast']
        B['FL'] = flaws(B); B['Pe_r'] = R.Pe(B, B['pir'])
        q = qsd_check(B)
        t0 = q['t_mix'] if q['t_mix'] > 0 else q['t_min']
        spRes = R.Spec(B['Qr_reservoir'])
        lawchk = max(abs(R.closure(B['spR'], B['starts'], B['lab'], t) - R.closure(spRes, B['starts'], B['lab'], t))
                     for t in rec['lags'])
        res = dict(case=case, region=region, truth=truth, parents=B['par'], env=B['Env'], t_f=tf, t_L=rec['t_slow'],
                   qsd=q, edge=t0, law_vs_reservoir=lawchk, P_e_pi=R.Pe(B, B['pi'])[0],
                   eps_entry=math.exp(-R.closure(B['spQ'], B['starts'], B['lab'], t0)),
                   eps_entry_tf=math.exp(-R.closure(B['spQ'], B['starts'], B['lab'], tf)),
                   by_eps=[evaluate(B, e, t0) for e in epss])
        if intervals:
            res['admission_intervals'] = interval(B, t0)
        out.append(json.loads(json.dumps(res, default=float)))
    return out


if __name__ == '__main__':
    for r in run_designed([float(x) for x in sys.argv[1:]] or None, intervals=len(sys.argv) == 1):
        print(json.dumps(r))
