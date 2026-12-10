"""The criterion on the two objects in a bowl (criterion paper, Section 8.5 and Appendix C.5): every candidate region
of one label, with the curves of every law the clauses compare.

Conventions follow dense/criterion.py and dense/holders.py: Q_r from the half rates with c_S the S-marginal of
(mu_0 + mu_1)/2; F ranges over sets of environment atoms; Q_F on (s, e_F) with weights w_f the stationary law of the
drive chain on the slice {e_F = f} with F's moves removed; Q_r^{|F} is Q_r without F's moves; the gate is the total
variation of the unfrozen parents given e_F under pi_r; P_e on the parents under pi_r; the cut law averages each side's
moves over the other side's pi-marginal; the floor D_k is read from the pi-projected chain's label mode.
Propagators: uniformization (primary, every law on a log grid at ratio 1.01 plus every grid-eps span) and Krylov
(kry.py, every law at t0 and the grid tau_hi's up to tau_hi(0.2)), for the accuracy check.

    python -m bmcrit.two_objects.criterion SETTING LABEL
writes RUN_DIR/<SETTING>_<LABEL>.json (static quantities) and .npz (curves); RUN_DIR is runs/two_objects. The
reported run's outputs are in outputs/criterion/two-objects/."""
import sys, os, json, math, itertools, time
import numpy as np, scipy.sparse as sps, scipy.sparse.linalg as sla, scipy.linalg as la
from scipy.interpolate import CubicSpline
from . import chain as BC
from .. import kry
from ..paths import run_dir
from ..npztree import save_tree

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
OUT = run_dir('two_objects')
_CHAINS = {}


def chain(setting):
    if setting not in _CHAINS:
        B = BC.build(setting); B.pop('states'); B['pi'] = BC.stationary(B['Q'])
        _CHAINS[setting] = B
    return _CHAINS[setting]


# ---------- propagators ----------
def unif(Q, V0, ts, tol=1e-14):
    """Columns of V0 are start laws; returns array [len(ts), ncols, N] is too big: returns a list of V(t)."""
    A = Q.T.tocsr(); Lam = float(max(-Q.diagonal().min(), 1e-12)) * 1.02
    V = V0.copy(); t = 0.0; out = []
    for target in ts:
        dt = target - t
        while dt > 1e-15 * max(1.0, target):
            h = min(dt, 300.0 / Lam); mu = Lam * h
            nmax = int(mu + 12 * math.sqrt(mu) + 40)
            w = math.exp(-mu); term = V; acc = w * term; cum = w
            for n in range(1, nmax + 1):
                term = term + (A @ term) / Lam
                w *= mu / n; acc = acc + w * term; cum += w
                if n > mu and 1 - cum < tol:
                    break
            V = acc; dt -= h
        t = target; out.append(V.copy())
    return out


def keeps_from(Vs, labv):
    m0 = (labv == 0); m1 = (labv == 1)
    return np.array([[V[m0, 0].sum(), V[m1, 1].sum()] for V in Vs])


def Dof(k):
    return -np.log(np.maximum(1 - k.min(1), 1e-300))


def curve(Q, V0, labv, ts):
    return Dof(keeps_from(unif(Q, V0, ts), labv))


def curve_kry(Q, V0, labv, ts):
    A = Q.T.tocsr(); ks = []
    for a in (0, 1):
        vs = kry.propagate(A, V0[:, a], ts, m=30, tol=1e-12)
        ks.append([v[labv == a].sum() for v in vs])
    return Dof(np.array(ks).T)


# ---------- chain bookkeeping ----------
class Ctx:
    def __init__(self, setting, label):
        B = chain(setting); self.B = B; self.setting = setting; self.label = label
        self.Q = B['Q']; self.N = B['N']; self.pi = B['pi']; self.c = B['c']; self.sz = B['sizes']
        self.lab = B['labs'][label]; self.K = BC.LABELS[label]
        self.stride = {}; s = 1
        for a in reversed(BC.ATOMS):
            self.stride[a] = s; s *= self.sz[a]
        mA = [self.pi[self.lab == a].sum() for a in (0, 1)]
        self.mass_pi = mA
        self.starts = [np.where(self.lab == a, self.pi, 0) / mA[a] for a in (0, 1)]
        self.V0 = np.stack(self.starts, 1)
        q = self.Q.tocoo(); k = q.row != q.col
        self.r, self.col, self.v = q.row[k], q.col[k], q.data[k]
        ch = np.full(len(self.r), -1)
        for ai, a in enumerate(BC.ATOMS):
            d = self.c[a][self.r] != self.c[a][self.col]
            assert not (d & (ch >= 0)).any(), 'joint move'
            ch[d] = ai
        assert (ch >= 0).all()
        self.chg = np.array(BC.ATOMS)[ch]

    def code(self, atoms):
        k = np.zeros(self.N, np.int64); n = 1
        for a in BC.ATOMS:
            if a in atoms:
                k = k * self.sz[a] + self.c[a]; n *= self.sz[a]
        return k, n

    def offsets(self, atoms):
        o = np.zeros(1, np.int64)
        for a in atoms:
            o = (o[:, None] + np.arange(self.sz[a])[None, :] * self.stride[a]).ravel()
        return o

    def zero(self, atoms, x):
        z = x.copy()
        for a in atoms:
            z = z - self.c[a][x] * self.stride[a]
        return z

    def averaged(self, Qrcv, mask, over, wts):
        """Replace the moves in mask by their average over the atoms 'over' with weights wts[code_over(row)],
        applied at every value of 'over'. Qrcv = (r, c, v) off-diagonal entries. Returns new (r, c, v)."""
        r, c, v = Qrcv
        ko, no = self.code(over)
        r0 = self.zero(over, r[mask]); c0 = self.zero(over, c[mask])
        key = r0 * self.N + c0
        uk, inv = np.unique(key, return_inverse=True)
        R = np.bincount(inv, weights=v[mask] * wts[ko[r[mask]]], minlength=len(uk))
        offs = self.offsets(over)
        rr = ((uk // self.N)[:, None] + offs[None, :]).ravel(); cc = ((uk % self.N)[:, None] + offs[None, :]).ravel()
        vv = np.repeat(R, len(offs))
        return (np.concatenate([r[~mask], rr]), np.concatenate([c[~mask], cc]), np.concatenate([v[~mask], vv]))


def assemble(N, rcv):
    r, c, v = rcv
    k = v > 0
    M = sps.csr_matrix((v[k], (r[k], c[k])), shape=(N, N)); M.sum_duplicates()
    return (M - sps.diags(np.asarray(M.sum(1)).ravel())).tocsr()


def stationary(Q):
    return BC.stationary(Q)


# ---------- region quantities ----------
def region_atoms(parts):
    return [a for p in parts for a in BC.PARTS[p]]


def build_region(X, parts):
    Sat = region_atoms(parts); Eat = [a for a in BC.ATOMS if a not in Sat]
    sidx, nS = X.code(Sat); eidx, nE = X.code(Eat)
    Smask = np.isin(X.chg, Sat); Emask = ~Smask
    cw = (X.starts[0] + X.starts[1]) / 2
    cS = np.bincount(sidx, weights=cw, minlength=nS); cS /= cS.sum()
    rcv = (X.r, X.col, X.v)
    Qr_rcv = X.averaged(rcv, Emask, Sat, cS) if Eat else rcv
    Qr = assemble(X.N, Qr_rcv)
    pir = stationary(Qr)
    # parents: E atoms on which some S-half rate depends; single-atom moves, so compare each S move with the
    # same move at x^{j->v}
    par = []
    rS, cS_, vS = X.r[Smask], X.col[Smask], X.v[Smask]
    Qcsr = X.Q
    for j in Eat:
        varies = False
        for val in range(X.sz[j]):
            d = (val - X.c[j][rS]) * X.stride[j]
            v2 = np.asarray(Qcsr[rS + d, cS_ + d]).ravel()
            if not np.allclose(v2, vS, rtol=1e-12, atol=1e-15):
                varies = True; break
        if varies: par.append(j)
    return dict(Sat=Sat, Eat=Eat, sidx=sidx, nS=nS, eidx=eidx, nE=nE, Smask=Smask, Emask=Emask, Qr=Qr, Qr_rcv=Qr_rcv,
                pir=pir, par=par, cS=cS)


def drive_chain(X, R):
    """E moves of Q_r at S = 0 (identical at every s): nE x nE generator and pi_E."""
    if not R['Eat']:
        return None
    r, c, v = R['Qr_rcv']
    chg = None
    zs = X.zero(R['Sat'], np.arange(X.N)) == np.arange(X.N)   # states with S atoms all 0
    eidx = R['eidx']
    # E-move entries of Q_r: rows and cols differ only in E atoms
    sd = R['sidx'][r] == R['sidx'][c]
    m = zs[r] & sd & (r != c)
    QE = sps.csr_matrix((v[m], (eidx[r[m]], eidx[c[m]])), shape=(R['nE'], R['nE'])); QE.sum_duplicates()
    # atom changed by each E move
    rep = np.zeros(R['nE'], np.int64); rep[eidx[zs]] = np.nonzero(zs)[0]
    return dict(QE=QE, rep=rep)


def slice_weights(X, R, Dr, F):
    """w over E states: stationary law of the drive chain restricted to each slice {e_F = f}, F's moves removed."""
    nE = R['nE']
    if Dr is None:
        return np.ones(1), np.zeros(1, np.int64)
    rep = Dr['rep']
    fcode = np.zeros(nE, np.int64)
    for a in F:
        fcode = fcode * X.sz[a] + X.c[a][rep]
    QE = Dr['QE'].tocoo()
    keep = np.ones(len(QE.row), bool)
    for a in F:
        keep &= X.c[a][rep[QE.row]] == X.c[a][rep[QE.col]]
    M = sps.csr_matrix((QE.data[keep], (QE.row[keep], QE.col[keep])), shape=(nE, nE))
    w = np.zeros(nE)
    for f in np.unique(fcode):
        sl = np.nonzero(fcode == f)[0]
        if len(sl) == 1:
            w[sl] = 1.0; continue
        G = M[sl][:, sl]; G = (G - sps.diags(np.asarray(G.sum(1)).ravel())).tocsr()
        w[sl] = stationary(G)
    return w, fcode


def flaw(X, R, Dr, F):
    """Q_F on (s, e_F): generator, starts, label vector."""
    w, fcode_E = slice_weights(X, R, Dr, F)
    nS = R['nS']
    fc = np.zeros(X.N, np.int64)
    for a in F:
        fc = fc * X.sz[a] + X.c[a]
    nF = int(np.prod([X.sz[a] for a in F])) if F else 1
    r, c, v = X.r[R['Smask']], X.col[R['Smask']], X.v[R['Smask']]
    e = R['eidx'][r] if R['Eat'] else np.zeros(len(r), np.int64)
    rows = fc[r] * nS + R['sidx'][r]; cols = fc[r] * nS + R['sidx'][c]
    M = sps.csr_matrix((v * w[e], (rows, cols)), shape=(nS * nF, nS * nF)); M.sum_duplicates()
    M = (M - sps.diags(np.asarray(M.sum(1)).ravel())).tocsr()
    V0 = np.stack([np.bincount(fc * nS + R['sidx'], weights=X.starts[a], minlength=nS * nF) for a in (0, 1)], 1)
    labS = np.full(nS, -9); labS[R['sidx']] = X.lab
    return M, V0, np.tile(labS, nF)


def frozen_only(X, R, F):
    r, c, v = R['Qr_rcv']
    keep = np.ones(len(r), bool)
    for a in F:
        keep &= X.c[a][r] == X.c[a][c]
    return assemble(X.N, (r[keep], c[keep], v[keep]))


def cut_laws(X, R, parts):
    """Cut laws: splits of S into S1 (with the core part) and S2 along declared parts."""
    out = {}
    others = [p for p in parts if p != X.K]
    for k in range(0, len(others)):
        for P1o in itertools.combinations(others, k):
            P1 = [X.K] + list(P1o); P2 = [p for p in others if p not in P1o]
            if not P2: continue
            a1, a2 = region_atoms(P1), region_atoms(P2)
            k1, n1 = X.code(a1); k2, n2 = X.code(a2)
            p1 = np.bincount(k1, weights=X.pi, minlength=n1); p2 = np.bincount(k2, weights=X.pi, minlength=n2)
            rcv = (X.r, X.col, X.v)
            rcv = X.averaged(rcv, np.isin(X.chg, a1), a2, p2)
            chg2 = np.array([None] * len(rcv[0]))
            # moves of S2 in the new list: recompute changed atom
            rr, cc, vv = rcv
            m2 = np.zeros(len(rr), bool)
            for a in a2:
                m2 |= X.c[a][rr] != X.c[a][cc]
            rcv = X.averaged(rcv, m2, a1, p1)
            out['+'.join(P1) + '|' + '+'.join(P2)] = assemble(X.N, rcv)
    return out


def tv_gate(X, R, F):
    pir, lab = R['pir'], X.lab
    Y = [a for a in R['par'] if a not in F]
    cy = np.zeros(X.N, np.int64)
    for a in Y: cy = cy * X.sz[a] + X.c[a]
    cf = np.zeros(X.N, np.int64)
    for a in F: cf = cf * X.sz[a] + X.c[a]
    tot = 0.0
    for f in np.unique(cf):
        m = cf == f
        p0 = np.bincount(cy[m & (lab == 0)], weights=pir[m & (lab == 0)], minlength=cy.max() + 1)
        p1 = np.bincount(cy[m & (lab == 1)], weights=pir[m & (lab == 1)], minlength=cy.max() + 1)
        if p0.sum() <= 0 or p1.sum() <= 0: continue
        tot += pir[m].sum() * 0.5 * np.abs(p0 / p0.sum() - p1 / p1.sum()).sum()
    return float(tot)


def Pe(X, R):
    k = np.zeros(X.N, np.int64)
    for a in R['par']: k = k * X.sz[a] + X.c[a]
    mu = R['pir']
    Jm = np.stack([np.bincount(k, weights=mu * (X.lab == l), minlength=k.max() + 1) for l in (0, 1)], 1)
    return float(1 - Jm.max(1).sum()), [float(mu[X.lab == a].sum()) for a in (0, 1)]


def projected(X, R):
    sidx, nS = R['sidx'], R['nS']
    Pi = sps.csr_matrix((np.ones(X.N), (np.arange(X.N), sidx)), shape=(X.N, nS))
    Qo = X.Q - sps.diags(X.Q.diagonal())
    M = (Pi.T @ sps.diags(X.pi) @ Qo @ Pi).tocsr(); M = M - sps.diags(M.diagonal())
    piS = np.asarray(Pi.T @ X.pi).ravel()
    M = (sps.diags(1 / np.maximum(piS, 1e-300)) @ M).tocsr()
    labS = np.full(nS, -9); labS[sidx] = X.lab
    return M, piS, labS


def qsd_check(X, R):
    M, piS, labS = projected(X, R)
    res = []
    for a in (0, 1):
        A = np.nonzero(labS == a)[0]
        out_rate = np.asarray(M[A].sum(1)).ravel()
        K = (M[A][:, A] - sps.diags(out_rate)).toarray()
        Rf = M[A][:, A].toarray(); np.fill_diagonal(Rf, 0); np.fill_diagonal(Rf, -Rf.sum(1))
        ev = np.sort(-la.eigvals(K).real); er = np.sort(-la.eigvals(Rf).real)
        l1 = ev[0]; l2 = ev[1] if len(ev) > 1 else math.inf; gap = er[1] if len(er) > 1 else math.inf
        res.append(dict(a=a, n=len(A), l1=float(l1), l2=float(l2), t_exit=float(1 / l1),
                        t_mix=float(1 / (l2 - l1)) if l2 < math.inf else 0.0, gap_reflected=float(gap),
                        eps_star=float(l1 / gap)))
    G = M - sps.diags(np.asarray(M.sum(1)).ravel())
    if R['nS'] <= 3000:
        evall = -la.eigvals(G.toarray()).real
    else:
        evall = -sla.eigs(G.tocsc(), k=6, which='LM', return_eigenvectors=False).real
    tmin = float(1 / max(evall))
    tmix = max(r['t_mix'] for r in res)
    return dict(t_mix=tmix, eps_star=max(r['eps_star'] for r in res), t_min=tmin, per_value=res,
                edge=tmix if tmix > 0 else tmin)


def floor_Dk(X, R, rel=1e-3):
    """floor: label mode of the pi-projected chain (largest pi-weighted correlation with the label indicator),
    t_f the next distinct faster relaxation time."""
    M, piS, labS = projected(X, R)
    G = M - sps.diags(np.asarray(M.sum(1)).ravel())
    nS = R['nS']
    if nS <= 3000:
        w, V = la.eig(G.toarray())
    else:
        w, V = sla.eigs(G.tocsc(), k=24, sigma=-1e-9, which='LM')
    o = np.argsort(-w.real); w, V = w[o], V[:, o]
    pw = piS / piS.sum(); l = (labS == 1).astype(float); l = l - pw @ l; ln = np.sqrt(pw @ (l * l))
    sc = []
    for j in range(1, len(w)):
        f = V[:, j] - pw @ V[:, j]
        sc.append(float(abs(pw @ (np.conj(f) * l)) / max(np.sqrt(pw @ np.abs(f) ** 2) * ln, 1e-300)))
    t = 1 / np.maximum(-w.real[1:], 1e-300); sc = np.array(sc)
    j = int(np.argmax(sc)); tL = t[j]; fast = [x for x in t[j + 1:] if x < tL * (1 - rel)]
    tf = fast[0] if fast else float('nan')
    return dict(t_L=float(tL), t_f=float(tf), D_k=float(math.log(tL / tf)) if np.isfinite(tf) else 0.0,
                label_score=float(sc[j]), n_modes=len(w))


def span_grid(thi, t0, eps, cap=400):
    n = int(math.floor(math.log(thi / t0) / math.log(1 + eps))) if thi > t0 else 0
    if n + 1 > cap:
        return sorted(set(list(np.geomspace(t0, thi, cap)) + [thi]))
    return sorted(set([thi / (1 + eps) ** i for i in range(n + 1)] + [t0]))


def all_regions(K):
    others = [p for p in BC.PARTS if p != K]
    return [[K] + list(c) for k in range(len(others) + 1) for c in itertools.combinations(others, k)]


def main(setting, label):
    t00 = time.time()
    X = Ctx(setting, label)
    mmin = min(X.mass_pi)
    eps_max = min(float(os.environ.get('BB_EPSMAX', 0.499)), mmin * (1 - 1e-6))
    # D_cl on a log grid until it falls below ln(1/eps_max)
    ts = [1e-3]
    while True:
        ts.append(ts[-1] * 1.01)
        if ts[-1] > 1e8: break
    ts = np.array(ts)
    A = X.Q.T.tocsr()
    # propagate incrementally in chunks to stop early
    D = []; T = []; V = X.V0.copy(); tprev = 0.0
    for i in range(0, len(ts), 200):
        chunk = ts[i:i + 200]
        Vs = unif(X.Q, V, list(chunk - tprev))
        V = Vs[-1]; tprev = chunk[-1]
        D.extend(Dof(keeps_from(Vs, X.lab))); T.extend(chunk)
        if D[-1] < math.log(1 / eps_max) - 0.01:
            break
    T = np.array(T); D = np.array(D)
    cs = CubicSpline(np.log(T), D)
    def thi_of(e):
        tgt = math.log(1 / e)
        i = next((j for j in range(len(T)) if D[j] < tgt), None)
        if i is None or i == 0: return float('nan')
        a, b = math.log(T[i - 1]), math.log(T[i])
        for _ in range(80):
            m = (a + b) / 2
            if cs(m) >= tgt: a = m
            else: b = m
        return math.exp(a)
    thi = {e: thi_of(e) for e in GRID}
    thi_max = thi_of(eps_max)
    print('tau_hi', thi, 'max', thi_max, round(time.time() - t00), flush=True)
    stat = dict(setting=setting, label=label, mass_pi=X.mass_pi, eps_max=eps_max, tau_hi=thi, tau_hi_max=thi_max,
                regions={})
    curves = dict(T_cl=T, D_cl=D)
    for parts in all_regions(X.K):
        t1 = time.time(); rn = '+'.join(parts)
        R = build_region(X, parts)
        q = qsd_check(X, R); fl = floor_Dk(X, R)
        t0 = q['edge']
        pe, mass_r = Pe(X, R)
        Fs = [F for k in range(len(R['Eat']) + 1) for F in itertools.combinations(R['Eat'], k)]
        tv = {'+'.join(F) or '-': tv_gate(X, R, F) for F in Fs}
        st = dict(parts=parts, atoms=R['Sat'], env=R['Eat'], parents=R['par'], qsd=q, floor=fl, edge=t0, P_e=pe,
                  mass_r=mass_r, TV=tv)
        # time list: log grid from t0 to tau_hi(eps_max) plus every grid-eps span
        tl = []
        if math.isfinite(thi_max) and thi_max > t0:
            n = int(math.ceil(math.log(thi_max / t0) / math.log(1.01)))
            tl = list(t0 * 1.01 ** np.arange(n + 1))
        g0s = {}
        for e in GRID:
            if math.isfinite(thi[e]) and thi[e] >= t0 and mmin > e:
                g0s[e] = span_grid(thi[e], t0, e); tl += g0s[e]
        tl = np.array(sorted(set(tl)))
        st['n_times'] = len(tl)
        cv = dict(t=tl)
        # Krylov check times: t0 and tau_hi(eps) for grid eps up to 0.2
        kt = sorted(set([t0] + [thi[e] for e in g0s]))
        kt = [t for t in kt if t in set(tl)]
        st['kry_t'] = kt
        laws = {}
        if len(tl):
            laws['cl'] = (X.Q, X.V0, X.lab)
            laws['r'] = (R['Qr'], X.V0, X.lab)
            Dr = drive_chain(X, R)
            for F in Fs:
                laws['F:' + ('+'.join(F) or '-')] = flaw(X, R, Dr, F)
                if 0 < len(F) < len(R['Eat']):
                    laws['frz:' + '+'.join(F)] = (frozen_only(X, R, F), X.V0, X.lab)
            for k, Qc in cut_laws(X, R, parts).items():
                laws['cut:' + k] = (Qc, X.V0, X.lab)
            for k, (Qm, V0, lv) in laws.items():
                cv[k] = curve(Qm, V0, lv, list(tl))
                cv['kry_' + k] = curve_kry(Qm, V0, lv, kt) if kt else np.array([])
        st['laws'] = list(laws)
        st['sec'] = round(time.time() - t1, 1)
        stat['regions'][rn] = st
        curves[rn] = cv
        print(rn, 'laws', len(laws), 'times', len(tl), 'sec', st['sec'], flush=True)
        os.makedirs(OUT, exist_ok=True)
        save_tree(curves, os.path.join(OUT, '%s_%s.npz' % (setting, label)))
        json.dump(stat, open(os.path.join(OUT, '%s_%s.json' % (setting, label)), 'w'), default=float)
    print('done', round(time.time() - t00), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
