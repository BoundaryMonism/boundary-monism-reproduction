"""The criterion on one region of a large sparse chain whose atoms are declared by a Layout (one per model: the
regulator, the regulator with two self-records, the redundancy model), read through the larger leak; engine.py reads
own return and interaction value by value from the same propagations. Every atom is its own part, and the label's core
is one part. The replaced law is built from half rates: a move contributes its rate to the region's half and to the
environment's half, so joint moves (a refresh of Y that also moves a self-record) are split across the boundary.

Steps (per region S and tolerance eps):
  tau_hi(eps)          band top, from D_cl on a geometric grid (ratio 1.01), cubic spline in ln t, bisection, then two
                       secant refinements with exact closures.
  t_mix, eps*_R        lower edge, on the region's pi-projected chain killed on leaving A_a (dense eigenvalues).
  floor D_k            label window of the projected chain.
  parents              on the S-half rates.
  Q_r^S                replaced law, with c_S the S-marginal of (mu_0 + mu_1)/2.
  P_e, mass under pi_r copy test.
  Q_F, Q_r^{|F}, TV_F  drive laws, placements (a) and (b), tie rule.
  Delta_law            own return on Gamma^0; delta (cut law) on the band for interaction; admission.

Cut law: a move that changes both sides of a split is split into one half move per group it changes (side 1, side 2
and, if it changes, the environment), each changing that group's atoms alone and carrying the full rate, as the half
rates split a move across the region's boundary; a move changing one side and the environment stays joint. In the
regulator and the redundancy model no move changes both sides and the environment, so there the construction is the
earlier one, which split a move changing both sides into its two half moves."""
import itertools, math, time
import numpy as np, scipy.sparse as sp, scipy.linalg as la, scipy.sparse.linalg as sla
from scipy.interpolate import CubicSpline
from . import kry
from .linalg import closures, Dexp, keeps_krylov, stationary

class Layout:
    """A model's atoms in state order, its part names (part -> atom; every atom its own part) and the label's core part."""
    def __init__(self, atoms, part, core):
        self.atoms = list(atoms); self.part = dict(part); self.name = {v: k for k, v in self.part.items()}; self.core = core


def code(G, atoms, layout):
    c = np.zeros(G.shape[1], np.int64)
    for a in atoms:
        k = layout.atoms.index(a); c = c * (int(G[k].max()) + 1) + G[k]
    u, inv = np.unique(c, return_inverse=True)
    return inv, len(u)


def offdiag(Q):
    c = Q.tocoo(); m = (c.row != c.col) & (c.data != 0)
    return c.row[m], c.col[m], c.data[m]


def assemble(N, r, c, v):
    M = sp.csr_matrix((v, (r, c)), shape=(N, N)); M.sum_duplicates(); M = M - sp.diags(M.diagonal())
    return (M - sp.diags(np.asarray(M.sum(1)).ravel())).tocsr()


def span_grid(thi, t0, eps, cap=400):
    """Gamma^0, the candidate spans: tau_hi (1+eps)^-i down to t0, plus t0; geometric with cap points when longer"""
    if not (thi >= t0 > 0): return []
    n = int(math.floor(math.log(thi / t0) / math.log(1 + eps)))
    if n + 1 > cap:
        return sorted(set(list(np.geomspace(t0, thi, cap)) + [thi]))
    return sorted(set([thi / (1 + eps) ** i for i in range(n + 1)] + [t0]))


def key(t): return '%.10e' % t


def tau_hi(Q, lab, starts, eps_list, tmin=0.1, tmax=2000.0, ratio=1.01, chunk=None):
    """Band top: first crossing of ln(1/eps) by D_cl. Grid ratio 1.01 from tmin, stopped once below ln(1/min eps)...
    propagated in blocks so the grid stops when D_cl has fallen below the smallest target."""
    target_min = math.log(1 / max(eps_list))
    A = Q.T.tocsr(); ts = []; D = []; v = [s.copy() for s in starts]; t = 0.0; tn = tmin
    while tn <= tmax:
        blk = [tn * ratio ** i for i in range(25)]
        res = [kry.propagate(A, v[a], [b - t for b in blk], m=40, tol=1e-11) for a in (0, 1)]
        for j, b in enumerate(blk):
            kp = [res[a][j][lab == a].sum() for a in (0, 1)]
            ts.append(b); D.append(-math.log(max(1 - min(kp), 1e-300)))
        v = [res[a][-1] for a in (0, 1)]; t = blk[-1]; tn = blk[-1] * ratio
        if D[-1] < target_min: break
    ts = np.array(ts); D = np.array(D); lt = np.log(ts); cs = CubicSpline(lt, D)
    out = {}

    def exact(tt):
        kp = keeps_krylov(Q, lab, starts, [tt]); return float(Dexp(kp)[0])
    for e in eps_list:
        tg = math.log(1 / e)
        i = next((j for j in range(len(ts)) if D[j] < tg), None)
        if i is None: out[str(e)] = None; continue
        if i == 0: out[str(e)] = 0.0; continue
        a_, b_ = lt[i - 1], lt[i]
        for _ in range(80):
            m = (a_ + b_) / 2
            if cs(m) >= tg: a_ = m
            else: b_ = m
        x = a_; fx = exact(math.exp(x)) - tg
        x1 = x + 1e-3; f1 = exact(math.exp(x1)) - tg
        for _ in range(2):
            if f1 == fx: break
            x2 = x1 - f1 * (x1 - x) / (f1 - fx); x, fx = x1, f1; x1 = x2; f1 = exact(math.exp(x1)) - tg
        out[str(e)] = float(math.exp(x1)); out['resid_' + str(e)] = float(f1)
    return out, dict(ts=ts.tolist(), D=D.tolist())


class Region:
    def __init__(self, Q, G, lab, pi, parts, layout):
        self.lay = layout
        self.Q, self.G, self.lab, self.pi = Q, G, lab, pi
        self.parts = list(parts); self.Sat = [self.lay.part[p] for p in parts]
        self.Eat = [a for a in self.lay.atoms if a not in self.Sat and len(np.unique(G[self.lay.atoms.index(a)])) > 0]
        self.N = Q.shape[0]
        self.iS, self.nS = code(G, self.Sat, self.lay); self.iE, self.nE = code(G, self.Eat, self.lay)
        self.starts = [np.where(lab == a, pi, 0) / pi[lab == a].sum() for a in (0, 1)]
        self.r, self.c, self.v = offdiag(Q)
        idx = np.full((self.nS, self.nE), -1, np.int64); idx[self.iS, self.iE] = np.arange(self.N); self.idx = idx
        self._Qr = None

    # ---- replaced law from half rates
    def replaced(self):
        if self._Qr is not None: return self._Qr
        r, c, v, iS, iE, idx = self.r, self.c, self.v, self.iS, self.iE, self.idx
        cw = (self.starts[0] + self.starts[1]) / 2
        cS = np.bincount(iS, weights=cw, minlength=self.nS); cS /= cS.sum()
        mS = iS[r] != iS[c]; mE = iE[r] != iE[c]
        tS = idx[iS[c[mS]], iE[r[mS]]]
        assert (tS >= 0).all(), 'S-half target missing'
        kk = iE[r[mE]] * self.nE + iE[c[mE]]
        uk, inv = np.unique(kk, return_inverse=True)
        R = np.bincount(inv, weights=v[mE] * cS[iS[r[mE]]], minlength=len(uk))
        er, ec = uk // self.nE, uk % self.nE
        src = idx[:, er].T.ravel(); dst = idx[:, ec].T.ravel(); val = np.repeat(R, self.nS)
        ok = (src >= 0) & (dst >= 0)
        self.cS = cS
        self._Qr = assemble(self.N, np.concatenate([r[mS], src[ok]]), np.concatenate([tS, dst[ok]]),
                            np.concatenate([v[mS], val[ok]]))
        return self._Qr

    # ---- parents on S-half rates
    def parents(self):
        r, c, v, iS = self.r, self.c, self.v, self.iS
        mS = iS[r] != iS[c]
        kk = r[mS].astype(np.int64) * self.nS + iS[c[mS]]
        uk, inv = np.unique(kk, return_inverse=True)
        rate = np.bincount(inv, weights=v[mS], minlength=len(uk)); src = uk // self.nS; tgt = uk % self.nS
        par = []
        for a in self.Eat:
            other = [b for b in self.lay.atoms if b != a]
            ro, no = code(self.G, other, self.lay)
            cnt_rest = np.bincount(ro, minlength=no)
            g = ro[src] * self.nS + tgt
            ug, gi, gc = np.unique(g, return_inverse=True, return_counts=True)
            vmin = np.full(len(ug), np.inf); vmax = np.zeros(len(ug))
            np.minimum.at(vmin, gi, rate); np.maximum.at(vmax, gi, rate)
            varies = ((vmax - vmin) > 1e-12 * np.maximum(1, vmax)).any() or (gc < cnt_rest[ug // self.nS]).any()
            if varies: par.append(self.lay.name[a])
        return par

    # ---- lower edge t_mix, eps*_R; floor
    def projected(self):
        Pm = sp.csr_matrix((np.ones(self.N), (np.arange(self.N), self.iS)), shape=(self.N, self.nS))
        Qo = self.Q - sp.diags(self.Q.diagonal())
        M = (Pm.T @ sp.diags(self.pi) @ Qo @ Pm).toarray(); np.fill_diagonal(M, 0)
        piS = np.asarray(Pm.T @ self.pi).ravel(); M = M / np.maximum(piS, 1e-300)[:, None]
        labS = np.zeros(self.nS, int); labS[self.iS] = self.lab
        return M, piS, labS

    def edge(self):
        M, piS, labS = self.projected(); res = []
        for a in (0, 1):
            A = np.nonzero(labS == a)[0]; out = M[A].sum(1)
            K = M[np.ix_(A, A)].copy(); Rf = K.copy()
            np.fill_diagonal(K, 0); np.fill_diagonal(K, -out)
            np.fill_diagonal(Rf, 0); np.fill_diagonal(Rf, -Rf.sum(1))
            ev = np.sort(-la.eigvals(K).real); er = np.sort(-la.eigvals(Rf).real)
            l1 = ev[0]; l2 = ev[1] if len(ev) > 1 else math.inf; gap = er[1] if len(er) > 1 else math.inf
            res.append(dict(a=a, n=len(A), l1=float(l1), l2=float(l2), t_mix=(1 / (l2 - l1) if l2 < math.inf else 0.0),
                            eps_star=float(l1 / gap)))
        tm = max(r_['t_mix'] for r_ in res)
        if tm == 0.0:  # every A_a a single state: the projected chain's fastest relaxation time
            Mf = M.copy(); np.fill_diagonal(Mf, 0); np.fill_diagonal(Mf, -Mf.sum(1))
            tm = float(1 / np.max(-la.eigvals(Mf).real))
        # floor: label window
        Mf = M.copy(); np.fill_diagonal(Mf, 0); np.fill_diagonal(Mf, -Mf.sum(1))
        w, V = la.eig(Mf); o = np.argsort(-w.real); w, V = w[o], V[:, o]
        pw = piS / piS.sum(); l = labS.astype(float) - pw @ labS; ln = math.sqrt(pw @ (l * l))
        t = 1 / np.maximum(-w.real[1:], 1e-300); sc = []
        for j in range(1, len(w)):
            f = V[:, j] - pw @ V[:, j]
            sc.append(float(abs(pw @ (np.conj(f) * l)) / max(math.sqrt(pw @ np.abs(f) ** 2) * ln, 1e-300)))
        sc = np.array(sc); j = int(np.argmax(sc)); tL = t[j]
        fast = [x for x in t[j + 1:] if x < tL * (1 - 1e-3)]
        Dk = math.log(tL / fast[0]) if fast else math.inf
        return dict(t_mix=float(tm), eps_star=max(r_['eps_star'] for r_ in res), per_value=res, D_k=float(Dk),
                    t_L=float(tL), t_f=float(fast[0]) if fast else None,
                    mass_pi_min=float(min(self.pi[self.lab == a].sum() for a in (0, 1))))

    # ---- copy test
    def held(self, pir, par):
        cy, ny = code(self.G, [self.lay.part[p] for p in par], self.lay) if par else (np.zeros(self.N, np.int64), 1)
        J = np.stack([np.bincount(cy, weights=pir * (self.lab == l), minlength=ny) for l in (0, 1)], 1)
        return float(1 - J.max(1).sum()), float(min(pir[self.lab == a].sum() for a in (0, 1)))

    # ---- drive chain and drive laws
    def drive(self):
        Qr = self.replaced(); r, c, v = offdiag(Qr)
        s0 = self.iS[0]
        sel = (self.iS[r] == self.iS[c]) & (self.iS[r] == s0)
        QE = np.zeros((self.nE, self.nE)); np.add.at(QE, (self.iE[r[sel]], self.iE[c[sel]]), v[sel])
        np.fill_diagonal(QE, 0); np.fill_diagonal(QE, -QE.sum(1))
        w, V = la.eig(QE.T); piE = np.abs(V[:, np.argmin(abs(w))].real); piE /= piE.sum()
        rep = np.zeros(self.nE, np.int64); rep[self.iE] = np.arange(self.N)
        self.QE, self.piE, self.Erep = QE, piE, rep
        return QE, piE

    def F_law_closures(self, F, ts):
        """D(t; Q_F) at spans ts for frozen atom set F (atom names)."""
        if not hasattr(self, 'QE'): self.drive()
        QE, piE = self.QE, self.piE
        fcode = np.zeros(self.nE, np.int64)
        for a in F:
            k = self.lay.atoms.index(a); fcode = fcode * (int(self.G[k].max()) + 1) + self.G[k][self.Erep]
        uf = np.unique(fcode)
        mS = self.iS[self.r] != self.iS[self.c]
        Srow, Scol, Sval, Se = self.iS[self.r[mS]], self.iS[self.c[mS]], self.v[mS], self.iE[self.r[mS]]
        labS = np.zeros(self.nS, int); labS[self.iS] = self.lab
        keep = np.zeros((2, len(ts)))
        for f in uf:
            sl = np.nonzero(fcode == f)[0]
            if len(sl) == 1:
                w = np.ones(1)
            else:
                Mx = QE[np.ix_(sl, sl)].copy(); np.fill_diagonal(Mx, 0); np.fill_diagonal(Mx, -Mx.sum(1))
                ww, VV = la.eig(Mx.T); VVi = la.inv(VV); z = np.abs(ww) < 1e-10
                p0 = piE[sl] / piE[sl].sum(); lim = np.maximum((VV[:, z] @ (VVi[z, :] @ p0)).real, 0)
                w = lim / lim.sum()
            wf = np.zeros(self.nE); wf[sl] = w
            m = np.isin(Se, sl)
            Gf = sp.csr_matrix((Sval[m] * wf[Se[m]], (Srow[m], Scol[m])), shape=(self.nS, self.nS))
            Gf = (Gf - sp.diags(np.asarray(Gf.sum(1)).ravel())).tocsr()
            selx = np.isin(self.iE, sl)
            mus = [np.bincount(self.iS[selx], weights=self.starts[a][selx], minlength=self.nS) for a in (0, 1)]
            A = Gf.T.tocsr()
            for a in (0, 1):
                if mus[a].sum() <= 0: continue
                if self.nS <= 400:
                    Gd = Gf.toarray(); prev = 0.0; vv = mus[a].copy()
                    for j, t in enumerate(ts):
                        vv = vv @ la.expm(Gd * (t - prev)); prev = t; keep[a, j] += float(vv[labS == a].sum())
                else:
                    vs = kry.propagate(A, mus[a], ts, m=40, tol=1e-11)
                    keep[a] += np.array([vx[labS == a].sum() for vx in vs])
        return Dexp(keep)

    def frozen_only(self, F):
        Qr = self.replaced(); r, c, v = offdiag(Qr); keep = np.ones(len(r), bool)
        for a in F:
            k = self.lay.atoms.index(a); keep &= self.G[k][r] == self.G[k][c]
        return assemble(self.N, r[keep], c[keep], v[keep])

    def tv_gate(self, pir, par, F):
        rest = [p for p in par if self.lay.part[p] not in F]
        cy, ny = code(self.G, [self.lay.part[p] for p in rest], self.lay) if rest else (np.zeros(self.N, np.int64), 1)
        cf, nf = code(self.G, list(F), self.lay) if F else (np.zeros(self.N, np.int64), 1)
        tot = 0.0
        for f in range(nf):
            m = cf == f
            p0 = np.bincount(cy[m & (self.lab == 0)], weights=pir[m & (self.lab == 0)], minlength=ny)
            p1 = np.bincount(cy[m & (self.lab == 1)], weights=pir[m & (self.lab == 1)], minlength=ny)
            if p0.sum() <= 0 or p1.sum() <= 0: continue
            tot += pir[m].sum() * 0.5 * np.abs(p0 / p0.sum() - p1 / p1.sum()).sum()
        return float(tot)

    # ---- cut law
    def cut_laws(self):
        if len(self.parts) < 2: return {}
        out = {}
        others = [p for p in self.parts if p != self.lay.core]
        for k in range(0, len(others)):
            for extra in itertools.combinations(others, k):
                P1 = [self.lay.core] + list(extra); P2 = [p for p in self.parts if p not in P1]
                if not P2: continue
                a1 = [self.lay.part[p] for p in P1]; a2 = [self.lay.part[p] for p in P2]
                i1, n1 = code(self.G, a1, self.lay); i2, n2 = code(self.G, a2, self.lay)
                p1 = np.bincount(i1, weights=self.pi, minlength=n1); p2 = np.bincount(i2, weights=self.pi, minlength=n2)
                ir, nr = code(self.G, self.Eat, self.lay)
                r, c, v = self.r, self.c, self.v
                # a move that changes both sides (a refresh of Y that moves Sigma, when the split separates them) is
                # split into its two half moves, as the half rates split a move across the region's boundary
                # two (Sigma1 and Sigma2 both read Y): a refresh that changes both sides of the split can also change
                # the environment (a region holding Y and one Sigma, with the other Sigma outside). A move changing
                # both sides is split into one half move per group it changes (side 1, side 2 and, if it changes, the
                # environment), each changing that group's atoms alone and carrying the full rate, as the half rates split a move
                # across the region's boundary. Where the environment does not change this is the regulator's construction
                # exactly; a move changing one side and the environment stays joint, as in the regulator.
                g1 = i1[r] != i1[c]; g2 = i2[r] != i2[c]; g3 = ir[r] != ir[c]
                multi = g1 & g2
                if multi.any():
                    look = np.full((n1, n2, nr), -1, np.int64); look[i1, i2, ir] = np.arange(self.N)
                    rm, cm, vm = r[multi], c[multi], v[multi]
                    R2, C2, V2 = [r[~multi]], [c[~multi]], [v[~multi]]
                    for gm, h in ((g1[multi], look[i1[cm], i2[rm], ir[rm]]), (g2[multi], look[i1[rm], i2[cm], ir[rm]]),
                                  (g3[multi], look[i1[rm], i2[rm], ir[cm]])):
                        assert (h[gm] >= 0).all()
                        R2.append(rm[gm]); C2.append(h[gm]); V2.append(vm[gm])
                    r = np.concatenate(R2); c = np.concatenate(C2); v = np.concatenate(V2)
                # side 1's moves averaged over side 2 (pi-marginal); then side 2's over side 1
                Q1 = self._avg(r, c, v, i1 * nr + ir, n1 * nr, i2, n2, p2, i1[r] != i1[c])
                r2, c2, v2 = offdiag(Q1)
                Qc = self._avg(r2, c2, v2, i2 * nr + ir, n2 * nr, i1, n1, p1, i2[r2] != i2[c2])
                out['+'.join(P1) + '|' + '+'.join(P2)] = Qc
        return out

    def _avg(self, r, c, v, iA, nA, iB, nB, wB, m):
        idx = np.full((nA, nB), -1, np.int64); idx[iA, iB] = np.arange(self.N)
        keep = ~m; kk = iA[r[m]] * nA + iA[c[m]]; uk, inv = np.unique(kk, return_inverse=True)
        R = np.bincount(inv, weights=v[m] * wB[iB[r[m]]], minlength=len(uk))
        ar_, ac_ = uk // nA, uk % nA
        src = idx[ar_, :].ravel(); dst = idx[ac_, :].ravel(); val = np.repeat(R, nB); ok = (src >= 0) & (dst >= 0)
        return assemble(self.N, np.concatenate([r[keep], src[ok]]), np.concatenate([c[keep], dst[ok]]),
                        np.concatenate([v[keep], val[ok]]))


def evaluate(Q, G, lab, pi, parts, eps_list, thi, Dcl_fn, log=print, own_return_only=False, layout=None):
    """Full evaluation of one region. thi: dict eps -> tau_hi. Dcl_fn(ts) -> D_cl at spans ts (cached by caller).
    Returns per-eps rows. own_return_only: compute only own return (for minimality checks of sub-regions)."""
    t00 = time.time(); Rg = Region(Q, G, lab, pi, parts, layout)
    ed = Rg.edge(); log('edge', parts, {k: ed[k] for k in ('t_mix', 'eps_star', 'D_k', 'mass_pi_min')}, round(time.time() - t00))
    grids = {}
    for e in eps_list:
        th = thi.get(str(e))
        if th is None or ed['mass_pi_min'] <= e or th < ed['t_mix']: continue
        grids[e] = span_grid(th, ed['t_mix'], e)
    U = sorted(set(t for g in grids.values() for t in g))
    rows = []; info = dict(region=parts, edge=ed)
    if not U:
        for e in eps_list:
            rows.append(dict(eps=e, admitted=False, why='degenerate' if ed['mass_pi_min'] <= e else 'tau_hi < t0',
                             tau_hi=thi.get(str(e)), t0=ed['t_mix']))
        return rows, info
    Qr = Rg.replaced()
    Dq = dict(zip(map(key, U), Dcl_fn(U)))
    Dr = dict(zip(map(key, U), closures(Qr, lab, Rg.starts, U)[0])); log('Q_r done', round(time.time() - t00))
    # admission needs own return: when it fails at every eps with a candidate range, the region is not admitted at any eps
    # and the remaining clauses are not computed
    fails_all = all(max(Dq[key(t)] - Dr[key(t)] for t in grids[e]) > math.log(1 + e) for e in grids)
    if own_return_only or fails_all:
        for e in eps_list:
            if e not in grids: rows.append(dict(eps=e, admitted=False, why='no candidate range')); continue
            dl = [Dq[key(t)] - Dr[key(t)] for t in grids[e]]
            orr = max(dl) <= math.log(1 + e)
            rows.append(dict(eps=e, dlaw=[min(dl), max(dl)], own_return=orr, dlaw_at_tau_hi=dl[-1],
                             tau_hi=thi.get(str(e)), t0=ed['t_mix'],
                             admitted=False if not orr else None,
                             why='own return' if not orr else 'own return only computed'))
        return rows, info
    par = Rg.parents(); pir, pres = stationary(Qr)
    Pe, mpir = Rg.held(pir, par)
    info.update(parents=par, P_e=Pe, mass_pir_min=mpir, pir_residual=pres)
    log('parents', par, 'P_e', Pe, 'mass_pir', mpir, round(time.time() - t00))
    Eat = Rg.Eat
    FL = {}; TV = {}
    for k in range(len(Eat) + 1):
        for F in itertools.combinations(Eat, k):
            nm = '+'.join(layout.name[a] for a in F) or '-'
            FL[nm] = dict(zip(map(key, U), Rg.F_law_closures(list(F), U)))
            TV[nm] = Rg.tv_gate(pir, par, list(F))
    log('F-laws done', round(time.time() - t00)); info['TV'] = TV
    cuts = {nm: dict(zip(map(key, U), closures(Qc, lab, Rg.starts, U)[0])) for nm, Qc in Rg.cut_laws().items()}
    log('cut laws done', round(time.time() - t00))
    FZ = {}
    for e in eps_list:
        tol = math.log(1 + e); row = dict(eps=e, tau_hi=thi.get(str(e)), t0=ed['t_mix'], nondeg=ed['mass_pi_min'] > e,
                                          floor=ed['D_k'] > math.log(2), TV_empty=TV['-'])
        if e not in grids:
            row.update(admitted=False, why='degenerate' if not row['nondeg'] else 'tau_hi < t0'); rows.append(row); continue
        g0 = grids[e]; th = g0[-1]
        dr = np.array([Dr[key(t)] for t in g0]); dq = np.array([Dq[key(t)] for t in g0])
        dl = dq - dr; row.update(dlaw=[float(dl.min()), float(dl.max())], own_return=bool(dl.max() <= tol))
        plateau = np.abs((dr - dr[-1]) - (math.log(th) - np.log(g0))) <= tol
        nEat = len(Eat); cands = []
        for F, Dm in FL.items():
            Fs = [] if F == '-' else F.split('+'); partial = 0 < len(Fs) < nEat
            okA = np.abs(np.array([Dm[key(t)] for t in g0]) - dr) <= tol
            for kind in ('F', 'L'):
                if kind == 'L' and TV[F] > e: continue
                base = okA if kind == 'F' else (plateau & (okA if len(Fs) == nEat else True))
                base = np.broadcast_to(base, (len(g0),)).copy()
                if not base[-1]: continue
                i = len(g0) - 1
                while i > 0 and base[i - 1]: i -= 1
                rank = (g0[i], len([p for p in Fs if p in par]), 0 if kind == 'L' else 1, len(Fs))
                cands.append(dict(kind=kind, F=F, Fs=Fs, partial=partial, base=base, rank=rank))
        cands.sort(key=lambda d: d['rank']); best = None; per = {}
        for cd in cands:
            if best is not None and cd['rank'] >= best['rank']: break
            ok = cd['base']
            if cd['partial']:
                if cd['F'] not in FZ:
                    Qf = Rg.frozen_only([layout.part[p] for p in cd['Fs']])
                    FZ[cd['F']] = dict(zip(map(key, U), closures(Qf, lab, Rg.starts, U)[0]))
                    log('frozen-only', cd['F'], round(time.time() - t00))
                ok = ok & (np.abs(np.array([FZ[cd['F']][key(t)] for t in g0]) - dr) <= tol)
                if not ok[-1]: per[cd['kind'] + ':' + cd['F']] = None; continue
                i = len(g0) - 1
                while i > 0 and ok[i - 1]: i -= 1
                cd = dict(cd, rank=(g0[i],) + cd['rank'][1:])
            per[cd['kind'] + ':' + cd['F']] = cd['rank'][0]
            if best is None or cd['rank'] < best['rank']: best = cd
        row['top_gaps'] = {F: float(Dm[key(th)] - dr[-1]) for F, Dm in FL.items()}
        row['plateau_from'] = next((g0[i] for i in range(len(g0)) if plateau[i:].all()), None)
        row['tau_lo_by'] = per
        if best is None:
            row.update(admitted=False, why='own return' if not row['own_return'] else 'no placement at tau_hi'); rows.append(row); continue
        lo = best['rank'][0]; grid = [t for t in g0 if t >= lo]
        row.update(band=[lo, th], placement='a' if best['kind'] == 'F' else 'b', F=best['F'],
                   conditions=[p for p in best['Fs'] if p in par], n_band=len(grid))
        if cuts:
            dd = [min(Dq[key(t)] - cv[key(t)] for cv in cuts.values()) for t in grid]
            row.update(delta=[min(dd), max(dd)], interaction=bool(min(dd) >= tol))
        row['held'] = bool(mpir > e and Pe <= e)
        row['admitted'] = bool(row['own_return'] and row.get('interaction', True) and not row['held'] and row['nondeg'] and row['floor'])
        row['why'] = 'admitted' if row['admitted'] else ('own return' if not row['own_return'] else (
            'interaction' if not row.get('interaction', True) else ('held' if row['held'] else 'floor')))
        rows.append(row)
    # accuracy: second propagator (uniformization) for D_cl and D(Q_r) at t0 and tau_hi of each eps
    acc = {}
    for e, g0 in grids.items():
        pts = sorted(set([g0[0], g0[-1]]))
        u_cl = closures(Q, lab, Rg.starts, pts, 'unif')[0]; u_r = closures(Qr, lab, Rg.starts, pts, 'unif')[0]
        eta = max(max(abs(u_cl[i] - Dq[key(t)]), abs(u_r[i] - Dr[key(t)])) for i, t in enumerate(pts))
        acc[str(e)] = dict(spans=pts, eta=float(eta), eta_in_ln1e=float(eta / math.log(1 + e)))
    info['accuracy_D5a'] = acc; log('D5a', acc)
    info['sec'] = round(time.time() - t00)
    info['closures'] = dict(U=U, D_cl=[Dq[key(t)] for t in U], D_r=[Dr[key(t)] for t in U])
    return rows, info
