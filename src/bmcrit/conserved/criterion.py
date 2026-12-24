"""The criterion on tiny chains, dense (criterion paper, Sections 2-6, Appendix A), and the direct statement for an
exactly conserved label (Appendix F, Definitions F1-F3).

A chain is a product of atoms; every atom is its own part; the core is one atom. States are tuples."""
import itertools, math
import numpy as np
from scipy.linalg import expm
from scipy.sparse.csgraph import connected_components


# ---------------------------------------------------------------- generic generator tools
def gen(M):
    M = M.copy(); np.fill_diagonal(M, 0); np.fill_diagonal(M, -M.sum(1)); return M


def closed_classes(M):
    """closed communicating classes of generator M (list of index arrays)"""
    A = (M > 0).astype(int); np.fill_diagonal(A, 0)
    n, comp = connected_components(A, directed=True, connection='strong')
    out = []
    for c in range(n):
        idx = np.nonzero(comp == c)[0]
        others = np.setdiff1d(np.arange(M.shape[0]), idx)
        if (A[np.ix_(idx, others)].sum() == 0): out.append(idx)
    return out


def stat_on(M, idx):
    K = gen(M[np.ix_(idx, idx)])
    A = np.vstack([K.T, np.ones(len(idx))]); b = np.zeros(len(idx) + 1); b[-1] = 1
    p = np.linalg.lstsq(A, b, rcond=None)[0]; p = np.maximum(p, 0); return p / p.sum()


def longrun(M, p0):
    """Cesaro limit of p0 exp(tM): mass absorbed into each closed class, spread by that class's stationary law"""
    M = gen(M); N = M.shape[0]; cls = closed_classes(M)
    rec = np.concatenate(cls); tr = np.setdiff1d(np.arange(N), rec)
    out = np.zeros(N)
    # absorption probabilities from transient states into each class
    if len(tr):
        Qtt = M[np.ix_(tr, tr)]
        B = np.column_stack([M[np.ix_(tr, c)].sum(1) for c in cls])
        H = np.linalg.solve(-Qtt, B)               # (n_tr, n_cls)
    for k, c in enumerate(cls):
        w = p0[c].sum() + (p0[tr] @ H[:, k] if len(tr) else 0.0)
        out[c] += w * stat_on(M, c)
    return out


def reach(M, src):
    """states reachable under M from the index set src"""
    A = M > 0; np.fill_diagonal(A, False); seen = set(src); stack = list(src)
    while stack:
        i = stack.pop()
        for j in np.nonzero(A[i])[0]:
            if j not in seen: seen.add(j); stack.append(j)
    return np.array(sorted(seen))


def keeps(M, starts, lab, ts):
    """P_{mu_a, M}(L_t = a) for a in (0,1), t in ts -> array (2, len(ts))"""
    out = np.zeros((2, len(ts)))
    for a in (0, 1):
        if starts[a] is None: continue
        for j, t in enumerate(ts):
            out[a, j] = (starts[a] @ expm(M * t))[lab == a].sum()
    return out


def Dval(k):
    return -np.log(np.maximum(1 - np.asarray(k), 1e-300))


def Dmin(k):
    return Dval(k).min(0)


# ---------------------------------------------------------------- chains
class Chain:
    def __init__(self, sizes, names, rates, lab_fn, core):
        self.sizes, self.names, self.core = list(sizes), list(names), core
        self.states = list(itertools.product(*[range(n) for n in sizes]))
        self.idx = {s: i for i, s in enumerate(self.states)}
        N = len(self.states); Q = np.zeros((N, N))
        for i, s in enumerate(self.states):
            for t, r in rates(s):
                if r > 0 and t != s: Q[i, self.idx[tuple(t)]] += r
        self.Q = gen(Q); self.N = N
        self.G = np.array(self.states).T
        self.lab = np.array([lab_fn(s) for s in self.states])

    def code(self, atoms):
        c = np.zeros(self.N, np.int64); n = 1
        for a in atoms: c = c * self.sizes[a] + self.G[a]; n *= self.sizes[a]
        return c, n


def starts_of(pi, lab):
    return [np.where(lab == a, pi, 0.0) / pi[lab == a].sum() if pi[lab == a].sum() > 0 else None for a in (0, 1)]


def span_grid(thi, t0, eps, cap=400):
    if not (thi >= t0 > 0): return []
    n = int(math.floor(math.log(thi / t0) / math.log(1 + eps)))
    if n + 1 > cap: return sorted(set(list(np.geomspace(t0, thi, cap)) + [thi]))
    return sorted(set([thi / (1 + eps) ** i for i in range(n + 1)] + [t0]))


def tau_hi(Q, lab, starts, eps, t_start=1e-3, ratio=1.05, tmax=1e9):
    tg = math.log(1 / eps)
    f = lambda t: float(Dmin(keeps(Q, starts, lab, [t]))[0])
    t = t_start; prev = t
    while t < tmax:
        if f(t) < tg: break
        prev = t; t *= ratio
    else:
        return math.inf
    a, b = math.log(prev), math.log(t)
    for _ in range(60):
        m = (a + b) / 2
        if f(math.exp(m)) >= tg: a = m
        else: b = m
    return math.exp(a)


# ---------------------------------------------------------------- region
class Region:
    def __init__(self, ch, S, pi):
        self.ch, self.S = ch, sorted(S); self.E = [a for a in range(len(ch.sizes)) if a not in self.S]
        self.pi = pi; self.lab = ch.lab; self.N = ch.N
        self.iS, self.nS = ch.code(self.S); self.iE, self.nE = ch.code(self.E)
        self.look = np.full((self.nS, self.nE), -1, np.int64); self.look[self.iS, self.iE] = np.arange(self.N)
        self.starts = starts_of(pi, self.lab)
        Q = ch.Q; r, c = np.nonzero(Q - np.diag(np.diag(Q))); v = Q[r, c]
        self.moves = (r, c, v)
        # half rates rhoS[x, s'] and rhoE[x, e']
        self.rhoS = np.zeros((self.N, self.nS)); self.rhoE = np.zeros((self.N, self.nE))
        for i, j, w in zip(r, c, v):
            if self.iS[i] != self.iS[j]: self.rhoS[i, self.iS[j]] += w
            if self.iE[i] != self.iE[j]: self.rhoE[i, self.iE[j]] += w

    # replaced law (Definition 6)
    def replaced(self):
        s0, s1 = self.starts
        cw = 0.5 * ((s0 if s0 is not None else 0) + (s1 if s1 is not None else 0))
        cS = np.bincount(self.iS, weights=cw, minlength=self.nS); cS /= cS.sum(); self.cS = cS
        M = np.zeros((self.N, self.N))
        for x in range(self.N):
            s, e = self.iS[x], self.iE[x]
            for s2 in range(self.nS):
                if s2 != s and self.rhoS[x, s2] > 0: M[x, self.look[s2, e]] += self.rhoS[x, s2]
        # environment: rate sum_{s''} cS(s'') rhoE((s'',e),e')
        for e in range(self.nE):
            avg = sum(cS[s2] * self.rhoE[self.look[s2, e]] for s2 in range(self.nS))
            for s in range(self.nS):
                x = self.look[s, e]
                for e2 in range(self.nE):
                    if e2 != e and avg[e2] > 0: M[x, self.look[s, e2]] += avg[e2]
        return gen(M)

    def parents(self):
        par = []
        for a in self.E:
            others = [b for b in range(len(self.ch.sizes)) if b != a]
            ro, _ = self.ch.code(others); varies = False
            groups = {}
            for x in range(self.N): groups.setdefault(ro[x], []).append(x)
            for xs in groups.values():
                R = self.rhoS[xs]
                if np.abs(R - R[0]).max() > 1e-12 * max(1, R.max()): varies = True; break
            if varies: par.append(a)
        return par

    def projected(self):
        piS = np.bincount(self.iS, weights=self.pi, minlength=self.nS)
        M = np.zeros((self.nS, self.nS))
        for x in range(self.N): M[self.iS[x]] += self.pi[x] * self.rhoS[x]
        sup = piS > 1e-14
        M[sup] /= piS[sup][:, None]; M[~sup] = 0
        labS = np.zeros(self.nS, int); labS[self.iS] = self.lab
        return M, piS, labS, sup

    def edge(self):
        """lower edge t0 and gap degree d_k, on the projected chain restricted to the support of pi_S"""
        M, piS, labS, sup = self.projected(); res = []
        for a in (0, 1):
            A = np.nonzero((labS == a) & sup)[0]
            if len(A) == 0: res.append(None); continue
            K = M[np.ix_(A, A)].copy(); out = M[A].sum(1); np.fill_diagonal(K, 0); np.fill_diagonal(K, -out)
            ev = np.sort(-np.linalg.eigvals(K).real)
            l1 = ev[0]; l2 = ev[1] if len(ev) > 1 else math.inf
            res.append(dict(l1=l1, l2=l2, t_mix=(1 / (l2 - l1) if l2 < math.inf else 0.0)))
        tm = max(r['t_mix'] for r in res if r is not None)
        Ssup = np.nonzero(sup)[0]; Mf = gen(M[np.ix_(Ssup, Ssup)])
        if tm == 0.0: tm = float(1 / np.max(-np.linalg.eigvals(Mf).real))
        w, V = np.linalg.eig(Mf); o = np.argsort(-w.real); w, V = w[o], V[:, o]
        pw = piS[Ssup] / piS[Ssup].sum(); l = labS[Ssup].astype(float) - pw @ labS[Ssup]; ln = math.sqrt(pw @ (l * l))
        t = 1 / np.maximum(-w.real[1:], 1e-300); sc = []
        for j in range(1, len(w)):
            f = V[:, j] - pw @ V[:, j]
            sc.append(float(abs(pw @ (np.conj(f) * l)) / max(math.sqrt(pw @ np.abs(f) ** 2) * ln, 1e-300)))
        sc = np.array(sc); j = int(np.argmax(sc)); tL = t[j]
        fast = [x for x in t[j + 1:] if x < tL * (1 - 1e-3)]
        dk = math.log(tL / fast[0]) if fast else -math.inf
        return dict(t0=float(tm), d_k=float(dk), t_L=float(tL), t_f=float(fast[0]) if fast else None)

    def copy_test(self, pir, par):
        cy, ny = self.ch.code(par) if par else (np.zeros(self.N, np.int64), 1)
        J = np.stack([np.bincount(cy, weights=pir * (self.lab == l), minlength=ny) for l in (0, 1)], 1)
        return float(1 - J.max(1).sum()), float(min(pir[self.lab == a].sum() for a in (0, 1)))

    # drive chain and drive laws (Definition 10)
    def drive(self, Qr):
        s0 = self.iS[0]; QE = np.zeros((self.nE, self.nE))
        for e in range(self.nE):
            for e2 in range(self.nE):
                if e2 != e: QE[e, e2] = Qr[self.look[s0, e], self.look[s0, e2]]
        return gen(QE)

    def F_law(self, F, Qr, pir):
        """returns list of (generator on region states, starts per value as region-state vectors) per frozen value f"""
        QE = self.drive(Qr)
        Ecodes = np.array(list(itertools.product(*[range(self.ch.sizes[a]) for a in self.E]))).reshape(self.nE, len(self.E))
        fpos = [self.E.index(a) for a in F]
        fval = [tuple(Ecodes[e, fpos]) for e in range(self.nE)]
        piE_r = np.bincount(self.iE, weights=pir, minlength=self.nE)
        out = []
        for f in sorted(set(fval)):
            sl = np.array([e for e in range(self.nE) if fval[e] == f])
            p0 = piE_r[sl]
            if p0.sum() <= 0: p0 = np.ones(len(sl))
            p0 = p0 / p0.sum()
            w = longrun(QE[np.ix_(sl, sl)], p0) if len(sl) > 1 else np.ones(1)
            G = np.zeros((self.nS, self.nS))
            for k, e in enumerate(sl):
                for s in range(self.nS): G[s] += w[k] * self.rhoS[self.look[s, e]]
            G = gen(G)
            mus = []
            for a in (0, 1):
                st = self.starts[a]
                m = np.zeros(self.nS)
                if st is not None:
                    for e in sl: m += st[self.look[:, e]]
                mus.append(m)
            out.append((G, mus))
        return out

    def F_keeps(self, Flaw, ts):
        labS = np.zeros(self.nS, int); labS[self.iS] = self.lab
        k = np.zeros((2, len(ts)))
        for G, mus in Flaw:
            for a in (0, 1):
                if mus[a].sum() <= 0: continue
                for j, t in enumerate(ts): k[a, j] += (mus[a] @ expm(G * t))[labS == a].sum()
        return k

    def frozen_only(self, F, Qr):
        M = Qr.copy(); np.fill_diagonal(M, 0)
        for a in F:
            ch = self.ch.G[a][:, None] != self.ch.G[a][None, :]
            M[ch] = 0
        return gen(M)

    def tv_gate(self, pir, par, F):
        rest = [p for p in par if p not in F]
        cy, ny = self.ch.code(rest) if rest else (np.zeros(self.N, np.int64), 1)
        cf, nf = self.ch.code(F) if F else (np.zeros(self.N, np.int64), 1)
        tot = 0.0
        for f in range(nf):
            m = cf == f
            p0 = np.bincount(cy[m & (self.lab == 0)], weights=pir[m & (self.lab == 0)], minlength=ny)
            p1 = np.bincount(cy[m & (self.lab == 1)], weights=pir[m & (self.lab == 1)], minlength=ny)
            if p0.sum() <= 1e-15 or p1.sum() <= 1e-15: continue
            tot += pir[m].sum() * 0.5 * np.abs(p0 / p0.sum() - p1 / p1.sum()).sum()
        return float(tot)

    # cut laws (Definition 14)
    def cut_laws(self):
        if len(self.S) < 2: return {}
        out = {}; core = self.ch.core; others = [a for a in self.S if a != core]
        for k in range(len(others)):
            for extra in itertools.combinations(others, k):
                S1 = [core] + list(extra); S2 = [a for a in self.S if a not in S1]
                if not S2: continue
                out['%s|%s' % ('+'.join(self.ch.names[a] for a in S1), '+'.join(self.ch.names[a] for a in S2))] = \
                    self._cut(S1, S2)
        return out

    def _cut(self, S1, S2):
        ch = self.ch; i1, n1 = ch.code(S1); i2, n2 = ch.code(S2); ir, nr = ch.code(self.E)
        p1 = np.bincount(i1, weights=self.pi, minlength=n1); p2 = np.bincount(i2, weights=self.pi, minlength=n2)
        look = np.full((n1, n2, nr), -1, np.int64); look[i1, i2, ir] = np.arange(self.N)
        r, c, v = self.moves
        R, C, V = [], [], []
        for x, y, w in zip(r, c, v):
            g1, g2, g3 = i1[x] != i1[y], i2[x] != i2[y], ir[x] != ir[y]
            if g1 and g2:
                for gm, h in ((g1, look[i1[y], i2[x], ir[x]]), (g2, look[i1[x], i2[y], ir[x]]), (g3, look[i1[x], i2[x], ir[y]])):
                    if gm: R.append(x); C.append(h); V.append(w)
            else: R.append(x); C.append(y); V.append(w)
        M = np.zeros((self.N, self.N))
        # side-1 moves averaged over side 2; side-2 moves over side 1; env-only moves unchanged
        acc1 = {}; acc2 = {}
        for x, y, w in zip(R, C, V):
            if i1[x] != i1[y]:
                k = (i1[x], ir[x], i1[y], ir[y]); acc1[k] = acc1.get(k, 0) + w * p2[i2[x]]
            elif i2[x] != i2[y]:
                k = (i2[x], ir[x], i2[y], ir[y]); acc2[k] = acc2.get(k, 0) + w * p1[i1[x]]
            else: M[x, y] += w
        for (a, e, a2, e2), w in acc1.items():
            for b in range(n2):
                if look[a, b, e] >= 0 and look[a2, b, e2] >= 0: M[look[a, b, e], look[a2, b, e2]] += w
        for (b, e, b2, e2), w in acc2.items():
            for a in range(n1):
                if look[a, b, e] >= 0 and look[a, b2, e2] >= 0: M[look[a, b, e], look[a, b2, e2]] += w
        return gen(M)


# ---------------------------------------------------------------- the criterion at leak > 0 (paper's clauses)
def evaluate(ch, S, eps_list, pi=None, thi_cache=None):
    """Criterion on region S (atom list) at each eps. Returns list of row dicts."""
    if pi is None: pi = longrun(ch.Q, np.ones(ch.N) / ch.N)
    Rg = Region(ch, S, pi); ed = Rg.edge(); lab = ch.lab; starts = Rg.starts
    Qr = Rg.replaced(); pir = longrun(Qr, pi); par = Rg.parents()
    Pe, mpir = Rg.copy_test(pir, par)
    Fsets = [list(F) for k in range(len(Rg.E) + 1) for F in itertools.combinations(Rg.E, k)]
    Flaws = {tuple(F): Rg.F_law(F, Qr, pir) for F in Fsets}
    TV = {tuple(F): Rg.tv_gate(pir, par, F) for F in Fsets}
    cuts = Rg.cut_laws(); rows = []
    for e in eps_list:
        tol = math.log(1 + e)
        th = thi_cache[e] if thi_cache and e in thi_cache else tau_hi(ch.Q, lab, starts, e)
        row = dict(eps=e, tau_hi=th, t0=ed['t0'], d_k=ed['d_k'], nondeg=bool(min(pi[lab == a].sum() for a in (0, 1)) > e),
                   floor=bool(ed['d_k'] > math.log(2)), parents=[ch.names[p] for p in par], P_e=Pe, mass_pir=mpir,
                   TV_empty=TV[()])
        g0 = span_grid(th, ed['t0'], e)
        if not g0 or not row['nondeg']:
            row.update(admitted=False, why='degenerate' if not row['nondeg'] else 'tau_hi < t0'); rows.append(row); continue
        kq = keeps(ch.Q, starts, lab, g0); kr = keeps(Qr, starts, lab, g0)
        dq_a, dr_a = Dval(kq), Dval(kr); dr = dr_a.min(0)
        dlaw = (dq_a - dr_a).max(0)
        row.update(dlaw_max=float(dlaw.max()), dlaw_top=float(dlaw[-1]), own_return=bool(dlaw.max() <= tol))
        plateau = np.abs((dr - dr[-1]) - (math.log(th) - np.log(g0))) <= tol
        nE = len(Rg.E); cands = []
        for F in Fsets:
            DF = Dmin(Rg.F_keeps(Flaws[tuple(F)], g0)); okA = np.abs(DF - dr) <= tol
            fo = None
            if F:
                fo = np.abs(Dmin(keeps(Rg.frozen_only(F, Qr), starts, lab, g0)) - dr) <= tol
            for kind in ('a', 'b'):
                if kind == 'b' and TV[tuple(F)] > e: continue
                if kind == 'a': base = okA & (fo if (F and len(F) < nE) else True)
                else: base = plateau & (fo if F else True)
                base = np.broadcast_to(base, (len(g0),)).copy()
                if not base[-1]: continue
                i = len(g0) - 1
                while i > 0 and base[i - 1]: i -= 1
                cands.append(((g0[i], len([p for p in F if p in par]), 0 if kind == 'b' else 1, len(F)), kind, F))
        cands.sort(key=lambda c: c[0])
        if not cands:
            row.update(band=None, admitted=False, why='own return' if not row['own_return'] else 'no placement at tau_hi')
            rows.append(row); continue
        rank, kind, F = cands[0]; lo = rank[0]; grid = [t for t in g0 if t >= lo]
        row.update(band=[lo, th], placement=kind, F=[ch.names[a] for a in F], conditions=[ch.names[p] for p in F if p in par])
        if cuts:
            kqb = keeps(ch.Q, starts, lab, grid); per = {}
            for nm, Qc in cuts.items():
                per[nm] = (Dval(kqb) - Dval(keeps(Qc, starts, lab, grid))).max(0)
            dd = np.min(list(per.values()), axis=0)
            row.update(delta_min=float(dd.min()), delta_top=float(dd[-1]), interaction=bool(dd.min() >= tol))
        row['held'] = bool(mpir > e and Pe <= e)
        row['admitted'] = bool(row['own_return'] and row.get('interaction', True) and not row['held'] and row['floor'])
        row['why'] = 'admitted' if row['admitted'] else ('own return' if not row['own_return'] else (
            'interaction' if not row.get('interaction', True) else ('held' if row['held'] else 'floor')))
        rows.append(row)
    return rows


# ---------------------------------------------------------------- the direct statement for a conserved label (Appendix F)
def sector_laws(ch):
    cls = closed_classes(ch.Q); laws = {0: [], 1: []}
    for c in cls:
        labs = set(ch.lab[c].tolist())
        if len(labs) != 1: raise ValueError('label not conserved on a closed class')
        p = np.zeros(ch.N); p[c] = stat_on(ch.Q, c); laws[labs.pop()].append(p)
    if len(laws[0]) != 1 or len(laws[1]) != 1: raise ValueError('need one sector per value: %s' % {a: len(v) for a, v in laws.items()})
    return laws[0][0], laws[1][0]


def conserves(M, start, lab, a):
    return not (lab[reach(M, np.nonzero(start > 0)[0])] != a).any()


def longrun_leak(M, start, lab, a):
    return float(1 - longrun(M, start)[lab == a].sum())


def direct(ch, S, eps_list, w):
    """The direct statement (Appendix F, Definition F3) on region S with sector weights w = (w0, w1)."""
    p0, p1 = sector_laws(ch); pi = w[0] * p0 + w[1] * p1; lab = ch.lab
    Rg = Region(ch, S, pi); ed = Rg.edge(); Qr = Rg.replaced(); pir = longrun(Qr, pi); par = Rg.parents()
    starts = [p0, p1]
    own = all(conserves(Qr, starts[a], lab, a) for a in (0, 1))
    Pe, mpir = Rg.copy_test(pir, par)
    Fsets = [list(F) for k in range(len(Rg.E) + 1) for F in itertools.combinations(Rg.E, k)]
    labS = np.zeros(Rg.nS, int); labS[Rg.iS] = lab
    # placement (a) at the top: the drive law conserves the label (a tie with the actual law), or it breaks it with a
    # long-run leak of its leakier value within a factor 1+eps of the allowance eps (Definition F2)
    Fcons, Fleak = {}, {}
    for F in Fsets:
        ok = True; lk = np.zeros(2)
        for G, mus in Rg.F_law(F, Qr, pir):
            for a in (0, 1):
                if mus[a].sum() > 0:
                    if not conserves(G, mus[a], labS, a): ok = False
                    lk[a] += mus[a].sum() * longrun_leak(G, mus[a] / mus[a].sum(), labS, a)
        Fcons[tuple(F)] = ok; Fleak[tuple(F)] = float(lk.max())
    TV = {tuple(F): Rg.tv_gate(pir, par, F) for F in Fsets}
    cuts = Rg.cut_laws()
    flux = {nm: max(w[a] * longrun_leak(Qc, starts[a], lab, a) for a in (0, 1)) for nm, Qc in cuts.items()}
    floor = ed['t_f'] is not None or ed['d_k'] > math.log(2)
    rows = []
    for e in eps_list:
        row = dict(eps=e, nondeg=bool(min(w) > e), floor=bool(floor), own_return=own, parents=[ch.names[p] for p in par],
                   P_e=Pe, mass_pir=mpir, t0=ed['t0'])
        cands = []
        for F in Fsets:
            if Fcons[tuple(F)] or abs(math.log(max(Fleak[tuple(F)], 1e-300) / e)) <= math.log(1 + e):
                cands.append(((len([p for p in F if p in par]), 1, len(F)), 'a', F))
            if TV[tuple(F)] <= e: cands.append(((len([p for p in F if p in par]), 0, len(F)), 'b', F))
        cands.sort(key=lambda c: c[0])
        band = own and bool(cands)
        if band: row.update(placement=cands[0][1], conditions=[ch.names[p] for p in cands[0][2] if p in par])
        row['band'] = band
        if cuts:
            thr = (1 + e) * e * min(w)
            row['cut_flux'] = flux; row['flux_threshold'] = thr
            row['interaction'] = bool(min(flux.values()) >= thr)
        row['held'] = bool(mpir > e and Pe <= e)
        row['admitted'] = bool(row['nondeg'] and row['floor'] and own and band and row.get('interaction', True) and not row['held'])
        row['why'] = 'admitted' if row['admitted'] else ('degenerate' if not row['nondeg'] else 'own return' if not own else
                     'no placement' if not band else 'interaction' if not row.get('interaction', True) else
                     'held' if row['held'] else 'floor')
        rows.append(row)
    return rows


def slow_weights(ch0, chd, d):
    """w* from the first-order slow chain (Appendix F.3): kappa_a = pi^a V h_{not a}, V = (Q_d - Q_0)/d"""
    p0, p1 = sector_laws(ch0); V = (chd.Q - ch0.Q) / d; np.fill_diagonal(V, 0)
    cls = closed_classes(ch0.Q); N = ch0.N
    rec = np.concatenate(cls); tr = np.setdiff1d(np.arange(N), rec)
    lab = ch0.lab; kap = []
    for a, p in ((0, p0), (1, p1)):
        h = np.zeros(N); other = [c for c in cls if ch0.lab[c[0]] != a][0]; h[other] = 1
        if len(tr):
            M = ch0.Q; Qtt = M[np.ix_(tr, tr)]; h[tr] = np.linalg.solve(-Qtt, M[np.ix_(tr, other)].sum(1))
        kap.append(float(p @ V @ h))
    k0, k1 = kap
    return (k1 / (k0 + k1), k0 / (k0 + k1)), kap
