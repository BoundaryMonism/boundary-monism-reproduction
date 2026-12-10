"""The criterion on the textbook cases (fluctuating barrier, Hasselmann-type slow variable, slaving).

The chains are built by cases.py; the laws the clauses compare (replaced law, drive laws, gate, lower edge, span grid)
come from dense/criterion.py. Everything else is here.

Closure exponents come from two independent propagators, each evaluated on its own log grid in t and interpolated by a
cubic spline of ln(leak_a) in ln t (leak_a = P_{mu_a}(L_t != a)):
  P1: scipy Pade expm at m1 = 32 base times per octave, then exact squaring E(2t) = E(t)^2;
  P2: positivity-preserving uniformization at m2 = 24 base times per octave (offset grid), then squaring.
A third check (P3, dense Pade expm directly at the exact span) can be applied at t0 and tau_hi.
Every label of these cases is symmetric (a permutation of the chain exchanges its two values and maps the generator to
itself), so both values leak alike under every law the clauses build and reading the closure exponent value by value
gives the same verdicts as reading it through the larger leak, which this module does.

    curves = make_curves(['A1'])            # propagations: about a minute for the barrier and Hasselmann cases
    res = run_eval('A1', curves['A1'])      # verdicts at the grid tolerances and admission intervals
"""
import sys, os, json, math, itertools, time
import numpy as np, scipy.linalg as la
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from . import cases as K
from ..dense import criterion as C

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
TMIN, TMAX = 1e-5, 2e5

# case -> list of regions (each a tuple of atom names); the label/core come from the case
REGIONS = {'A1': [('X',), ('X', 'B')], 'A2': [('X',), ('X', 'B')], 'A2b': [('X',), ('X', 'B')],
           'A3': [('X',), ('X', 'B')], 'A4': [('X',), ('X', 'B')], 'H1': [('Y',), ('Y', 'W')],
           'S1F': [('F',), ('F', 'D')], 'S2F': [('F',), ('F', 'D')],
           'S1D': [('D',), ('D', 'F')], 'S2D': [('D',), ('D', 'F')]}


# ---------------------------------------------------------------- linear algebra
def gth(Q):
    """Stationary law by Grassmann-Taksar-Heyman elimination (no subtractions)."""
    A = np.array(Q, float); np.fill_diagonal(A, 0.0); n = len(A)
    for k in range(n - 1, 0, -1):
        s = A[k, :k].sum()
        A[:k, k] /= s
        A[:k, :k] += np.outer(A[:k, k], A[k, :k])
    x = np.zeros(n); x[0] = 1.0
    for k in range(1, n):
        x[k] = x[:k] @ A[:k, k]
    return x / x.sum()


def unif_expm(Q, t):
    """exp(Qt) = (exp(Q t/2^m))^(2^m), the base summed by uniformization with Lambda t/2^m <= 0.5 (non-negative
    terms only), then squared."""
    Lam = float(-np.diag(Q).min()) * 1.0001
    if Lam <= 0: return np.eye(len(Q))
    m = max(0, int(math.ceil(math.log2(max(Lam * t / 0.5, 1.0)))))
    h = t / 2 ** m; x = Lam * h
    Pm = np.eye(len(Q)) + Q / Lam
    E = np.zeros_like(Q); term = np.eye(len(Q)); w = math.exp(-x); k = 0
    while True:
        E += w * term; k += 1
        if w < 1e-22 and k > x: break
        term = term @ Pm; w *= x / k
    for _ in range(m): E = E @ E
    return E


def grid_leaks(blocks, method, m, t0):
    """blocks: list of (G, starts list [vec per pair], notA list [vec per pair]) whose leaks add up (one block for a
    full-chain law, one per frozen value for an F-law). Returns times and leaks[pair, k]."""
    K_oct = int(math.ceil(math.log2(TMAX / t0))) + 1
    npair = len(blocks[0][1])
    L = np.zeros((npair, m * K_oct))
    for G, sts, nas in blocks:
        NA = np.stack(nas, 1)
        for j in range(m):
            t = t0 * 2 ** (j / m)
            E = la.expm(G * t) if method == 'pade' else unif_expm(G, t)
            for k in range(K_oct):
                Y = E @ NA
                for p in range(npair):
                    L[p, k * m + j] += float(sts[p] @ Y[:, p])
                if k < K_oct - 1:
                    E = E @ E
    ts = t0 * 2 ** (np.arange(m * K_oct) / m)
    return ts, L


def direct_leaks(blocks, t):
    out = np.zeros(len(blocks[0][1]))
    for G, sts, nas in blocks:
        E = la.expm(G * t)
        for p in range(len(sts)):
            out[p] += float(sts[p] @ E @ nas[p])
    return out


class Curve:
    """ln leak_a(t) as cubic splines in ln t; D(t) = -ln max_a leak_a(t)."""
    def __init__(self, ts, L):
        self.ts = ts; self.L = L
        ok = (L > 1e-300).all(0)
        lt = np.log(ts[ok]); self.lo = lt[0]
        self.sp = [CubicSpline(lt, np.log(np.maximum(L[p, ok], 1e-300))) for p in range(L.shape[0])]

    def lnleak(self, t):
        x = math.log(t)
        return max(float(s(x)) for s in self.sp)

    def D(self, t):
        return -self.lnleak(t)

    def tau_hi(self, eps):
        """First crossing of D = ln(1/eps) (first t at which the max leak exceeds eps)."""
        lm = np.log(np.maximum(self.L.max(0), 1e-300))
        i = next((k for k in range(len(self.ts)) if lm[k] > math.log(eps)), None)
        if i is None: return math.inf
        if i == 0: return 0.0
        f = lambda x: max(float(s(x)) for s in self.sp) - math.log(eps)
        return math.exp(brentq(f, math.log(self.ts[i - 1]), math.log(self.ts[i]), xtol=1e-13))


# ---------------------------------------------------------------- case and region setup
def build_case(name):
    c = K.CASES[name]()
    Q = c['Q'].toarray(); sizes = c['sizes']; atoms = c['atoms']; N = Q.shape[0]
    G = np.array(np.unravel_index(np.arange(N), sizes))
    # one atom per move (checked)
    r, cc = np.nonzero(Q - np.diag(np.diag(Q)))
    assert ((G[:, r] != G[:, cc]).sum(0) == 1).all(), 'joint move'
    pi = gth(Q)
    lab = c['label']
    return dict(name=name, Q=Q, N=N, sizes=dict(zip(atoms, sizes)), atoms=atoms, G=G, pi=pi, lab=lab,
                c={a: G[i] for i, a in enumerate(atoms)}, core=c['core'])


def build_region(cs, region):
    Q, N, pi, lab = cs['Q'], cs['N'], cs['pi'], cs['lab']
    atoms = cs['atoms']; sizes = cs['sizes']
    Env = [a for a in atoms if a not in region]
    def code(at):
        k = np.zeros(N, np.int64)
        for a in at: k = k * sizes[a] + cs['c'][a]
        return k
    kS, kE = code(region), code(Env)
    uS = np.unique(kS); sidx = np.searchsorted(uS, kS); nS = len(uS)
    off = Q.copy(); np.fill_diagonal(off, 0)
    rho = np.zeros((N, nS))
    rr, ccol = np.nonzero(off)
    np.add.at(rho, (rr, sidx[ccol]), off[rr, ccol]); rho[np.arange(N), sidx] = 0
    # parents: E atoms on which some S-half rate depends
    shp = [sizes[a] for a in atoms]
    rr_ = rho.reshape(shp + [nS])
    par = [a for a in Env if np.ptp(rr_, axis=atoms.index(a)).max() > 1e-12 * max(1.0, abs(rho).max())]
    piA = [pi[lab == a].sum() for a in (0, 1)]
    starts = [np.where(lab == a, pi, 0) / piA[a] for a in (0, 1)]
    B = dict(N=N, Q=Q, pi=pi, lab=lab, starts=starts, c=cs['c'], Env=Env, sizes=sizes, par=par, kS=kS, kE=kE,
             uS=uS, sidx=sidx, rho=rho, region=list(region))
    if Env:
        B['Qr'] = C.replaced_law(B)
        B['pir'] = gth(B['Qr'])
    else:
        B['Qr'] = Q.copy(); B['pir'] = pi.copy()
    B['Qr_eq_Q'] = float(abs(B['Qr'] - Q).max())
    return B


def projected(B):
    N, sidx, nS = B['N'], B['sidx'], len(B['uS'])
    piS = np.bincount(sidx, weights=B['pi'], minlength=nS)
    M = np.zeros((nS, nS))
    np.add.at(M, (sidx, slice(None)), B['pi'][:, None] * B['rho'])
    M = M / piS[:, None]; np.fill_diagonal(M, 0); np.fill_diagonal(M, -M.sum(1))
    return M, piS


def window(B):
    """Label window (the floor's label window, and t_f, the fast time the expected answers' lower-edge rule uses): t_L the time of the mode whose
    eigenfunction has the largest pi-weighted correlation with the label indicator, t_f the next distinct faster."""
    M, piS = projected(B); nS = len(piS)
    w, V = np.linalg.eig(M); o = np.argsort(-w.real); w, V = w[o], V[:, o]
    pw = piS / piS.sum()
    l = np.bincount(B['sidx'], weights=B['pi'] * (B['lab'] == 1), minlength=nS) / piS; l = l - pw @ l
    ln_ = math.sqrt(pw @ (l * l))
    sc = []
    for j in range(1, len(w)):
        f = V[:, j] - pw @ V[:, j]
        sc.append(float(abs(pw @ (np.conj(f) * l)) / max(math.sqrt(pw @ np.abs(f) ** 2) * ln_, 1e-300)))
    t = 1 / np.maximum(-w.real[1:], 1e-300)
    j = int(np.argmax(sc)); tL = t[j]; fast = [x for x in t[j + 1:] if x < tL * (1 - 1e-3)]
    tf = fast[0] if fast else float('nan')
    return dict(t_L=float(tL), t_f=float(tf), D_k=float(math.log(tL / tf)), score=float(sc[j]))


def cut_law(cs, region):
    """The cut law for a two-part region (here the whole chain): each part's moves averaged over the other part's
    pi-marginal."""
    Q, N, pi = cs['Q'], cs['N'], cs['pi']; a1, a2 = region
    n1, n2 = cs['sizes'][a1], cs['sizes'][a2]; i1, i2 = cs['c'][a1], cs['c'][a2]
    p1 = np.bincount(i1, weights=pi, minlength=n1); p2 = np.bincount(i2, weights=pi, minlength=n2)
    idx = np.full((n1, n2), -1); idx[i1, i2] = np.arange(N)
    Qc = np.zeros((N, N))
    # part-1 moves: rate i -> i' averaged over part 2 with p2
    R1 = np.zeros((n1, n1)); R2 = np.zeros((n2, n2))
    for x in range(N):
        for y in np.nonzero(Q[x])[0]:
            if y == x: continue
            if i1[x] != i1[y]: R1[i1[x], i1[y]] += p2[i2[x]] * Q[x, y]
            else: R2[i2[x], i2[y]] += p1[i1[x]] * Q[x, y]
    for x in range(N):
        Qc[x, idx[:, i2[x]]] += R1[i1[x]]
        Qc[x, idx[i1[x], :]] += R2[i2[x]]
    np.fill_diagonal(Qc, 0); np.fill_diagonal(Qc, -Qc.sum(1))
    return Qc


def pe(B, mu):
    N = B['N']; k = np.zeros(N, np.int64)
    for a in B['par']: k = k * B['sizes'][a] + B['c'][a]
    J = np.stack([np.bincount(k, weights=mu * (B['lab'] == l), minlength=k.max() + 1) for l in (0, 1)], 1)
    return float(1 - J.max(1).sum()), [float(mu[B['lab'] == a].sum()) for a in (0, 1)]


# ---------------------------------------------------------------- curves
def full_blocks(Qm, B):
    na = [(B['lab'] != a).astype(float) for a in (0, 1)]
    return [(Qm, list(B['starts']), na)]


def flaw_blocks(B, F):
    Dr = C.drive(B)
    with C.numerics(USE_EXPM=True):          # blocks kept as generators; the propagators here exponentiate them
        fl = C.FLaw(B, Dr, F)
    labS = fl.labS
    out = []
    for _, G, _, mus in fl.blocks:
        out.append((G, list(mus), [(labS != a).astype(float) for a in (0, 1)]))
    return out


def all_laws(cs):
    """Every law entering a verdict, per region: ('cl'), ('r', region), ('F', region, F), ('cut', region)."""
    laws = {}
    for reg in REGIONS[cs['name']]:
        B = build_region(cs, reg)
        if reg == REGIONS[cs['name']][0]:
            laws['cl'] = full_blocks(cs['Q'], B)
        if B['Env']:
            # Q_r equal to Q to rounding (relative 1e-12): reuse D_cl's curves (difference recorded in the output)
            laws[('r', reg)] = full_blocks(B['Qr'], B) if B['Qr_eq_Q'] > 1e-12 * abs(cs['Q']).max() else 'cl'
            for r_ in range(len(B['Env']) + 1):
                for F in itertools.combinations(B['Env'], r_):
                    laws[('F', reg, F)] = flaw_blocks(B, F)
        else:
            laws[('r', reg)] = 'cl'
            laws[('cut', reg)] = full_blocks(cut_law(cs, reg), B)
    return laws


def make_curves(names, log=print):
    """Curves for several cases at once; identical single-block generators (the same chain under two labels) are
    propagated once with all their start/label pairs."""
    reqs = []   # (name, key, blocks)
    res = {n: {} for n in names}
    for name in names:
        cs = build_case(name)
        for key, bl in all_laws(cs).items():
            if isinstance(bl, str): res[name][key] = bl
            else: reqs.append((name, key, bl))
    groups = {}
    for i, (name, key, bl) in enumerate(reqs):
        h = hash(bl[0][0].tobytes()) if len(bl) == 1 else ('solo', i)
        groups.setdefault(h, []).append(i)
    for h, idxs in groups.items():
        t0 = time.time()
        G = reqs[idxs[0]][2][0][0] if len(idxs) > 1 else None
        if len(idxs) > 1:
            sts = [s for i in idxs for s in reqs[i][2][0][1]]; nas = [v for i in idxs for v in reqs[i][2][0][2]]
            bl = [(G, sts, nas)]
        else:
            bl = reqs[idxs[0]][2]
        ts1, L1 = grid_leaks(bl, 'pade', 32, TMIN)
        ts2, L2 = grid_leaks(bl, 'unif', 24, TMIN * 2 ** (1 / 48))
        for k, i in enumerate(idxs):
            name, key, _ = reqs[i]; sl = slice(2 * k, 2 * k + 2) if len(idxs) > 1 else slice(None)
            res[name][key] = dict(P1=(ts1, L1[sl]), P2=(ts2, L2[sl]))
        log([(reqs[i][0], reqs[i][1]) for i in idxs], 'n', bl[0][0].shape[0], 'sec %.1f' % (time.time() - t0))
    return res


# ---------------------------------------------------------------- evaluation
class RegionEval:
    def __init__(self, cs, reg, curves, prop):
        B = build_region(cs, reg); self.B = B; self.reg = reg
        def cv(key):
            v = curves[key]
            if isinstance(v, str): v = curves[v]
            return Curve(*v[prop])
        self.cl = cv('cl'); self.r = cv(('r', reg))
        self.FL = {}
        if B['Env']:
            for r_ in range(len(B['Env']) + 1):
                for F in itertools.combinations(B['Env'], r_):
                    self.FL[F] = cv(('F', reg, F))
        else:
            self.FL[()] = self.r   # no environment: Q_F = Q exactly
        self.cut = cv(('cut', reg)) if ('cut', reg) in curves else None
        q = C.qsd_check(B); self.qsd = q
        self.t0 = q['t_mix'] if q['t_mix'] > 0 else q['t_min']
        self.win = window(B)
        self.Pe, self.mass_r = pe(B, B['pir'])
        self.TV = {F: C.tv_gate(B, F) for F in self.FL}
        self.mass_pi = min(B['pi'][B['lab'] == a].sum() for a in (0, 1))
        self.multipart = len(reg) > 1

    def evaluate(self, eps, detail=False):
        tol = math.log(1 + eps); B = self.B
        thi = self.cl.tau_hi(eps)
        out = dict(eps=eps, tau_hi=thi, t0=self.t0, t_f=self.win['t_f'], P_e=self.Pe, TV0=self.TV[()],
                   floor=self.win['D_k'] > math.log(2), nondeg=bool(self.mass_pi > eps))
        held = min(self.mass_r) > eps and self.Pe <= eps
        out['held'] = held
        if not out['nondeg']:
            out.update(admitted=False, why='degenerate'); return out
        if not (math.isfinite(thi) and thi >= self.t0):
            out.update(admitted=False, why='tau_hi < t0'); return out
        g0 = C.span_grid(thi, self.t0, eps)
        Dcl = np.array([self.cl.D(t) for t in g0]); Dr = np.array([self.r.D(t) for t in g0])
        dl = Dcl - Dr
        out['dlaw'] = [float(dl.min()), float(dl.max())]; out['own_return'] = bool(dl.max() <= tol)
        lg = np.log(g0)
        plat_dev = (Dr - Dr[-1]) - (math.log(thi) - lg)
        plateau = np.abs(plat_dev) <= tol
        Env = B['Env']
        DF = {F: np.array([c.D(t) for t in g0]) for F, c in self.FL.items()}
        frz_ok = {(): np.ones(len(g0), bool)}
        if Env: frz_ok[tuple(Env)] = np.abs(DF[tuple(Env)] - Dr) <= tol
        cands = {}; gaps_top = {}
        for F in self.FL:
            gap = DF[F] - Dr; gaps_top['+'.join(F) or '-'] = float(gap[-1])
            ok = np.abs(gap) <= tol
            assert not (0 < len(F) < len(Env))   # no partial F arises: |E| <= 1 in every case
            cands[('a', F)] = ok
            if self.TV[F] <= eps:
                cands[('b', F)] = plateau & frz_ok[F]
        out['gaps_top'] = gaps_top; out['plateau_dev_t0'] = float(plat_dev[0])
        def npar(F): return len([a for a in F if a in B['par']])
        best = None; per = {}
        for k, ok in cands.items():
            if not ok[-1]: continue
            i = len(g0) - 1
            while i > 0 and ok[i - 1]: i -= 1
            per[k[0] + ':' + ('+'.join(k[1]) or '-')] = g0[i]
            rank = (g0[i], npar(k[1]), 0 if k[0] == 'b' else 1, len(k[1]))
            if best is None or rank < best[0]: best = (rank, k)
        out['tau_lo_by'] = per
        # margins at the top for every candidate (for the accuracy check)
        out['top_margins'] = {('a:' + ('+'.join(F) or '-')): float(tol - abs(DF[F][-1] - Dr[-1])) for F in self.FL}
        out['top_margins']['b:plateau'] = 0.0   # plateau holds identically at the top
        if best is None:
            out.update(admitted=False, band=None, why='band empty (no placement at tau_hi)' if out['own_return']
                       else 'band empty; own return'); return out
        lo = best[0][0]; kind, F = best[1]
        band = [t for t in g0 if t >= lo]
        out.update(band=[float(lo), float(thi)], placement=kind, F=list(F), conditions=[a for a in F if a in B['par']])
        ok = cands[best[1]]
        if kind == 'a':
            out['place_margin'] = float(min(tol - np.abs(DF[F] - Dr)[[i for i, t in enumerate(g0) if t >= lo]]))
        else:
            out['place_margin'] = float(min(tol - np.abs(plat_dev)[[i for i, t in enumerate(g0) if t >= lo]]))
        out['own_margin'] = float(tol - dl.max())
        inter = True
        if self.multipart and self.cut is not None:
            dd = np.array([self.cl.D(t) - self.cut.D(t) for t in band])
            out['delta'] = [float(dd.min()), float(dd.max())]; inter = bool(dd.min() >= tol)
            out['inter_margin'] = float(dd.min() - tol)
        out['interaction'] = inter
        adm = out['own_return'] and inter and not held and out['floor']
        out['admitted'] = bool(adm)
        out['why'] = 'admitted' if adm else ('own return' if not out['own_return'] else
                                             'interaction' if not inter else 'environment-held' if held else 'floor')
        return out

    def interval(self, lo=0.005, hi=0.499, n=160):
        es = np.geomspace(lo, hi, n)
        adm = [self.evaluate(e)['admitted'] for e in es]
        segs = []
        def bis(a, b, want_a):
            for _ in range(30):
                m = math.sqrt(a * b)
                if self.evaluate(m)['admitted'] == want_a: a = m
                else: b = m
            return a, b
        start = None
        for i in range(n):
            if adm[i] and (i == 0 or not adm[i - 1]):
                start = es[0] if i == 0 else bis(es[i - 1], es[i], False)[1]
            if adm[i] and (i == n - 1 or not adm[i + 1]):
                end = es[-1] if i == n - 1 else bis(es[i], es[i + 1], True)[0]
                segs.append([float(start), float(end)])
        return segs

    def tf_window(self, lo=0.005, hi=0.499, n=400):
        """The expected answers' admission set (rule T1): tau_hi(eps) >= t_f(S) and min_a pi(A_a) > eps; also the same with t0."""
        es = np.geomspace(lo, hi, n)
        def segs(flags):
            s = []; st = None
            for i, f in enumerate(flags):
                if f and st is None: st = es[i]
                if not f and st is not None: s.append([float(st), float(es[i - 1])]); st = None
            if st is not None: s.append([float(st), float(es[-1])])
            return s
        tf = [self.cl.tau_hi(e) >= self.win['t_f'] and self.mass_pi > e for e in es]
        t0 = [self.cl.tau_hi(e) >= self.t0 and self.mass_pi > e for e in es]
        return segs(tf), segs(t0)


def p3_check(cs, reg, ev, eps):
    """Dense Pade expm directly at t0 and tau_hi for D_cl, D_r, and every F-law (and cut): difference from P1 and
    P2 splines, in units of ln(1+eps)."""
    B = ev.B; thi = ev.cl.tau_hi(eps); tol = math.log(1 + eps)
    if not (math.isfinite(thi) and thi >= ev.t0): return None
    laws = {'cl': full_blocks(cs['Q'], B)}
    if B['Env']:
        laws['r'] = full_blocks(B['Qr'], B)
        for F in ev.FL: laws['F:' + ('+'.join(F) or '-')] = flaw_blocks(B, F)
    else:
        laws['cut'] = full_blocks(cut_law(cs, reg), B)
    worst = 0.0
    for t in (ev.t0, thi):
        for k, bl in laws.items():
            d = -math.log(max(direct_leaks(bl, t)))
            cv = ev.cl if k == 'cl' else ev.r if k == 'r' else ev.cut if k == 'cut' else ev.FL[
                tuple([] if k[2:] == '-' else k[2:].split('+'))]
            worst = max(worst, abs(cv.D(t) - d) / tol)
    return worst


def run_eval(name, curves, p3=True, intervals=True, log=print):
    cs = build_case(name)
    res = dict(case=name, regions={})
    for reg in REGIONS[name]:
        e1 = RegionEval(cs, reg, curves, 'P1'); e2 = RegionEval(cs, reg, curves, 'P2')
        B = e1.B
        rr = dict(parents=B['par'], env=B['Env'], Qr_minus_Q=B['Qr_eq_Q'], t0=e1.t0, qsd=dict(
            t_mix=e1.qsd['t_mix'], eps_star=e1.qsd['eps_star'], t_min=e1.qsd['t_min']), window=e1.win,
            P_e=e1.Pe, mass_r=e1.mass_r, mass_pi=e1.mass_pi, TV={('+'.join(F) or '-'): v for F, v in e1.TV.items()},
            grid=[])
        for e in GRID:
            a = e1.evaluate(e); b = e2.evaluate(e)
            # eta: largest P1/P2 difference over every exponent entering the verdict at this eps (units ln(1+eps))
            thi = a['tau_hi']; tol = math.log(1 + e)
            eta = None
            if math.isfinite(thi) and thi >= e1.t0 and a['nondeg']:
                g0 = C.span_grid(thi, e1.t0, e)
                curves_pairs = [(e1.cl, e2.cl), (e1.r, e2.r)] + [(e1.FL[F], e2.FL[F]) for F in e1.FL]
                if e1.cut is not None: curves_pairs.append((e1.cut, e2.cut))
                eta = max(abs(x.D(t) - y.D(t)) for x, y in curves_pairs for t in g0) / tol
            a['eta'] = eta; a['P2_admitted'] = b['admitted']; a['P2_why'] = b['why']
            a['tau_hi_P2'] = b['tau_hi']
            a['p3'] = p3_check(cs, reg, e1, e) if p3 and (cs['N'] <= 400 or e in (0.01, 0.05, 0.2)) else None
            rr['grid'].append(a)
            log(name, reg, e, a['why'], 'P2:', b['why'], 'eta', eta, 'p3', a['p3'])
        if intervals:
            rr['intervals_P1'] = e1.interval(); rr['intervals_P2'] = e2.interval()
        rr['T1_window_tf'], rr['D28_window_t0'] = e1.tf_window()
        res['regions']['+'.join(reg)] = rr
        log(name, reg, 'intervals', rr.get('intervals_P1'), rr.get('intervals_P2'), 'expected-answer window', rr['T1_window_tf'])
    return json.loads(json.dumps(res, default=float))


# ---------------------------------------------------------------- stored curves (outputs/criterion/textbook)
def _kstr(k):
    if k == 'cl': return 'cl'
    if k[0] in ('r', 'cut'): return k[0] + '|' + '+'.join(k[1])
    return 'F|' + '+'.join(k[1]) + '|' + '+'.join(k[2])


def _kparse(s):
    if s == 'cl': return 'cl'
    p = s.split('|')
    reg = tuple(p[1].split('+'))
    if p[0] in ('r', 'cut'): return (p[0], reg)
    return ('F', reg, tuple(x for x in p[2].split('+') if x))


def save_curves(curves, path):
    arrs = {}; alias = {}
    for k, v in curves.items():
        if isinstance(v, str): alias[_kstr(k)] = v; continue
        for p in ('P1', 'P2'):
            arrs[_kstr(k) + '::' + p + '::ts'] = np.asarray(v[p][0]); arrs[_kstr(k) + '::' + p + '::L'] = np.asarray(v[p][1])
    arrs['__alias__'] = np.array(json.dumps(alias))
    np.savez_compressed(path, **arrs)


def load_curves(path):
    z = np.load(path); out = {}
    for k in z.files:
        if k == '__alias__': continue
        ks, p, what = k.split('::')
        d = out.setdefault(_kparse(ks), {}).setdefault(p, [None, None])
        d[0 if what == 'ts' else 1] = z[k]
    out = {k: {p: tuple(v) for p, v in d.items()} for k, d in out.items()}
    for k, v in json.loads(str(z['__alias__'])).items(): out[_kparse(k)] = v
    return out


if __name__ == '__main__':
    names = sys.argv[1:]
    cv = make_curves(names)
    for n in names: print(json.dumps(run_eval(n, cv[n]))[:2000])
