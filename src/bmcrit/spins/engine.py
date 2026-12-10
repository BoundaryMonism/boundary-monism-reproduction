"""The criterion on small spin chains with declared parts, a core part per label, and every region that is a union
of parts containing the core: admission, selection, and overlap between selected regions at one tolerance across
labels. Used for the ferromagnetic grain (criterion paper Section 8.3) and the disjointness constructions (Section 8.6).

Reused from the dense criterion (dense/criterion.py): the replaced law, the drive chain and drive laws, the frozen-only
laws, the lower edge t0, the candidate spans, the placement gate and the copy test's P_e. Reused from the textbook
engine (textbook/engine.py): the stationary solve (GTH), the region's half rates, parents and starts, the floor's label
window and the two propagators (Pade with squaring; uniformization with squaring). New here: the cut law for any split
along parts with an environment present, cross moves split into halves; the evaluation with partial frozen sets, the
interaction clause and decidedness; selection and overlap; label enumeration.
Conventions: the floor passes iff D_k > ln 2 + 1e-9 (a region whose projected chain has no faster mode than the
label's has D_k undefined and fails the floor); a law under which a label value never leaks contributes no leak.
Every label here is symmetric under the chain's spin flip, so own return and interaction read through the larger leak
equal the per-value reading."""
import sys, os, math, json, hashlib, itertools, time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from ..dense import criterion as C
from ..textbook import engine as tb

TMIN, TMAX = tb.TMIN, tb.TMAX      # 1e-5, 2e5
FLOOR_TIE = 1e-9
GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
SCAN = [float(x) for x in np.geomspace(0.005, 0.499, 160)]


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def provenance():
    here = os.path.abspath(__file__)
    return dict(engine_sha256=sha256(here), numpy=np.__version__, time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


# ---------------------------------------------------------------- chains, declarations, labels
def make_chain(name, atoms, sizes, moves, params):
    """atoms: names; sizes: dict; moves(state dict) -> list of (new state dict, rate)."""
    shape = [sizes[a] for a in atoms]
    states = list(itertools.product(*[range(n) for n in shape]))
    N = len(states); pos = {s: i for i, s in enumerate(states)}
    Q = np.zeros((N, N))
    for i, s in enumerate(states):
        d = dict(zip(atoms, s))
        for nd, r in moves(d):
            j = pos[tuple(nd[a] for a in atoms)]
            if j != i and r > 0: Q[i, j] += r
    np.fill_diagonal(Q, -Q.sum(1))
    pi = tb.gth(Q)
    assert (pi > 0).all() and np.abs(pi @ Q).max() < 1e-12 * max(1.0, np.abs(Q).max()), 'not irreducible'
    c = {a: np.array([s[k] for s in states]) for k, a in enumerate(atoms)}
    return dict(name=name, atoms=list(atoms), sizes=dict(sizes), N=N, Q=Q, c=c, pi=pi, states=states,
                params=params)


def label_array(chain, fn):
    return np.array([fn(dict(zip(chain['atoms'], s))) for s in chain['states']])


def enumerate_labels(atoms):
    """Every binary function of the core's binary atoms, non-constant, one per complement pair (canonical:
    value 0 at the all-zero configuration). The criterion is invariant under exchanging the two values (takes the
    minimum over a; b's TV and 0's Bayes error are symmetric), so complements are the same label.
    For an even number of atoms the sign of the magnetization with ties (rows convention) is added."""
    n = len(atoms); cfgs = list(itertools.product((0, 1), repeat=n))
    out = []
    for bits in itertools.product((0, 1), repeat=2 ** n - 1):
        table = (0,) + bits
        if len(set(table)) < 2: continue
        tab = dict(zip(cfgs, table))
        out.append(('tt' + ''.join(map(str, table)), (lambda tab: lambda d: tab[tuple(d[a] for a in atoms)])(tab)))
    if n % 2 == 0:
        def sgn(d):
            m = sum(2 * d[a] - 1 for a in atoms)
            return 0 if m > 0 else (1 if m < 0 else -1)
        out.append(('sign', sgn))
    return out


def regions_for(parts, core):
    """Every union of declared parts that contains the core part."""
    others = [p for p in parts if p != core]
    out = []
    for r in range(len(others) + 1):
        for sub in itertools.combinations(others, r):
            out.append((core,) + sub)
    return out


# ---------------------------------------------------------------- cut law
def cut_law(chain, S1, S2):
    """The cut law: S split into S1 (holding the core part) and S2; each side's moves averaged over the other side's
    pi-marginal (unconditional, as in the subject model). A move changing S1 (and possibly E) gets, at every s2, the rate
    sum_{s2} pi_S2(s2) Q((s1, s2, e) -> (s1', s2, e')); likewise for S2. A move changing both S1 and S2 (cross move)
    is split into its S1 half and its S2 half (the half rates), each then averaged over the other side. Moves that
    change only E are unchanged. A cross move that also changes E is not covered and raises."""
    Q, N, pi, sizes, c, atoms = chain['Q'], chain['N'], chain['pi'], chain['sizes'], chain['c'], chain['atoms']
    E = [a for a in atoms if a not in S1 and a not in S2]

    def code(at):
        k = np.zeros(N, np.int64)
        for a in at: k = k * sizes[a] + c[a]
        return k, int(np.prod([sizes[a] for a in at])) if at else 1
    i1, n1 = code(S1); i2, n2 = code(S2); ie, ne = code(E)
    p1 = np.bincount(i1, weights=pi, minlength=n1); p2 = np.bincount(i2, weights=pi, minlength=n2)
    idx = np.full((n1, n2, ne), -1); idx[i1, i2, ie] = np.arange(N)
    assert (idx >= 0).all()
    R1 = np.zeros((n1, ne, n1, ne)); R2 = np.zeros((n2, ne, n2, ne)); Qc = np.zeros((N, N))
    rr, cc = np.nonzero(Q - np.diag(np.diag(Q)))
    for x, y in zip(rr, cc):
        q = Q[x, y]; c1 = i1[x] != i1[y]; c2 = i2[x] != i2[y]; cE = ie[x] != ie[y]
        if c1 and c2:
            if cE: raise ValueError('cross move that also changes E')
            R1[i1[x], ie[x], i1[y], ie[x]] += p2[i2[x]] * q
            R2[i2[x], ie[x], i2[y], ie[x]] += p1[i1[x]] * q
        elif c1:
            R1[i1[x], ie[x], i1[y], ie[y]] += p2[i2[x]] * q
        elif c2:
            R2[i2[x], ie[x], i2[y], ie[y]] += p1[i1[x]] * q
        else:
            Qc[x, y] += q
    for x in range(N):
        a, b, e = i1[x], i2[x], ie[x]
        Qc[x, idx[:, b, :].ravel()] += R1[a, e].ravel()
        Qc[x, idx[a, :, :].ravel()] += R2[b, e].ravel()
    np.fill_diagonal(Qc, 0); np.fill_diagonal(Qc, -Qc.sum(1))
    return Qc


# ---------------------------------------------------------------- curves (closure exponents, two propagators)
class Curve:
    """ln leak_a(t) as cubic splines in ln t on the propagator's grid; D(t) = -ln max_a leak_a(t) (tb.Curve, with
    a value that never leaks dropped)."""

    def __init__(self, ts, L):
        self.ts = ts; self.L = L
        keep = [p for p in range(L.shape[0]) if (L[p] > 0).any()]
        self.never = not keep
        if self.never: return
        Lk = L[keep]; ok = (Lk > 1e-300).all(0)
        lt = np.log(ts[ok]); self.tmin = float(ts[ok][0])
        self.sp = [CubicSpline(lt, np.log(Lk[i, ok])) for i in range(len(keep))]
        self.Lmax = Lk.max(0)

    def D(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        if self.never: return np.full(t.shape, np.inf)
        assert t.min() >= self.tmin * (1 - 1e-12), 'span below the propagation grid'
        x = np.log(t)
        return -np.max([s(x) for s in self.sp], axis=0)

    def tau_hi(self, eps):
        if self.never: return math.inf
        lm = np.log(np.maximum(self.Lmax, 1e-300))
        i = next((k for k in range(len(self.ts)) if lm[k] > math.log(eps)), None)
        if i is None: return math.inf
        if i == 0: return 0.0
        f = lambda x: max(float(s(x)) for s in self.sp) - math.log(eps)
        return math.exp(brentq(f, math.log(self.ts[i - 1]), math.log(self.ts[i]), xtol=1e-13))


_CURVES = {}


def curves_of(blocks):
    """Both propagators' curves for a list of blocks (G, starts, notA), cached by content."""
    h = hashlib.sha1()
    for G, sts, nas in blocks:
        h.update(np.ascontiguousarray(G).tobytes())
        for v in list(sts) + list(nas): h.update(np.ascontiguousarray(v).tobytes())
    k = h.hexdigest()
    if k not in _CURVES:
        ts1, L1 = tb.grid_leaks(blocks, 'pade', 32, TMIN)
        ts2, L2 = tb.grid_leaks(blocks, 'unif', 24, TMIN * 2 ** (1 / 48))
        _CURVES[k] = dict(P1=Curve(ts1, L1), P2=Curve(ts2, L2))
    return _CURVES[k]


# ---------------------------------------------------------------- one region under one label
class RegionEval:
    def __init__(self, chain, lab, parts, region_parts, core):
        self.chain = chain; self.parts = parts; self.region_parts = tuple(region_parts); self.core = core
        atoms = [a for p in region_parts for a in parts[p]]
        self.atoms = [a for a in chain['atoms'] if a in atoms]
        cs = dict(Q=chain['Q'], N=chain['N'], pi=chain['pi'], lab=lab, atoms=chain['atoms'], sizes=chain['sizes'],
                  c=chain['c'])
        B = tb.build_region(cs, self.atoms)
        if B['Env']:
            pir = B['pir']
            if not (np.isfinite(pir).all() and np.abs(pir @ B['Qr']).max() < 1e-10 * np.abs(B['Qr']).max()):
                B['pir'] = C.stat_limit(B['Qr'], chain['pi'])   # long-run law from pi
        self.B = B
        q = C.qsd_check(B); self.qsd = q
        self.t0 = q['t_mix'] if q['t_mix'] > 0 else q['t_min']
        self.win = tb.window(B)
        self.Pe, self.mass_r = C.R.Pe(B, B['pir'])
        self.mass_pi = float(min(chain['pi'][lab == a].sum() for a in (0, 1)))
        Env = B['Env']
        self.Fsets = [F for r in range(len(Env) + 1) for F in itertools.combinations(Env, r)]
        self.TV = {F: C.tv_gate(B, F) for F in self.Fsets}
        self.splits = []
        others = [p for p in region_parts if p != core]
        for r in range(len(others)):
            for sub in itertools.combinations(others, r):
                S1p = (core,) + sub; S2p = tuple(p for p in others if p not in sub)
                self.splits.append((S1p, S2p))
        # laws
        lw = {'cl': tb.full_blocks(chain['Q'], B)}
        lw['r'] = tb.full_blocks(B['Qr'], B) if Env else lw['cl']
        for F in self.Fsets:
            lw[('F', F)] = tb.flaw_blocks(B, F) if Env else lw['cl']
            if 0 < len(F) < len(Env):
                lw[('frz', F)] = tb.full_blocks(C.frozen_only(B, F), B)
        self.cutmax = {}
        for S1p, S2p in self.splits:
            S1 = [a for p in S1p for a in parts[p]]; S2 = [a for p in S2p for a in parts[p]]
            Qc = cut_law(chain, S1, S2)
            self.cutmax[(S1p, S2p)] = float(np.abs(Qc - chain['Q']).max() / np.abs(chain['Q']).max())
            lw[('cut', S1p, S2p)] = tb.full_blocks(Qc, B)
        self.laws = {k: curves_of(v) for k, v in lw.items()}

    def cv(self, key, P):
        return self.laws[key][P]

    def _eval(self, eps, P):
        tol = math.log1p(eps); B = self.B; Env = B['Env']
        cl = self.cv('cl', P); thi = cl.tau_hi(eps)
        out = dict(eps=eps, tau_hi=thi, t0=self.t0, P_e=self.Pe, mass_r=self.mass_r, TV0=self.TV[()],
                   D_k=self.win['D_k'], floor=bool(self.win['D_k'] > math.log(2) + FLOOR_TIE),
                   nondeg=bool(self.mass_pi > eps), margin=None)
        held = min(self.mass_r) > eps and self.Pe <= eps
        out['held'] = bool(held)
        if not out['nondeg']:
            out.update(admitted=False, why='degenerate'); return out
        out['edge_margin'] = float(cl.D(self.t0)[0] - math.log(1 / eps))
        if not (math.isfinite(thi) and thi >= self.t0):
            out.update(admitted=False, why='tau_hi < t0', margin=abs(out['edge_margin'])); return out
        g0 = np.array(C.span_grid(thi, self.t0, eps)); out['n_spans'] = len(g0)
        Dcl = cl.D(g0); Dr = self.cv('r', P).D(g0); dl = Dcl - Dr
        out['dlaw'] = [float(dl.min()), float(dl.max())]; own = bool(dl.max() <= tol); out['own_return'] = own
        plat_dev = (Dr - Dr[-1]) - (math.log(thi) - np.log(g0)); plateau = np.abs(plat_dev) <= tol
        DF = {F: self.cv(('F', F), P).D(g0) for F in self.Fsets}
        frz = {F: self.cv(('frz', F), P).D(g0) for F in self.Fsets if 0 < len(F) < len(Env)}
        ones = np.ones(len(g0), bool)
        frz_ok = {(): ones}
        for F, v in frz.items(): frz_ok[F] = np.abs(v - Dr) <= tol
        if Env: frz_ok[tuple(Env)] = np.abs(DF[tuple(Env)] - Dr) <= tol
        cands = {}; topm = {}
        for F in self.Fsets:
            ok = np.abs(DF[F] - Dr) <= tol
            m = tol - abs(DF[F][-1] - Dr[-1])
            if 0 < len(F) < len(Env):
                ok = ok & frz_ok[F]; m = min(m, tol - abs(frz[F][-1] - Dr[-1]))
            cands[('a', F)] = ok; topm[('a', F)] = m
            if self.TV[F] <= eps:
                cands[('b', F)] = plateau & frz_ok.get(F, ones)
                topm[('b', F)] = (tol - abs(frz[F][-1] - Dr[-1])) if F in frz else (
                    tol - abs(DF[F][-1] - Dr[-1]) if (F and len(F) == len(Env)) else math.inf)
        par = B['par']
        best = None; per = {}
        for k, ok in cands.items():
            if not ok[-1]: continue
            i = len(g0) - 1
            while i > 0 and ok[i - 1]: i -= 1
            per[k[0] + ':' + ('+'.join(k[1]) or '-')] = float(g0[i])
            rank = (g0[i], len([a for a in k[1] if a in par]), 0 if k[0] == 'b' else 1, len(k[1]))
            if best is None or rank < best[0]: best = (rank, k)
        out['tau_lo_by'] = per
        out['gaps_top'] = {('+'.join(F) or '-'): float(DF[F][-1] - Dr[-1]) for F in self.Fsets}
        eta_laws = [('cl',), ('r',)] + [('F', F) for F in self.Fsets] + [('frz', F) for F in frz]
        if best is None:
            # closest candidate to placing at the top (negative top margin)
            out.update(admitted=False, band=None,
                       why='band empty' + ('' if own else '; own return'),
                       margin=float(-max(topm.values())) if topm else None)
            out['_eta_keys'] = eta_laws; out['_g0'] = g0
            return out
        lo = best[0][0]; kind, F = best[1]
        band = g0[g0 >= lo]
        out.update(band=[float(lo), float(thi)], placement=kind, F=list(F), conditions=[a for a in F if a in par])
        inter = True; ms = [tol - dl.max(), topm[best[1]], out['edge_margin']]
        if len(self.region_parts) > 1:
            dd = np.min([Dcl[g0 >= lo] - self.cv(('cut',) + s, P).D(band) for s in self.splits], axis=0)
            out['delta'] = [float(dd.min()), float(dd.max())]; inter = bool(dd.min() >= tol)
            ms.append(dd.min() - tol)
            eta_laws += [('cut',) + s for s in self.splits]
        out['interaction'] = inter
        adm = own and inter and (not held) and out['floor']
        out['admitted'] = bool(adm)
        if adm:
            out['why'] = 'admitted'; out['margin'] = float(min(ms))
        elif not own:
            out['why'] = 'own return'; out['margin'] = float(dl.max() - tol)
        elif not inter:
            out['why'] = 'interaction'; out['margin'] = float(tol - out['delta'][0])
        elif held:
            out['why'] = 'environment-held'; out['margin'] = None
        else:
            out['why'] = 'floor'; out['margin'] = None
        out['_eta_keys'] = eta_laws; out['_g0'] = g0
        return out

    def evaluate(self, eps):
        a = self._eval(eps, 'P1'); b = self._eval(eps, 'P2')
        eta = None
        if '_g0' in a:
            g0 = a.pop('_g0'); keys = a.pop('_eta_keys'); b.pop('_g0', None); b.pop('_eta_keys', None)
            eta = 0.0
            for k in keys:
                k2 = k[0] if len(k) == 1 else k
                x, y = self.cv(k2, 'P1').D(g0), self.cv(k2, 'P2').D(g0)
                fin = np.isfinite(x) & np.isfinite(y)
                if fin.any(): eta = max(eta, float(np.abs(x[fin] - y[fin]).max()))
        if a['why'] == 'tau_hi < t0':
            eta = abs(float(self.cv('cl', 'P1').D(self.t0)[0] - self.cv('cl', 'P2').D(self.t0)[0]))
        a['eta'] = eta
        a['P2_admitted'] = b['admitted']; a['P2_why'] = b['why']
        agree = a['admitted'] == b['admitted'] and a['why'] == b['why']
        a['decided'] = bool(agree and (a['margin'] is None or eta is None or a['margin'] > eta))
        # admission excluded without any propagator: degenerate label, floor, environment-held, or a split across
        # which the cut law equals Q (delta = 0 exactly, so fails wherever the band is non-empty)
        a['blocked'] = bool((not a['nondeg']) or (not a['floor']) or a['held'] or
                            (len(self.region_parts) > 1 and min(self.cutmax.values()) < 1e-12))
        return a

    def summary(self):
        return dict(region='+'.join(self.region_parts), atoms=self.atoms, env=self.B['Env'], parents=self.B['par'],
                    t0=self.t0, t_mix=self.qsd['t_mix'], eps_star=self.qsd['eps_star'], window=self.win, P_e=self.Pe,
                    mass_r=self.mass_r, mass_pi=self.mass_pi, TV={('+'.join(F) or '-'): v for F, v in self.TV.items()},
                    Qr_minus_Q=self.B['Qr_eq_Q'], cut_minus_Q={'%s|%s' % ('+'.join(s1), '+'.join(s2)): v
                                                           for (s1, s2), v in self.cutmax.items()})


# ---------------------------------------------------------------- selection and overlap
def _selected(adm, parts):
    """on a map {(label, region): admitted}: selected iff admitted and no proper sub-region of the same label is
    admitted; returns the selection and the overlapping pairs (distinct regions sharing an atom)."""
    by_label = {}
    for (ln, reg), v in adm.items(): by_label.setdefault(ln, {})[reg] = v
    sel = []
    for ln, regs in by_label.items():
        for reg, v in regs.items():
            if v and not any(set(r2) < set(reg) and regs[r2] for r2 in regs):
                sel.append((ln, reg))
    atoms_of = lambda reg: {a for p in reg for a in parts[p]}
    overl = []
    for i in range(len(sel)):
        for j in range(i + 1, len(sel)):
            r1, r2 = sel[i][1], sel[j][1]
            if set(r1) != set(r2) and atoms_of(r1) & atoms_of(r2):
                overl.append([list(sel[i]), list(sel[j])])
    return sel, overl


def select(verdicts, parts, max_enum=12):
    """verdicts: {(label_name, region_parts tuple): eval dict} at one eps, every region of each label. Selection and
    overlaps from the P1 verdicts. The overlap status is undecided when some assignment of the undecided, unblocked
    verdicts (each admitted or not; all 2^k when k <= max_enum, else the two extremes) changes whether any overlap
    exists."""
    adm = {k: bool(v['admitted']) for k, v in verdicts.items()}
    sel, overl = _selected(adm, parts)
    free = [k for k, v in verdicts.items() if not v['decided'] and not v.get('blocked', False)]
    has = bool(overl); undecided = False
    combos = itertools.product((False, True), repeat=len(free)) if len(free) <= max_enum else \
        [(False,) * len(free), (True,) * len(free)]
    for combo in combos:
        a2 = dict(adm); a2.update(dict(zip(free, combo)))
        if bool(_selected(a2, parts)[1]) != has:
            undecided = True; break
    return sel, overl, undecided


def jsonable(o):
    if isinstance(o, dict): return {(k if isinstance(k, str) else str(k)): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return jsonable(o.tolist())
    if isinstance(o, float) and not math.isfinite(o): return str(o)
    return o
