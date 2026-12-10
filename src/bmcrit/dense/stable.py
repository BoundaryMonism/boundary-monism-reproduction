"""The holder cases' reported values (Table C1, Figure 2, Appendix D), regenerated with stable numerics.

Every stationary law (pi, pi_r, pi_E and the slice laws of the drive laws) comes from Grassmann-Taksar-Heyman
elimination, which is subtraction-free; pi_r of a reducible replaced law is the Cesaro limit from pi. Propagator 1
(verdicts) is an eigendecomposition in 80-digit arithmetic (mpmath) for every law; propagator 2 is the dense Pade
exponential, compared on D_cl, D(Q_r), the frozen and averaged laws at t0, tau_lo and tau_hi of every grid eps (eta, in
units of ln(1+eps)). A 120-digit propagation checks the 80-digit one at tau_hi(0.05). The criterion's logic is
criterion.py's, unchanged; stable_numerics() switches its numerics and restores them on exit.

    regenerate(names)    records per case and grid eps, the closure curves of Figure 2, and the precision check"""
import sys, json, math, contextlib
import numpy as np, scipy.linalg as la
import mpmath as mp
from . import rows as R
from . import criterion as C
from . import holders as H

DPS = 80


def gth(Q):
    """Stationary law of an irreducible generator by Grassmann-Taksar-Heyman elimination (no subtractions)."""
    n = Q.shape[0]
    if n == 1:
        return np.ones(1)
    A = np.array(Q, dtype=float).copy()
    np.fill_diagonal(A, 0.0)
    for k in range(n - 1, 0, -1):
        s = A[k, :k].sum()
        if s <= 0:
            raise ValueError('reducible')
        A[:k, k] /= s
        A[:k, :k] += np.outer(A[:k, k], A[k, :k])
    p = np.zeros(n); p[0] = 1.0
    for k in range(1, n):
        p[k] = p[:k] @ A[:k, k]
    return p / p.sum()


def classes(Q):
    """Closed communicating classes of a generator (for Cesaro limits of reducible chains)."""
    import scipy.sparse.csgraph as cg
    G = (np.abs(Q) > 0).astype(int); np.fill_diagonal(G, 0)
    nc, lab = cg.connected_components(G, directed=True, connection='strong')
    closed = []
    for c in range(nc):
        idx = np.nonzero(lab == c)[0]
        out = G[np.ix_(idx, np.setdiff1d(np.arange(len(Q)), idx))].sum() if len(idx) < len(Q) else 0
        if out == 0:
            closed.append(idx)
    return lab, closed


def stationary(Q):
    try:
        return gth(Q)
    except ValueError:
        return cesaro(Q, np.ones(len(Q)) / len(Q))


def cesaro(M, p0):
    """Cesaro limit of p0 exp(tM): mass flows into closed classes; each class carries its GTH law.
    Absorption probabilities from transient states by a linear solve."""
    n = M.shape[0]
    if n == 1:
        return np.ones(1)
    lab, closed = classes(M)
    inclosed = np.zeros(n, bool)
    for c in closed: inclosed[c] = True
    T = np.nonzero(~inclosed)[0]
    out = np.zeros(n)
    if len(T):
        # absorption probability into each closed class from each transient state
        MT = M[np.ix_(T, T)]
        for c in closed:
            b = M[np.ix_(T, c)].sum(1)
            h = la.solve(-MT, b)
            mass = p0[c].sum() + p0[T] @ h
            out[c] = mass * gth(M[np.ix_(c, c)])
    else:
        for c in closed:
            out[c] = p0[c].sum() * gth(M[np.ix_(c, c)])
    out = np.maximum(out, 0)
    return out / out.sum()


class MpEig:
    """Exact-arithmetic-grade propagator: eigendecomposition of a small generator at 40 digits."""
    def __init__(self, Q):
        self.Q = np.array(Q, float)
        A = mp.matrix(self.Q.tolist())
        try:
            self.w, V = mp.eig(A)
            self.V = V; self.Vi = mp.inverse(V)
        except RuntimeError:
            # reversible generator: symmetrize with the stationary law and use the symmetric solver
            p = gth(self.Q); n = len(p)
            F = p[:, None] * self.Q
            assert np.allclose(F, F.T, atol=1e-12 * max(1.0, abs(F).max())), 'nonreversible and QR failed'
            sq = [mp.sqrt(mp.mpf(float(x))) for x in p]
            Sm = mp.matrix(n, n)
            for i in range(n):
                for j in range(n):
                    Sm[i, j] = sq[i] * mp.mpf(float(self.Q[i, j])) / sq[j]
            Sm = (Sm + Sm.T) / 2
            w, U = mp.eigsy(Sm)
            self.w = [w[k] for k in range(n)]
            V = mp.matrix(n, n); Vi = mp.matrix(n, n)
            for i in range(n):
                for k in range(n):
                    V[i, k] = U[i, k] / sq[i]
                    Vi[k, i] = U[i, k] * sq[i]
            self.V = V; self.Vi = Vi
        self.cache = {}

    def coef(self, mu, f):
        key = (mu.tobytes(), np.asarray(f, float).tobytes())
        if key not in self.cache:
            n = len(mu)
            left = [mp.fsum(mp.mpf(float(mu[i])) * self.V[i, k] for i in range(n) if mu[i] != 0) for k in range(n)]
            right = [mp.fsum(self.Vi[k, j] for j in range(n) if f[j] != 0) for k in range(n)]
            self.cache[key] = [left[k] * right[k] for k in range(n)]
        return self.cache[key]

    def prop(self, mu, f, t):
        c = self.coef(mu, f)
        return float(mp.re(mp.fsum(c[k] * mp.exp(self.w[k] * t) for k in range(len(c)))))


def flaw_keep_mp(self, t):
    if not hasattr(self, '_mp'):
        self._mp = [MpEig(G) for (_, G, _, _) in self.blocks]
    k = [0.0, 0.0]
    for (lam, G, _, mus), M in zip(self.blocks, self._mp):
        for a in (0, 1):
            k[a] += M.prop(mus[a], (self.labS == a).astype(float), t)
    return k


def _make(atoms, sizes, moves, label, region, _orig=H.make):
    """the holder chain with pi_r the Cesaro limit from pi (Q_r can be reducible, a one-way environment)"""
    B = _orig(atoms, sizes, moves, label, region)
    B['pir'] = cesaro(B['Qr'], B['pi'])
    B['Pe_r'] = R.Pe(B, B['pir'])
    for k in [k for k in B if isinstance(k, tuple) and k and k[0] == 'tv']:
        del B[k]
    return B


@contextlib.contextmanager
def stable_numerics():
    old = (R.stationary, H.make)
    R.stationary = stationary; H.make = _make
    try:
        with mp.workdps(DPS), C.numerics(stat_limit=cesaro, USE_EXPM=True, ExpmSpec=MpEig, **{'FLaw.keep': flaw_keep_mp}):
            yield
    finally:
        R.stationary, H.make = old


def D2(Q, starts, lab, t):
    E = la.expm(Q * t); k = [float(starts[a] @ E @ (lab == a)) for a in (0, 1)]
    return -math.log(max(1 - min(k), 1e-300))


def D2_flaw(fl, t):
    k = [0.0, 0.0]
    for lam, G, _, mus in fl.blocks:
        E = la.expm(G * t)
        for a in (0, 1):
            k[a] += float(mus[a] @ E @ (fl.labS == a).astype(float))
    return -math.log(max(1 - min(k), 1e-300))


CASES = [('fixed bowl', lambda: H.case_fixed_bowl()),
         ('strong tilt 1e-6', lambda: H.case_tilt(1e-6, 3.0)),
         ('strong tilt 1e-3', lambda: H.case_tilt(1e-3, 3.0)),
         ('strong tilt 30', lambda: H.case_tilt(30.0, 3.0)),
         ('strong tilt 3000', lambda: H.case_tilt(3000.0, 3.0)),
         ('weak tilt 1e-6', lambda: H.case_tilt(1e-6, 0.3)),
         ('trap 1e-6', lambda: H.case_trap(1e-6)),
         ('trap 1e-3', lambda: H.case_trap(1e-3)),
         ('fixed trap', lambda: H.case_trap(0.0)),
         ('flame fixed', lambda: H.case_flame(False)),
         ('flame supply', lambda: H.case_flame(True)),
         ('bound pair', lambda: H.case_pair()),
         ('two-tilt', lambda: H.case_combo())]


def full_qsd(B):
    """Full-chain killed quantities per label value: lambda1, t_exit, and relaxation of the full killed chain."""
    out = []
    for a in (0, 1):
        A = np.nonzero(B['lab'] == a)[0]
        K = mp.matrix(B['Q'][np.ix_(A, A)].tolist())
        ev = sorted(float(-mp.re(x)) for x in mp.eig(K, left=False, right=False))
        out.append(dict(l1=ev[0], l2=ev[1] if len(ev) > 1 else None))
    return out




if __name__ == '__main__':
    r = regenerate()
    for x in r['records']: print(json.dumps(x))


def regenerate(names=None, log=print):
    """records (one per case and grid eps), Figure 2's curves and the 120-digit check, for the cases in names
    (default all)."""
    with stable_numerics():
        return _regenerate(names, log)


def _regenerate(names, log):
    recs = []; curves = {}; meta = {}

    class _W:
        def write(self, line): recs.append(json.loads(line))
        def flush(self): pass
    fo = _W()
    for name, mk in CASES:
        if names and name not in names: continue
        C._CACHE.clear()
        B = mk()
        pmin = float(min(B['pi'][B['lab'] == a].sum() for a in (0, 1)))
        q = C.qsd_check(B) if pmin > 0 else None
        t0 = (q['t_mix'] if q['t_mix'] > 0 else q['t_min']) if q else None
        fq = full_qsd(B) if pmin > 0 else None
        for eps in C.GRID:
            rec = dict(case=name, eps=eps, parents=B['par'], pi_min=pmin, mass=[float(B['pi'][B['lab'] == a].sum()) for a in (0, 1)])
            if pmin <= eps:
                rec.update(verdict='degenerate'); fo.write(json.dumps(rec) + '\n'); continue
            out = C.evaluate(B, eps, t0)
            thi = out['tau_hi']
            rec.update(t0=t0, eps_star=q['eps_star'], qsd=q['per_value'], full=fq, tau_hi=thi, band=out['band'],
                       placement=out.get('placement'), F=out.get('F'), conditions=out.get('conditions'),
                       verdict=out['why'], admitted=out['admitted'], P_e=out['P_e'], TV0=C.tv_gate(B),
                       TVF={('+'.join(F) or '-'): C.tv_gate(B, F) for F in B['FL']},
                       dlaw=out['dlaw_range'], tau_lo_by=out.get('tau_lo_by'))
            if math.isfinite(thi) and thi > 0:
                rec['field_removal_top'] = C.Dval(B, 'cl', thi) - B['FL'][()].D(thi)
                rec['gaps_top'] = {('+'.join(F) or '-'): B['FL'][F].D(thi) - C.Dval(B, 'r', thi) for F in B['FL']}
                # eta: second propagator at t0, tau_lo, tau_hi
                pts = [t for t in [t0, thi] + ([out['band'][0]] if out['band'] else []) if t and t > 0]
                errs = []
                for t in pts:
                    errs.append(abs(C.Dval(B, 'cl', t) - D2(B['Q'], B['starts'], B['lab'], t)))
                    errs.append(abs(C.Dval(B, 'r', t) - D2(B['Qr'], B['starts'], B['lab'], t)))
                    for F in (tuple(), tuple(B['Env'])):
                        errs.append(abs(B['FL'][F].D(t) - D2_flaw(B['FL'][F], t)))
                rec['eta_units'] = max(errs) / math.log(1 + eps)
                # smallest deciding margin, in nats, for the verdict
                tol = math.log(1 + eps)
                if out['band'] is None:
                    rec['margin'] = min(abs(v) for v in rec['gaps_top'].values()) - tol if rec['TV0'] > eps else None
                elif not out['admitted'] and out['why'] == 'own return':
                    rec['margin'] = out['dlaw_range'][1] - tol
            fo.write(json.dumps(rec, default=float) + '\n'); fo.flush()
        if name in ('fixed bowl', 'strong tilt 1e-6', 'strong tilt 30', 'weak tilt 1e-6', 'two-tilt'):
            eps = 0.05
            thi = C.tau_hi(B, eps)
            ts = np.geomspace(min(0.02, t0 / 3), thi * 4, 160)
            cv = dict(t=list(ts), cl=[C.Dval(B, 'cl', t) for t in ts], r=[C.Dval(B, 'r', t) for t in ts],
                      frz=[B['FL'][tuple(B['Env'])].D(t) for t in ts], avg=[B['FL'][()].D(t) for t in ts],
                      t0=t0, tau_hi=thi, eps=eps)
            out = C.evaluate(B, eps, t0)
            cv['band'] = out['band']; cv['placement'] = out.get('placement'); cv['F'] = out.get('F')
            if name == 'two-tilt':
                cv['F_t'] = [B['FL'][('t',)].D(t) for t in ts]
            curves[name] = cv
        log(name, 'done')
        # 60-digit check of the 40-digit propagator at tau_hi(0.05)
        if pmin > 0.05:
            thi = C.tau_hi(B, 0.05)
            if math.isfinite(thi) and thi > 0:
                d40 = C.Dval(B, 'cl', thi)
                with mp.workdps(120):
                    M60 = MpEig(B['Q'])
                    k = [M60.prop(B['starts'][a], (B['lab'] == a).astype(float), thi) for a in (0, 1)]
                meta[name] = dict(mpcheck_tau_hi=thi, D80=d40, D120=-math.log(1 - min(k)))
    return json.loads(json.dumps(dict(records=recs, curves=curves, meta=meta), default=float))


if __name__ == '__main__':
    r = regenerate()
    for x in r['records']: print(json.dumps(x))
