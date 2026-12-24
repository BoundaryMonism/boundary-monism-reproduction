"""The textbook cases at doubled grid resolution (criterion paper, Section 8.2: grid refinement).

Every continuous coordinate gets SCALE times as many grid points on the same interval, with the same potentials,
temperatures and rates; the barrier's two states and the weather's nine are unchanged. The evaluation is engine.py's.
Chains of up to 1,000 states (the barrier and Hasselmann cases) use engine.py's two propagators. The slaving chains
(7,200 states) use two quadrature orders (24 and 32 nodes) of an optimized Talbot contour inversion of exp(Gt)
(Weideman 2006) on the sparse generator; leaks below 1e-10 are set to zero and times below 1e-3 are skipped, both far
below every verdict's lower edge.

    python -m bmcrit.textbook.refine OUTDIR A1 H1       # curves and evaluations; about ten minutes for all six
                                                        # small cases, hours for each slaving case
"""
import contextlib, json, math, os, sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from . import cases as K, engine as T
from ..dense import criterion as C

SCALE = 2
BIG = 1000          # states above which the sparse route is used
LMIN, TSTART = 1e-10, 1e-3
SMALL = ['A1', 'A2', 'A2b', 'A3', 'A4', 'H1']
SLAVING = ['S1F', 'S1D', 'S2F', 'S2D']


def refined_cases(s=SCALE):
    n = lambda x: int(round(x * s))
    S = lambda a, b, c, core: (lambda: K.case_S(a, b, c, core=core, nD=n(30), nF=n(60)))
    return {'A1': lambda: K.case_A(K.MU_HI / 300, n=n(40)), 'A2': lambda: K.case_A(math.sqrt(K.MU_HI * K.MU_LO), n=n(40)),
            'A2b': lambda: K.case_A(K.MU_LO / 4, n=n(40)), 'A3': lambda: K.case_A(100 * K.MU_LO, n=n(40)),
            'A4': lambda: K.case_A(3000.0, n=n(40)), 'H1': lambda: K.case_H(n=n(40)),
            'S1F': S(1.0, 100.0, 4.0, 'F'), 'S1D': S(1.0, 100.0, 4.0, 'D'),
            'S2F': S(2.5, 200.0, 14.58, 'F'), 'S2D': S(2.5, 200.0, 14.58, 'D')}


def talbot_leaks(Gs, sts, nas, t, N=32):
    """s_p exp(G t) na_p for each pair p, by the optimized Talbot contour with N nodes; Gs sparse (csc)."""
    I = sp.identity(Gs.shape[0], format='csc', dtype=complex)
    th = -math.pi + (np.arange(N) + 0.5) * 2 * math.pi / N; th = th[th > 0]
    c = 0.6407 * th
    z = N / t * (0.5017 * th / np.tan(c) - 0.6122 + 0.2645j * th)
    dz = N / t * (0.5017 / np.tan(c) - 0.5017 * c / np.sin(c) ** 2 + 0.2645j)
    out = np.zeros(len(sts)); NA = np.stack(nas, 1).astype(complex)
    for zk, dk in zip(z, dz):
        X = spl.splu((zk * I - Gs).tocsc()).solve(NA); w = np.exp(zk * t) * dk
        for p in range(len(sts)): out[p] += (w * (sts[p] @ X[:, p])).imag
    return out * 2.0 / N


class _Sparse(sp.csc_matrix):
    def tobytes(self): return self.data.tobytes() + self.indices.tobytes() + self.indptr.tobytes()


def _grid_leaks(base):
    def f(blocks, method, m, t0):
        if blocks[0][0].shape[0] <= BIG or len(blocks) != 1: return base(blocks, method, m, t0)
        G, sts, nas = blocks[0]; Gs = sp.csc_matrix(G); nodes = 24 if method == 'pade' else 32
        ts = t0 * 2 ** (np.arange(m * (int(math.ceil(math.log2(T.TMAX / t0))) + 1)) / m)
        L = np.zeros((len(sts), len(ts))); last = None; same = 0
        for j, t in enumerate(ts):
            if t < TSTART: continue
            if same >= 8: L[:, j] = last; continue
            v = talbot_leaks(Gs, sts, nas, t, nodes); L[:, j] = v
            same = same + 1 if last is not None and np.all(abs(v - last) < 1e-9) else 0
            last = v
        L[L < LMIN] = 0.0
        return ts, L
    return f


def _full_blocks(base):
    def f(Qm, B):
        bl = base(Qm, B)
        return [(_Sparse(sp.csc_matrix(bl[0][0])), bl[0][1], bl[0][2])] if Qm.shape[0] > BIG else bl
    return f


def _replaced_law(base):
    """criterion.replaced_law with sparse half rates, for large chains (same matrix)."""
    def f(B):
        Q, N, sidx, kE = B['Q'], B['N'], B['sidx'], B['kE']
        if N <= BIG: return base(B)
        nS = len(B['uS']); uE = np.unique(kE); eidx = np.searchsorted(uE, kE); nE = len(uE)
        idx = np.full((nS, nE), -1); idx[sidx, eidx] = np.arange(N)
        assert (idx >= 0).all(), 'state space is not a product'
        off = sp.csr_matrix(Q); off.setdiag(0); off.eliminate_zeros()
        rhoE = (off @ sp.csr_matrix((np.ones(N), (np.arange(N), eidx)), shape=(N, nE))).toarray()
        rhoE[np.arange(N), eidx] = 0.0
        cS = np.bincount(sidx, weights=(B['starts'][0] + B['starts'][1]) / 2, minlength=nS); cS /= cS.sum()
        avgE = np.stack([cS @ rhoE[idx[:, e], :] for e in range(nE)])
        Qr = np.zeros((N, N))
        for x in range(N):
            s, e = sidx[x], eidx[x]
            Qr[x, idx[:, e]] += B['rho'][x]; Qr[x, idx[s, :]] += avgE[e]
        np.fill_diagonal(Qr, 0); np.fill_diagonal(Qr, -Qr.sum(1))
        return Qr
    return f


def _build_case(base):
    """engine.build_case without the dense pass over every pair of states."""
    def f(name):
        c = K.CASES[name](); Qs = c['Q'].tocsr(); N = Qs.shape[0]; sizes, atoms = c['sizes'], c['atoms']
        if N <= BIG: return base(name)
        G = np.array(np.unravel_index(np.arange(N), sizes))
        off = Qs.copy(); off.setdiag(0); off.eliminate_zeros(); r, cc = off.nonzero()
        assert ((G[:, r] != G[:, cc]).sum(0) == 1).all(), 'joint move'
        Q = Qs.toarray()
        return dict(name=name, Q=Q, N=N, sizes=dict(zip(atoms, sizes)), atoms=atoms, G=G, pi=T.gth(Q), lab=c['label'],
                    c={a: G[i] for i, a in enumerate(atoms)}, core=c['core'])
    return f


@contextlib.contextmanager
def refined(scale=SCALE):
    """engine.py evaluates the refined chains inside this context."""
    cases = dict(K.CASES); old = (T.build_case, T.full_blocks, T.grid_leaks, C.replaced_law)
    try:
        K.CASES.update(refined_cases(scale))
        T.build_case, T.full_blocks, T.grid_leaks = _build_case(old[0]), _full_blocks(old[1]), _grid_leaks(old[2])
        C.replaced_law = _replaced_law(old[3])
        yield
    finally:
        K.CASES.clear(); K.CASES.update(cases)
        T.build_case, T.full_blocks, T.grid_leaks, C.replaced_law = old


def run(names, scale=SCALE, log=print):
    """{case: (curves, evaluation)} of the refined chains."""
    with refined(scale):
        cv = T.make_curves(names, log=log)
        return {n: (cv[n], T.run_eval(n, cv[n], p3=False, log=log)) for n in names}


# ---------------------------------------------------------------- comparison of the two resolutions
def compare(base, fine):
    """base, fine: {case: evaluation}. Verdict and selection changes over the grid tolerances, the largest move of an
    admission-interval end (ends at the search's own limits excluded) and of a span."""
    verdict = lambda g: (g['admitted'], g['why'], g.get('placement'), g.get('F'), g.get('conditions'))
    n = changed = sels = sel_changed = 0; ends = []; spans = []
    for c in base:
        rb, rf = base[c]['regions'], fine[c]['regions']
        for k, e in enumerate(T.GRID):
            pick = lambda R: sorted(r for r in R if R[r]['grid'][k]['admitted'] and not any(
                set(q.split('+')) < set(r.split('+')) and R[q]['grid'][k]['admitted'] for q in R))
            sels += 1; sel_changed += pick(rb) != pick(rf)
            for r in rb:
                a, b = rb[r]['grid'][k], rf[r]['grid'][k]
                assert a['eps'] == b['eps'] == e
                n += 1; changed += verdict(a) != verdict(b)
                if a['tau_hi'] and math.isfinite(a['tau_hi']) and math.isfinite(b['tau_hi']):
                    spans.append((abs(b['tau_hi'] / a['tau_hi'] - 1), c, r, e))
        for r in rb:
            assert len(rb[r]['intervals_P1']) == len(rf[r]['intervals_P1'])
            for x, y in zip(rb[r]['intervals_P1'], rf[r]['intervals_P1']):
                ends += [(abs(q - p), c, r, i) for i, (p, q) in enumerate(zip(x, y)) if 0.005 < p < 0.499]
    return dict(verdicts=n, verdicts_changed=changed, selections=sels, selections_changed=sel_changed,
                end_move=max(ends), span_move=max(spans))


if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for name in sys.argv[2:] or SMALL:
        t = time.time(); cv, ev = run([name])[name]
        T.save_curves(cv, os.path.join(out, 'curves_%s.npz' % name))
        json.dump(ev, open(os.path.join(out, 'eval_%s.json' % name), 'w'), indent=1)
        print(name, '%.0f s' % (time.time() - t), flush=True)
