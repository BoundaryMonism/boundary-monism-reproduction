"""The rows of the two objects in a bowl: every region and clause, with the leaks of each label value (the module
bmcrit.two_objects stores the larger leak)."""
import math, itertools
import numpy as np

from . import evaluate as CL
from ..two_objects import criterion as T

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
_kf = lambda t: '%.12e' % t


def _offlabel(Q, V0, labv, ts):
    """leaks summed from the states outside each value (no cancellation)"""
    return np.array([[V[labv != 0, 0].sum(), V[labv != 1, 1].sum()] for V in T.unif(Q, V0, ts)]).T


def tau_his(X):
    """first crossing of the larger leak through eps: coarse grid, then bisection by propagation from the bracket"""
    V = X.V0.copy(); t = 0.0; nxt = 0.01; out = {}; todo = sorted(GRID)
    f = lambda V: max(V[X.lab != 0, 0].sum(), V[X.lab != 1, 1].sum())
    while todo and nxt < 1e8:
        W = T.unif(X.Q, V, [nxt - t])[0]
        while todo and f(W) > todo[0]:
            e = todo.pop(0); a, b, Va = t, nxt, V
            for _ in range(45):
                m = (a + b) / 2; Vm = T.unif(X.Q, Va, [m - a])[0]
                if f(Vm) > e: b = m
                else: a, Va = m, Vm
            out[e] = a
        V, t = W, nxt; nxt *= 1.1
    for e in todo: out[e] = math.inf
    return out


def cells(row):
    """{eps: {region: evaluation}} of the row TO-<setting>-<label>."""
    _, setting, label = row.split('-')
    X = T.Ctx(setting, label); thi = tau_his(X); res = {str(e): {} for e in GRID}
    for parts in T.all_regions(X.K):
        R = T.build_region(X, parts); q = T.qsd_check(X, R); fl = T.floor_Dk(X, R); pe, mr = T.Pe(X, R); t0 = q['edge']
        Fs = [F for k in range(len(R['Eat']) + 1) for F in itertools.combinations(R['Eat'], k)]
        TV = {F: T.tv_gate(X, R, F) for F in Fs}; Dr = T.drive_chain(X, R); cuts = T.cut_laws(X, R, parts)
        allt = np.array(sorted({_kf(t): t for e in GRID if math.isfinite(thi[e]) for t in CL.spans(thi[e], t0, e)}.values()))
        ix = {_kf(t): i for i, t in enumerate(allt)}; mem = {}
        def leak(k, ts):
            if k not in mem:
                if k == 'cl': a = (X.Q, X.V0, X.lab)
                elif k == 'r': a = (R['Qr'], X.V0, X.lab)
                elif k[0] == 'F': a = T.flaw(X, R, Dr, k[1])
                elif k[0] == 'frz': a = (T.frozen_only(X, R, k[1]), X.V0, X.lab)
                else: a = (cuts[k[1]], X.V0, X.lab)
                mem[k] = _offlabel(*a, list(allt))
            return mem[k][:, [ix[_kf(t)] for t in ts]]
        st = dict(t0=t0, mass_pi=min(X.mass_pi), Dk=fl['D_k'], mass_r=mr, Pe=pe, TV=TV, Env=R['Eat'], par=R['par'], splits=list(cuts))
        for e in GRID:
            r = CL.evaluate(st, leak, thi[e], e); r['Dk'] = st['Dk']; res[str(e)]['+'.join(parts)] = r
    return res
