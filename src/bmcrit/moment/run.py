"""Run every task behind the stored outputs. One JSON per task in OUT; a task whose file exists is skipped, so an
interrupted run resumes where it stopped.

    python -m bmcrit.moment.run OUT [processes] [task,...]

Worlds: 'one' holds one regime (disturbance step variance q, reading noise variance lam); 'vol' switches the world's
volatility at rate kc with the noise fixed; 'design' switches the regulator's two regimes at rate kc; 'lif' is a
one-regime world with the self-record's wear and repair left in; 'design_held' holds the gain in the regulator's world.
"""
import os, sys, json, time, traceback
from multiprocessing import Pool
import numpy as np
from . import chain

QS = [0.002, 0.0447, 1.0]
LAMS = [0.02, 0.2, 2.0, 6.32, 20.0]
KCS = [0.0005, 0.005, 0.05]


def tasks():
    T = []
    for lam in [2.0, 20.0]:
        for kc in KCS: T.append(('vol', dict(lam=lam, kc=kc)))
    for kc in KCS: T.append(('design', dict(kc=kc)))
    T.append(('lif', dict(q=0.002, lam=20.0))); T.append(('lif', dict(q=1.0, lam=0.02)))
    for q in QS:
        for lam in LAMS: T.append(('one', dict(q=q, lam=lam)))
    T.append(('design_held', dict(kc=0.0005)))
    return T


def tname(kind, a):
    return kind + '_' + '_'.join(f'{k}{v:g}' for k, v in sorted(a.items()))


def std_starts(ch, base, tag=''):
    S = {}
    S['R_dn' + tag] = ch.shift(base, chain.A_R, -1); S['R_up' + tag] = ch.shift(base, chain.A_R, +1)
    return S


def sigma_arm(P, h0=1e-3, steps=40):
    """The self-record working (arm S), in a one-regime world."""
    ch = chain.Chain(P, 'one', 'read')
    base = ch.pi; st = dict(base=base); st.update(std_starts(ch, base))
    st['D_dn'] = ch.shift(base, chain.A_D, -1); st['D_up'] = ch.shift(base, chain.A_D, +1)
    st['S_dn'] = ch.shift(base, chain.A_S, -1); st['S_up'] = ch.shift(base, chain.A_S, +1)
    margS = np.bincount(ch.G[chain.A_S], weights=base, minlength=3)
    pairs = dict(mom=('R_dn', 'R_up', 'mis'), momW=('D_dn', 'D_up', 'mis'), spR=('R_dn', 'R_up', 'tv'),
                 spS=('S_dn', 'S_up', 'tv'), mS=('S_dn', 'S_up', 'tvS'), spD=('D_dn', 'D_up', 'tv'))
    for s in range(3):
        if margS[s] >= 0.01:
            b = ch.restrict(base, chain.A_S, s); st.update(std_starts(ch, b, f'|{s}')); pairs[f'mom|{s}'] = (f'R_dn|{s}', f'R_up|{s}', 'mis')
    Kmean = float(base @ ch.K); Kmean_actual = float(ch.pi_actual @ ch.K)
    margA = np.bincount(ch.G[chain.A_S], weights=ch.pi_actual, minlength=3)
    r = chain.analyse(ch, st, pairs, h0=h0, steps=steps)
    return dict(res=r, Kmean=Kmean, sigma_marginal=margS.tolist(), Kmean_actual=Kmean_actual, sigma_marginal_actual=margA.tolist(), n=ch.n, p_intact=ch.p_int, T_intact=ch.T_intact, resid=ch.resid, build_sec=round(ch.build_sec, 1))


def held_arm(P, lam, K, h0=1e-3, steps=40):
    """R's gain held at K with the self-record removed, in a one-regime world (arm F at the mean gain, arms H)."""
    ch = chain.Chain(P, 'one', 'held', hold=K)
    base = ch.pi; st = dict(base=base); st.update(std_starts(ch, base))
    st['D_dn'] = ch.shift(base, chain.A_D, -1); st['D_up'] = ch.shift(base, chain.A_D, +1)
    pairs = dict(mom=('R_dn', 'R_up', 'mis'), momW=('D_dn', 'D_up', 'mis'), spR=('R_dn', 'R_up', 'tv'))
    r = chain.analyse(ch, st, pairs, h0=h0, steps=steps)
    return dict(res=r, K=K, s=chain.s_of(lam), tau_an=1 / (K * chain.s_of(lam)), n=ch.n, p_intact=ch.p_int, T_intact=ch.T_intact, resid=ch.resid)


def run_one(q, lam, h0=1e-3, steps=40):
    P = chain.world_params('one', q=q, lam=lam)
    out = dict(S=sigma_arm(P, h0=h0, steps=steps))
    for tag, K in [('F', out['S']['Kmean'])] + [(f'H{K:g}', K) for K in chain.GAINS]:
        out[tag] = held_arm(P, lam, K, h0=h0, steps=steps)
    return out


def run_two(kind, a, held=None, wear=False, h0=1e-3, steps=40):
    if kind == 'lif':
        P = chain.world_params('one', q=a['q'], lam=a['lam']); ch = chain.Chain(P, 'one', 'read', wear=True)
        regimes = []
    else:
        P = chain.world_params(kind if kind != 'design_held' else 'design', **a)
        ch = chain.Chain(P, 'two', 'held' if held else 'read', hold=held)
        regimes = [0, 1]
    base = ch.pi; st = dict(base=base); pairs = {}
    sigma = not held
    for c in [None] + regimes:
        tag = '' if c is None else f'|C{c}'
        b = base if c is None else ch.restrict(base, chain.A_C, c)
        st.update(std_starts(ch, b, tag)); pairs['mom' + tag] = ('R_dn' + tag, 'R_up' + tag, 'mis'); pairs['spR' + tag] = ('R_dn' + tag, 'R_up' + tag, 'tv')
        if sigma:
            st['S_dn' + tag] = ch.shift(b, chain.A_S, -1); st['S_up' + tag] = ch.shift(b, chain.A_S, +1)
            pairs['spS' + tag] = ('S_dn' + tag, 'S_up' + tag, 'tv'); pairs['mS' + tag] = ('S_dn' + tag, 'S_up' + tag, 'tvS')
    r = chain.analyse(ch, st, pairs, h0=h0, steps=steps)
    info = dict(res=r, n=ch.n, p_intact=ch.p_int, T_intact=ch.T_intact, resid=ch.resid, build_sec=round(ch.build_sec, 1))
    if sigma:
        info['Kmean'] = float(base @ ch.K); info['sigma_marginal'] = np.bincount(ch.G[chain.A_S], weights=base, minlength=3).tolist()
        info['Kmean_actual'] = float(ch.pi_actual @ ch.K); info['sigma_marginal_actual'] = np.bincount(ch.G[chain.A_S], weights=ch.pi_actual, minlength=3).tolist()
        for c in regimes:
            b = ch.restrict(base, chain.A_C, c); info[f'Kmean|C{c}'] = float(b @ ch.K)
            info[f'sigma_marginal|C{c}'] = np.bincount(ch.G[chain.A_S], weights=b, minlength=3).tolist()
            info[f'mass|C{c}'] = float(base[ch.G[chain.A_C] == c].sum())
    return info


def do(task):
    kind, a = task; name = tname(kind, a); f = os.path.join(OUT, name + '.json')
    if os.path.exists(f): return name, 'skip'
    t0 = time.time()
    try:
        if kind == 'one':
            res = run_one(**a)
        elif kind == 'design_held':
            res = {f'H{K:g}': run_two('design', a, held=K) for K in (7.07, 0.01)}
        else:
            res = run_two(kind, a)
        res = dict(task=name, kind=kind, args=a, result=res, sec=round(time.time() - t0, 1), hashes=chain.code_hash(),
                   delta=chain.DELTA, umax=chain.U_MAX)
        json.dump(res, open(f + '.tmp', 'w'), indent=1, default=float); os.replace(f + '.tmp', f)
        return name, f'done {time.time() - t0:.0f}s'
    except Exception:
        return name, 'ERROR ' + traceback.format_exc()


OUT = None
def main():
    global OUT
    OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
    npr = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    T = tasks()
    if len(sys.argv) > 3: T = [t for t in T if tname(*t) in sys.argv[3].split(',')]
    with Pool(npr, initializer=globals().__setitem__, initargs=('OUT', OUT)) as pool:
        for name, msg in pool.imap_unordered(do, T):
            print(time.strftime('%H:%M:%S'), name, msg, flush=True)


if __name__ == '__main__':
    main()
