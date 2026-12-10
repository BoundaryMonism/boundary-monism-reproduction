"""Setting, reading, direction and running for the attentional level of the
Sandved-Smith et al. (2021) three-level model, read as the candidate self-record of the
level-1 perceptual record, under the reading-noise intervention lam (process only).

Usage: python -m bmcrit.active_inference.run_loop <arm> <out.json> [--N 4000 --T 4000 --burn 500]
  arm in: code, belief, code_fixed_hi, code_fixed_lo, code_surrogate, belief_surrogate
Every output carries config, seeds and the sha256 of model.py and this file.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
from . import model
from .model import Sim, GAINS

HERE = os.path.dirname(os.path.abspath(__file__))
LAMS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
LAM_REF = 0.5
EPS = [0.01, 0.05, 0.1]
DK = float(GAINS[0] - GAINS[1])              # spread of gains the candidate can set: 1.5
GBINS = np.linspace(0.5, 2.0, 31)             # bins for a continuous gain (belief arm)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def run_one(arm, lam, N, T, burn, seed, replay=None, record=False):
    base = arm.replace('_surrogate', '').replace('_fixed_hi', '').replace('_fixed_lo', '')
    kw = dict(arm=base, lam=lam, seed=seed, counterfactual=True)
    if arm.endswith('_fixed_hi'):
        kw.update(gamma_mode='fixed', gamma_fixed=float(GAINS[0]))
    elif arm.endswith('_fixed_lo'):
        kw.update(gamma_mode='fixed', gamma_fixed=float(GAINS[1]))
    elif arm.endswith('_surrogate'):
        kw.update(gamma_mode='replay', replay=replay)
    sim = Sim(N, **kw)
    acc = dict(g_sum=np.zeros(N), focus_sum=np.zeros(N), run_sum=np.zeros(N),
               hit=np.zeros(N), ndev=np.zeros(N), cr=np.zeros(N), nstd=np.zeros(N),
               ghist=np.zeros((N, len(GBINS) - 1)), half=np.zeros((2, N)))
    rec_g = np.zeros((N, T), dtype=np.float64) if record else None
    rec_x2 = np.zeros((N, T), dtype=np.int8) if record else None
    for t in range(T):
        out = sim.step()
        if record:
            rec_g[:, t] = out['gA1']; rec_x2[:, t] = out['x2']
        if t < burn:
            continue
        g = out['gA1']
        acc['g_sum'] += g
        acc['focus_sum'] += (out['x2'] == 0)
        idx = np.clip(np.searchsorted(GBINS, g, side='right') - 1, 0, len(GBINS) - 2)
        acc['ghist'][np.arange(N), idx] += 1
        acc['half'][0 if t < burn + (T - burn) // 2 else 1] += g
        # running: does the candidate's next-state law depend on the current reading's value?
        if arm.endswith('_fixed_hi') or arm.endswith('_fixed_lo') or arm.endswith('_surrogate'):
            runs = np.zeros(N, dtype=bool)          # frozen or replayed: no dependence
        elif base == 'code':
            runs = out['u2'] != out['u2_cf']        # x2' ~ B_{u2}[:, x2]; B2a, B2b columns differ
        else:
            runs = np.abs(out['X2n'] - out['X2n_cf']).max(axis=1) > 1e-9
        acc['run_sum'] += runs
        pred = np.argmax(out['X1bar'], axis=1)
        dev = out['s1'] == 1
        acc['hit'] += dev & (pred == 1); acc['ndev'] += dev
        acc['cr'] += (~dev) & (pred == 0); acc['nstd'] += ~dev
    M = T - burn
    per = dict(gbar=acc['g_sum'] / M, pfocus=acc['focus_sum'] / M, run=acc['run_sum'] / M,
               ghist=acc['ghist'] / M)
    hr = acc['hit'].sum() / acc['ndev'].sum(); crr = acc['cr'].sum() / acc['nstd'].sum()
    hist_mean = per['ghist'].mean(0)
    res = dict(lam=lam, seed=seed,
               gbar=float(per['gbar'].mean()), gbar_se=float(per['gbar'].std(ddof=1) / np.sqrt(N)),
               pfocus=float(per['pfocus'].mean()),
               pfocus_se=float(per['pfocus'].std(ddof=1) / np.sqrt(N)),
               run=float(per['run'].mean()), run_se=float(per['run'].std(ddof=1) / np.sqrt(N)),
               ghist=hist_mean.tolist(),
               bal_acc=float(0.5 * (hr + crr)), hit_rate=float(hr), cr_rate=float(crr),
               gbar_first_half=float(acc['half'][0].sum() / (N * (M // 2))),
               gbar_second_half=float(acc['half'][1].sum() / (N * (M - M // 2))),
               gmin_visited=float(GBINS[np.nonzero(hist_mean)[0][0]]),
               gmax_visited=float(GBINS[np.nonzero(hist_mean)[0][-1] + 1]),
               p_x2_states=[float(per['pfocus'].mean()), float(1 - per['pfocus'].mean())])
    # replica-level per-bin occupancy kept for bootstrap of TV (belief arms)
    return res, per, (dict(gA1=rec_g, x2=rec_x2) if record else None)


def tv_binary(a, b):
    return abs(a['pfocus'] - b['pfocus']), float(np.hypot(a['pfocus_se'], b['pfocus_se']))


def tv_hist(pa, pb, B=200, seed=0):
    """TV between binned gain distributions, SE by bootstrap over replicas."""
    rng = np.random.default_rng(seed)
    ha, hb = pa['ghist'], pb['ghist']
    tv = 0.5 * np.abs(ha.mean(0) - hb.mean(0)).sum()
    bs = []
    for _ in range(B):
        ia = rng.integers(0, len(ha), len(ha)); ib = rng.integers(0, len(hb), len(hb))
        bs.append(0.5 * np.abs(ha[ia].mean(0) - hb[ib].mean(0)).sum())
    return float(tv), float(np.std(bs, ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm'); ap.add_argument('out')
    ap.add_argument('--N', type=int, default=4000); ap.add_argument('--T', type=int, default=4000)
    ap.add_argument('--burn', type=int, default=500)
    a = ap.parse_args()
    arm = a.arm
    t0 = time.time()
    rows, pers = {}, {}
    seed_base = {'code': 1000, 'belief': 2000, 'code_fixed_hi': 3000, 'code_fixed_lo': 4000,
                 'code_surrogate': 5000, 'belief_surrogate': 6000}[arm]
    for k, lam in enumerate(LAMS):
        replay = None
        if arm.endswith('_surrogate'):
            # independent recording of the working model at lam_ref for each lam
            base = arm.replace('_surrogate', '')
            _, _, replay = run_one(base, LAM_REF, a.N, a.T, a.burn, seed_base + 500 + k, record=True)
            if base == 'belief':
                replay = dict(gA1=replay['gA1'])
        res, per, _ = run_one(arm, lam, a.N, a.T, a.burn, seed_base + k, replay=replay)
        rows[lam], pers[lam] = res, per
        print(f'{arm} lam={lam} gbar={res["gbar"]:.4f}  bal_acc={res["bal_acc"]:.3f} '
              f'({time.time()-t0:.0f}s)', flush=True)
    ref = rows[LAM_REF]
    for lam in LAMS:
        r = rows[lam]
        if arm.startswith('code'):
            r['tv'], r['tv_se'] = tv_binary(r, ref)
        else:
            r['tv'], r['tv_se'] = tv_hist(pers[lam], pers[LAM_REF], seed=int(lam * 100))
        d = r['gbar'] - ref['gbar']
        r['wrong_way'] = float(d if lam > LAM_REF else (-d if lam < LAM_REF else 0.0))
        r['wrong_way_se'] = float(np.hypot(r['gbar_se'], ref['gbar_se'])) if lam != LAM_REF else 0.0
    out = dict(arm=arm, config=dict(N=a.N, T=a.T, burn=a.burn, lams=LAMS, lam_ref=LAM_REF,
                                    eps=EPS, dK=DK, p_dev=0.05, seed_base=seed_base),
               rows={str(k): v for k, v in rows.items()},
               sha256={'model.py': sha(os.path.join(HERE, 'model.py')),
                       'run_loop.py': sha(os.path.abspath(__file__))},
               seconds=time.time() - t0)
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
