"""The loop conditions L1-L5 for published learning rules ported into Sigma's place in the regulator's world. The
condition code is the regulator's loop.py, unchanged; only the chain builder is replaced (rmodel.build: the
regulator's world with Sigma's refresh moves given by the rule's kernel).
    python -m bmcrit.ports.rloop ARM OUTDIR      (one arm per invocation; resumable)
Every arm writes OUTDIR/ARM.json; checkpoints: OUTDIR/ARM.kernel.npy, ARM.crit.json and ARM.region.*.json,
ARM.law.json (the law-in-force step), ARM.L2L3.json, and for the fallback ARM.sim.LAM.json per lambda."""
import sys, os, json, math, time, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from ..regulator import model as M, crit
from ..regulator import loop as LP                 # the regulator's loop-condition code
from .. import linalg as LA
from . import rules, rmodel, sim

ARMS = {
    'bog': dict(world='two', sig='rule', rule='bog'),
    'sh':  dict(world='two', sig='rule', rule='sh'),
    'rb':  dict(world='two', sig='rule', rule='rb'),
    'aif': dict(world='two', sig='rule', rule='aif'),
    'hgf': dict(world='two', sig='rule', rule='hgf', fallback=True),        # port failed fidelity: fallback
    'pd':  dict(world='two', sig='rule', rule='pd', fallback=True, empirical=True),   # no port: fallback by declaration
    'bog_yblind': dict(world='two', sig='rule', rule='bog', yblind=True),     # baseline B (surrogate): must fail L2
}
FALLBACK_SIM = {'pd': dict(nrep=8, T_burn=2000.0, T_rec=25000.0),     # per lambda, working law
                'hgf': dict(nrep=16, T_burn=2000.0, T_rec=60000.0)}
KERNEL_SIM = dict(nrep=8, T_burn=2000.0, T_rec=25000.0)     # the fallback's empirical kernel, law in force, lambda = 1
for a in ARMS.values():
    a['P'] = dict(Ks=[float(k) for k in rules.gains(name=a['rule'])])
_KER = {}
OUTDIR = {}


def kernel_of(spec, log=print):
    key = spec['name']
    if key in _KER: return _KER[key]
    f = os.path.join(OUTDIR.get('dir', '.'), key + '.kernel.npy')
    if os.path.exists(f):
        _KER[key] = np.load(f); log('kernel loaded', f); return _KER[key]
    P = LP.P_of(spec); gd, gx, gy = M.grids(P)
    if spec.get('empirical'):
        s = sim.Sim(P, spec['rule'], mode='rule')
        _, tr, _ = s.replicas(KERNEL_SIM['nrep'], KERNEL_SIM['T_burn'], KERNEL_SIM['T_rec'], 303000, trans=True)
        L = len(P['Ks']); KER1 = np.zeros_like(tr)
        for b in range(L):
            for j in range(len(gy)):
                for k in range(len(gy)):
                    n = tr[b, j, k].sum()
                    if n > 0: KER1[b, j, k] = tr[b, j, k] / n
                    else:
                        m = tr[b, :, k].sum(0)            # declared: unseen (b, y) -> pooled over y; unseen (b, y') -> stay
                        if m.sum() > 0: KER1[b, j, k] = m / m.sum()
                        else: KER1[b, j, k, b] = 1.0
        KER = np.stack([KER1, KER1]); np.save(f.replace('.npy', '.counts.npy'), tr)
    else:
        KER = rules.kernel(rules.make(spec['rule']), gy)
        if spec.get('yblind'):
            Q, G, inf = rmodel.build(P, KER); pi, _ = LA.stationary(Q)
            KER = rules.yblind_kernel(KER, pi, G, P, gy, M.ydist)
    tmp = f + '.%d.tmp.npy' % os.getpid(); np.save(tmp, KER); os.replace(tmp, f)    # atomic (parallel units)
    _KER[key] = KER; return KER


def rbuild(spec, **kw):
    """drop-in for the regulator's loop.build: the arm's chain with the rule's kernel"""
    a = dict(world=spec['world'], kb=spec.get('kb', 0.0)); a.update(kw)
    P = a.pop('P', None) or LP.P_of(spec); a.pop('pu_table', None); a.pop('sig', None); a.pop('level', None)
    return rmodel.build(P, kernel_of(spec), **a)


def use_rule_chains():
    """Make the regulator's loop-condition code (L1, L2L3, L5, evaluate_law) build rule chains. Called by main();
    it changes the regulator module for the whole process, so a process that runs it runs ports only."""
    LP.build = rbuild


def sim_L2L3(spec, rng, log=print):
    """Declared fallback for L2 and L3: simulation of the published rule under the working law at
    each grid lambda; Sigma's law binned into the L gain bins (edges at the midpoints of ln K between level gains), each
    regime's conditional law weighted 1/2 (C switches symmetrically and independently of everything); E[K] likewise.
    SEs by batch means over replicas; a margin within 2 SE is undecided."""
    P = LP.P_of(spec); L = len(P['Ks']); spread = float(max(P['Ks']) - min(P['Ks']))
    laws = {lam: sim_one(spec, lam, log) for lam in [1.0] + LP.LAMS}
    return _sim_verdicts(spec, rng, laws, spread)


def sim_one(spec, lam, log=print):
    """one lambda block of the fallback (a Batch unit 'ARM:lam=X'); checkpoint OUT/ARM.sim.X.json"""
    P = LP.P_of(spec); L = len(P['Ks']); laws = {}
    if True:
        f = os.path.join(OUTDIR['dir'], '%s.sim.%g.json' % (spec['name'], lam))
        if os.path.exists(f): return json.load(open(f))
        s = sim.Sim(P, spec['rule'], mode='rule', lam=lam, working=True)
        FS = FALLBACK_SIM[spec['rule']]
        o, _, _ = s.replicas(FS['nrep'], FS['T_burn'], FS['T_rec'], 404000 + int(1000 * math.log10(lam) + 5000))
        per = []                                         # per-replica regime-weighted histogram and E[K]
        for r in range(o.shape[0]):
            h = np.zeros(L); ek = 0.0; ok = True
            for c in (0, 1):
                T = o[r, c, 0]
                if T <= 0: ok = False; break
                h += 0.5 * o[r, c, 7:] / T; ek += 0.5 * o[r, c, 4] / T
            per.append((h, ek, ok))
        # pooled (ratio) estimates per regime, then weighted 1/2
        H = np.zeros(L); EK = 0.0
        for c in (0, 1):
            T = o[:, c, 0].sum(); H += 0.5 * o[:, c, 7:].sum(0) / T; EK += 0.5 * o[:, c, 4].sum() / T
        laws[lam] = dict(sigma=H.tolist(), mean_gain=EK, reps=[dict(sigma=h.tolist(), mean_gain=e) for h, e, ok in per if ok],
                         summary=sim.summarize(o, L), sim_hash=s.hash)
        json.dump(laws[lam], open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
        log('sim working law lam', lam, [round(x, 4) for x in H], round(EK, 4))
        return laws[lam]


def _sim_verdicts(spec, rng, laws, spread):

    def tv_se(l):
        a, b = laws[l]['reps'], laws[1.0]['reps']; n = min(len(a), len(b))
        if n < 2: return math.inf                       # too few replicas visiting both regimes: undecided
        jk = []
        for i in range(n):
            ha = np.mean([a[k]['sigma'] for k in range(n) if k != i], 0); hb = np.mean([b[k]['sigma'] for k in range(n) if k != i], 0)
            jk.append(0.5 * np.abs(ha - hb).sum())
        jk = np.array(jk); return float(math.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum()))

    def ek_se(l):
        out = 0.0
        for ll in (l, 1.0):
            v = np.array([r['mean_gain'] for r in laws[ll]['reps']])
            if len(v) < 2: return math.inf
            out += v.var(ddof=1) / len(v)
        return math.sqrt(out)
    base = laws[1.0]; out = dict(laws={str(k): {kk: vv for kk, vv in v.items() if kk != 'reps'} for k, v in laws.items()},
                                 gain_spread=spread, fallback=True)
    for e in LP.EPS:
        inr = [lam for lam in LP.LAMS if rng.get(str(lam), {}).get(str(e), {}).get('in_range')]
        tvs = {str(l): LP.tv(laws[l]['sigma'], base['sigma']) for l in inr}; tse = {str(l): tv_se(l) for l in inr}
        wrong = {}; wse = {}
        for l in inr:
            dd = laws[l]['mean_gain'] - base['mean_gain']; wrong[str(l)] = max(dd, 0.0) if l > 1 else max(-dd, 0.0); wse[str(l)] = ek_se(l)
        mt = max(tvs.values(), default=0.0); mw = max(wrong.values(), default=0.0)
        lt = max(tvs, key=tvs.get) if tvs else None; lw = max(wrong, key=wrong.get) if wrong else None
        both = bool(any(l < 1 for l in inr) and any(l > 1 for l in inr))
        out['eps%g' % e] = dict(lams_in_range=inr, tested=both, tv=tvs, tv_se=tse, max_tv=mt, L2_pass=bool(mt > e),
                                L2_margin=mt - e, L2_decided=bool(lt is not None and abs(mt - e) > 2 * tse[lt]),
                                wrong_way=wrong, wrong_se=wse, max_wrong=mw, L3_bound=e * spread,
                                L3_pass=bool(mw <= e * spread), L3_margin=e * spread - mw,
                                L3_decided=bool(lw is None or abs(e * spread - mw) > 2 * wse[lw]))
    out['all_lambda'] = dict(tv={str(l): LP.tv(laws[l]['sigma'], base['sigma']) for l in LP.LAMS},
                             mean_gain={str(l): laws[l]['mean_gain'] for l in [1.0] + LP.LAMS})
    return out


def hashes():
    pkg = os.path.dirname(HERE)
    fs = [os.path.join(HERE, f) for f in sorted(os.listdir(HERE)) if f.endswith(('.py', '.c', '.json'))]
    fs += [os.path.join(pkg, 'regulator', f) for f in ('model.py', 'crit.py', 'loop.py', 'design.json')]
    fs += [os.path.join(pkg, f) for f in ('linalg.py', 'kry.py')]
    return {os.path.relpath(f, pkg): hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in fs}


def main(arm, outdir):
    use_rule_chains()
    os.makedirs(outdir, exist_ok=True); OUTDIR['dir'] = outdir; LP.CKPT['dir'] = outdir
    logf = open(os.path.join(outdir, arm + '.log'), 'a')

    def log(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    spec = dict(ARMS[arm]); spec['name'] = arm; t0 = time.time()
    res = dict(arm=arm, spec=spec, eps=LP.EPS, lams=LP.LAMS, hashes=hashes())
    unit = os.environ.get('RULES_UNIT')       # Batch units: 'kernel' or 'lam=X' compute one checkpoint and exit;
    if unit == 'kernel':                     # a region unit sets LOOPV2_REGION (loop.criterion stops after it)
        kernel_of(spec, log); log('unit done', arm, unit); return
    if unit and unit.startswith('lam='):
        sim_one(spec, float(unit[4:]), log); log('unit done', arm, unit); return
    kernel_of(spec, log)
    ws = LP.working_spec(spec); Qw, Gw, iw = rbuild(ws, working=True)
    res['L1'] = LP.L1(ws, Qw, Gw, iw); log('L1', json.dumps(res['L1']))
    fl = os.path.join(outdir, arm + '.law.json')
    if os.path.exists(fl):
        law = json.load(open(fl)); log('law step loaded from checkpoint', fl)
    else:
        law, thi = LP.evaluate_law(arm, spec, log)
        json.dump(law, open(fl + '.tmp', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)); os.replace(fl + '.tmp', fl)
    res.update(law); rng = law['range']
    f23 = os.path.join(outdir, arm + '.L2L3.json')
    if os.path.exists(f23): res['L2L3'] = json.load(open(f23))
    else:
        res['L2L3'] = LP.L2L3(spec, rng, log=log)       # on the chain (for the fallback: descriptive, its empirical kernel)
        json.dump(res['L2L3'], open(f23, 'w'), default=float)
    if spec.get('fallback'):
        res['L2L3_sim'] = sim_L2L3(spec, rng, log=log)  # the fallback's verdicts
    res['sec'] = round(time.time() - t0)
    json.dump(res, open(os.path.join(outdir, arm + '.json'), 'w'), indent=1, default=float)
    log('done', arm, res['sec'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
