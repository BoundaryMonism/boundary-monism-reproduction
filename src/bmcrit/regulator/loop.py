"""The loop conditions on regulator chains: L1 setting, L2 reading, L3 direction, L4 running, L5 holding; the working
law, the intervention family (lam scales the reading noise) and the baselines. Also the criterion's selection among
the regions of the regulator (criterion()).
    python -m bmcrit.regulator.loop ARM OUTDIR
ARM in ARMS below. Every arm writes OUTDIR/ARM.json."""
import sys, os, json, math, time, itertools
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from . import model as M, crit
from .. import linalg as LA, kry

EPS = [0.01, 0.05, 0.1]
LAMS = [1e-3, 1e-2, 0.1, 0.5, 2.0, 10.0, 100.0]           # declared lambda grid (scales Y's variance)
GAINS = [1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 4.0, 7.07, 12.0, 20.0, 40.0]   # constant settings for the range
REV = [0.01, 7.07, 7.07]
# Reference band: the design's band (T = {B, R, Y, Sg}); L5 is also read here in every arm,
# and the worn arm's range uses REF_THI.
REF_T0 = 2.9023522460240705
REF_THI = {'0.01': 5.201399974655272, '0.05': 28.157823498495837, '0.1': 60.26369106112502}
CKPT = {}                        # per-law checkpoints of the criterion step, so a restart resumes
RUN_FLOOR = 1e-9                 # L4 needs running mass above the solvers' accuracy
ORACLE_TV_TOL = 1e-9             # oracle invariance, or 10x the largest S1-S2 L1 difference if that is larger
ARMS = {
    'design':       dict(world='two', sig='read'),
    'design_noisy': dict(world='noisy', sig='read'),
    'design_clear': dict(world='clear', sig='read'),
    'oracle':       dict(world='two', sig='oracle'),
    'err_lo':       dict(world='two', sig='err'),
    'err_hi':       dict(world='two', sig='err', P=dict(Ks=REV)),
    'reversed':     dict(world='two', sig='read', P=dict(Ks=REV)),
    'nodiff':       dict(world='two', sig='read', P=dict(Ks=[7.07, 7.063, 7.063])),
    'worn':         dict(world='two', sig='worn'),
    'benign':       dict(world='two', sig='read', P=dict(q=[2e-4, 2e-4], a=[1e-3, 1e-3], rn=[0.1, 0.02]), kb=4e-4),
}
# Regions evaluated (own return decided first: a region failing own return at every eps is not evaluated further):
# every region made of B and any of R, Y, Sg, and {B, R, Y, Sg, I}. Regions holding D or C are not evaluated.
REGIONS = [['B'], ['B', 'R'], ['B', 'Y'], ['B', 'Sg'], ['B', 'R', 'Y'], ['B', 'R', 'Sg'], ['B', 'Y', 'Sg'],
           ['B', 'R', 'Y', 'Sg'], ['B', 'R', 'Y', 'Sg', 'I']]


def P_of(spec, over=None):
    P = M.params(); P.update(spec.get('P', {})); P.update(over or {}); return P


def build(spec, **kw):
    a = dict(world=spec['world'], sig=spec['sig'], kb=spec.get('kb', 0.0), pu_table=spec.get('pu_table'))
    a.update(kw); P = a.pop('P', None) or P_of(spec)
    return M.build(P, **a)


def tv(p, q): return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def sigma_marginal(pi, G, nS): return np.bincount(G[4], weights=pi, minlength=nS)


# ---------------------------------------------------------------- the oracle's rate table (rate-matched to the design)
def oracle_table(log=print):
    """pu[C] = the design's average rise probability per refresh among states where Sigma runs (I = 1), weighted by the
    design's law in force at lambda = 1, per regime."""
    spec = ARMS['design']; P = P_of(spec)
    Q, G, inf = build(spec); pi, chk = LA.stationary(Q)
    gd, gx, gy = M.grids(P); NX = inf['NX']
    x = np.where(G[0] == NX, 0.0, gx[np.minimum(G[0], NX - 1)]); y = gy[G[6]]
    pY = M.ydist(x, np.array(P['rn'])[G[3]], gy)
    big = np.abs(gy[None, :] - y[:, None]) > P['c']
    pr = (pY * big).sum(1)
    tab = []
    for c in (0, 1):
        m = (G[3] == c) & (G[5] == 1); tab.append(float(pi[m] @ pr[m] / pi[m].sum()))
    log('oracle table', tab)
    return tab


# ---------------------------------------------------------------- descriptive: what the design's rises reflect
def rise_decomposition(spec, pi, G, inf):
    """Per regime, among states where Sigma runs: P(rise per refresh) under the chain, and the same with the reading's
    previous value redrawn at the current strain (noise only: no change of the strain between refreshes)."""
    P = P_of(spec); gd, gx, gy = M.grids(P); NX = inf['NX']
    x = np.where(G[0] == NX, 0.0, gx[np.minimum(G[0], NX - 1)]); y = gy[G[6]]
    pY = M.ydist(x, np.array(P['rn'])[G[3]], gy)
    big = np.abs(gy[None, :] - y[:, None]) > P['c']; pr = (pY * big).sum(1)
    bigpair = np.abs(gy[None, :] - gy[:, None]) > P['c']
    pn = np.einsum('nk,kl,nl->n', pY, bigpair.astype(float), pY)
    out = {}
    for c in np.unique(G[3]):
        m = (G[3] == c) & (G[5] == 1)
        if pi[m].sum() <= 0: continue
        out[int(c)] = dict(rise=float(pi[m] @ pr[m] / pi[m].sum()), rise_noise_only=float(pi[m] @ pn[m] / pi[m].sum()))
    return out


# ---------------------------------------------------------------- L1
def L1(spec, Qw, Gw, infw):
    """Parent test (the criterion's parent test on R's rates): R's half-rates as functions of Sigma's level with
    every other atom fixed; reachability: the working law's closed communicating classes and the gains in them."""
    q = Qw.tocoo(); off = q.row != q.col; r, c, v = q.row[off], q.col[off], q.data[off]
    rm = Gw[2][r] != Gw[2][c]
    other = [a for a in crit.ATOMS if a not in ('S',)]
    ko, _ = crit.code(Gw, other)
    kk = ko[r[rm]] * 64 + (Gw[2][c[rm]] - Gw[2][r[rm]] + 32)
    sl = Gw[4][r[rm]]; vv = v[rm]
    order = np.lexsort((sl, kk)); kk, sl, vv = kk[order], sl[order], vv[order]
    uk, first = np.unique(kk, return_index=True)
    vmax = np.maximum.reduceat(vv, first); vmin = np.minimum.reduceat(vv, first)
    nlev = np.add.reduceat(np.ones(len(vv)), first)
    # number of Sigma levels present for each 'other' key among states (so a missing level means rate 0 there)
    lev_present = np.bincount(ko, minlength=ko.max() + 1)
    dep = float(np.max(np.where(nlev < lev_present[uk // 64], vmax, vmax - vmin)))
    ncomp, labels = connected_components(Qw, directed=True, connection='strong')
    # closed classes: no transition leaving the class
    leave = np.zeros(ncomp, bool); leave[labels[r[labels[r] != labels[c]]]] = True
    closed = [k for k in range(ncomp) if not leave[k]]
    gains_closed = [sorted(set(float(x) for x in np.unique(infw['K'][labels == k]))) for k in closed]
    two = all(len(g) >= 2 for g in gains_closed)
    return dict(R_rate_max_dependence_on_Sigma=dep, parent=bool(dep > 0), n_strong_components=int(ncomp),
                closed_classes=len(closed), gains_in_closed_classes=gains_closed, reaches_two_gains=bool(two),
                pass_=bool(dep > 0 and two))


# ---------------------------------------------------------------- range of lambda (P14 guard): some constant setting holds
def holding_range(spec, thi, log=print):
    """For each lambda and eps: in each regime of the world, does some constant gain (GAINS plus Sigma's gains) hold the
    label at tau_hi(eps) of the arm's law in force at lambda = 1? Holding: D_c(tau) = -ln P(broken at tau | start from
    the held chain's stationary law restricted to intact and C = c) > ln(1/eps)."""
    P = P_of(spec); gains = sorted(set(GAINS + [float(k) for k in P['Ks']]))
    ts = sorted(set(thi[str(e)] for e in EPS if thi.get(str(e))))
    res = {}
    for lam in [1.0] + LAMS:
        hold = {}
        for K in gains:
            Q, G, inf = M.build(dict(P, Ks=[K]), world=spec['world'], sig='held', level=0, lam=lam, kb=spec.get('kb', 0.0))
            pi, _ = LA.stationary(Q); lab = inf['lab']       # the S1 solver
            for cc in np.unique(G[3]):
                m = (G[3] == cc) & (lab == 0); p0 = np.where(m, pi, 0.0); p0 /= p0.sum()
                vs = kry.propagate(Q.T.tocsr(), p0, ts, m=40, tol=1e-11)
                for t, vv in zip(ts, vs):
                    hold[(K, int(cc), t)] = -math.log(max(float(vv[lab == 1].sum()), 1e-300))
        regs = sorted(set(k[1] for k in hold))
        row = {}
        for e in EPS:
            t = thi.get(str(e))
            if not t: continue
            best = {cc: max(hold[(K, cc, t)] for K in gains) for cc in regs}
            row[str(e)] = dict(in_range=bool(all(best[cc] > math.log(1 / e) for cc in regs)),
                               best_D_by_regime={str(cc): best[cc] for cc in regs})
        res[str(lam)] = row; log('range lam', lam, {k: v['in_range'] for k, v in row.items()})
    return res


# ---------------------------------------------------------------- L2, L3 on the working law
def working_spec(spec):
    s = dict(spec)
    if s['sig'] == 'worn': s['sig'] = 'read'
    return s


def working_law(spec, lam):
    """the working law (I held at 1) at reading-noise multiplier lam: Sigma's marginal, the mean gain, the time broken"""
    nS = len(P_of(spec)['Ks'])
    Q, G, inf = build(working_spec(spec), working=True, lam=lam); pi, chk = LA.stationary(Q, check=True)
    return dict(sigma=sigma_marginal(pi, G, nS).tolist(), mean_gain=float(pi @ inf['K']),
                P_broken=float(pi[inf['lab'] == 1].sum()), stationary=chk)


def L2L3(spec, rng, log=print):
    P = P_of(spec); spread = float(max(P['Ks']) - min(P['Ks']))
    laws = {}
    for lam in [1.0] + LAMS:
        laws[lam] = working_law(spec, lam)
        log('working law lam', lam, [round(x, 5) for x in laws[lam]['sigma']], round(laws[lam]['mean_gain'], 5))
    base = laws[1.0]; out = dict(laws={str(k): v for k, v in laws.items()}, gain_spread=spread)
    for e in EPS:
        inr = [lam for lam in LAMS if rng.get(str(lam), {}).get(str(e), {}).get('in_range')]
        tvs = {str(l): tv(laws[l]['sigma'], base['sigma']) for l in inr}
        wrong = {}
        for l in inr:
            d = laws[l]['mean_gain'] - base['mean_gain']
            wrong[str(l)] = max(d, 0.0) if l > 1 else max(-d, 0.0)
        mt = max(tvs.values(), default=0.0); mw = max(wrong.values(), default=0.0)
        both_sides = bool(any(l < 1 for l in inr) and any(l > 1 for l in inr))
        lam1_in = bool(rng.get('1.0', {}).get(str(e), {}).get('in_range'))
        acc = max([laws[l]['stationary'].get('S2_l1_diff', 0.0) for l in [1.0] + inr])
        out['eps%g' % e] = dict(lams_in_range=inr, lam1_in_range=lam1_in, tested=both_sides, tv=tvs, max_tv=mt,
                                L2_pass=bool(mt > e), L2_margin=mt - e, L2_decided=bool(abs(mt - e) > acc),
                                wrong_way=wrong, max_wrong=mw, L3_bound=e * spread, L3_pass=bool(mw <= e * spread),
                                L3_margin=e * spread - mw, L3_decided=bool(abs(e * spread - mw) > acc * spread),
                                S1S2_accuracy=acc)
    # descriptive, every grid lambda regardless of range (no verdict)
    out['all_lambda'] = dict(
        tv={str(l): tv(laws[l]['sigma'], base['sigma']) for l in LAMS},
        wrong_way={str(l): (max(laws[l]['mean_gain'] - base['mean_gain'], 0.0) if l > 1 else
                            max(base['mean_gain'] - laws[l]['mean_gain'], 0.0)) for l in LAMS})
    acc_all = max(v['stationary'].get('S2_l1_diff', 0.0) for v in laws.values())
    mtv_all = max(out['all_lambda']['tv'].values())
    out['invariance'] = dict(max_tv_all_lambda=mtv_all, S1S2_accuracy=acc_all,
                             tol=max(ORACLE_TV_TOL, 10 * acc_all), invariant=bool(mtv_all <= max(ORACLE_TV_TOL, 10 * acc_all)))
    return out


# ---------------------------------------------------------------- L4 in the law in force
def runs_mask(spec, Q, G):
    """Sigma runs at a state when its rates there depend on Y's state or transitions: a transition from the state moves
    Sigma and Y together, or Sigma's own moves change rate when only Y's value changes."""
    q = Q.tocoo(); off = q.row != q.col; r, c, v = q.row[off], q.col[off], q.data[off]
    sm = G[4][r] != G[4][c]; joint = sm & (G[6][r] != G[6][c])
    run = np.zeros(Q.shape[0], bool); run[r[joint]] = True
    own = sm & ~joint
    if own.any():
        other = [a for a in crit.ATOMS if a != 'Y']; ko, _ = crit.code(G, other)
        kk = ko[r[own]] * 64 + (G[4][c[own]] - G[4][r[own]] + 32)
        uk, inv = np.unique(kk, return_inverse=True)
        vmin = np.full(len(uk), np.inf); vmax = np.zeros(len(uk)); np.minimum.at(vmin, inv, v[own]); np.maximum.at(vmax, inv, v[own])
        cnt = np.bincount(inv); ny = np.bincount(ko)[uk // 64]
        varies = ((vmax - vmin) > 1e-12 * np.maximum(1, vmax)) | (cnt < ny)
        vk = set(uk[varies].tolist())
        sel = np.array([k in vk for k in kk]); run[r[own][sel]] = True
    return run


# ---------------------------------------------------------------- L5
def L5(spec, Q, G, inf, pi, rows, P, log=print, **kw):
    lab = inf['lab']; st = LA.starts_of(pi, lab)
    kmin, kmax = float(min(P['Ks'])), float(max(P['Ks']))
    Qh = {k: build(spec, hold=k, **kw)[0] for k in (kmin, kmax)}
    out = dict(gains=[kmin, kmax])
    ref = [dict(eps=e, admitted=True, tau_hi=REF_THI[str(e)], t0=REF_T0, band=[REF_T0, REF_THI[str(e)]], ref=True)
           for e in EPS]
    for row in list(rows) + ref:
        e = row['eps']; tol = math.log(1 + e)
        if not row.get('admitted'):
            out['eps%g' % e] = dict(note='no admitted thing', why=row.get('why')); continue
        key = ('ref_eps%g' if row.get('ref') else 'eps%g') % e
        g = [t for t in crit.span_grid(row['tau_hi'], row['t0'], e) if t >= row['band'][0] - 1e-12]
        D1 = {k: LA.closures(Qh[k], lab, st, g, 'krylov')[0] for k in (kmin, kmax)}
        D2 = {k: LA.closures(Qh[k], lab, st, g, 'unif')[0] for k in (kmin, kmax)}
        d1 = np.abs(D1[kmin] - D1[kmax]); d2 = np.abs(D2[kmin] - D2[kmax])
        eta = max(float(np.max(np.abs(D1[k] - D2[k]))) for k in (kmin, kmax))
        j = int(np.argmax(d1)); margin = float(d1.max() - tol)
        out[key] = dict(band=row['band'], n_spans=len(g), max_diff=float(d1.max()), max_diff_unif=float(d2.max()),
                                at_span=g[j], margin=margin, eta=eta, eta_in_ln1e=eta / tol,
                                decided=bool(abs(margin) > eta), L5_pass=bool(d1.max() > tol and d2.max() > tol),
                                D_kmin_top=float(D1[kmin][-1]), D_kmax_top=float(D1[kmax][-1]))
        log('L5', key, json.dumps(out[key]))
    return out


# ---------------------------------------------------------------- criterion on the law in force
def criterion(Q, G, inf, pi, log=print, name=None):
    lab = inf['lab']; st = LA.starts_of(pi, lab)
    thi, curve = crit.tau_hi(Q, lab, st, EPS); log('tau_hi', thi)
    cache = {}

    def Dcl(ts):
        need = [t for t in ts if crit.key(t) not in cache]
        if need:
            for t, d in zip(need, LA.closures(Q, lab, st, need)[0]): cache[crit.key(t)] = float(d)
        return np.array([cache[crit.key(t)] for t in ts])
    regions = {}
    only = os.environ.get('LOOPV2_REGION')   # compute one region's checkpoint and stop (parallel fan-out); no computation changes
    for parts in REGIONS:
        if only and '+'.join(parts) != only:
            continue
        rk = os.path.join(CKPT.get('dir', '.'), '%s.region.%s.json' % (name, '+'.join(parts)))   # per-region checkpoint
        if name and os.path.exists(rk):
            regions['+'.join(parts)] = json.load(open(rk)); log('region loaded from checkpoint', rk)
        else:
            rows, info = crit.evaluate(Q, G, lab, pi, parts, EPS, thi, Dcl, log=log)
            regions['+'.join(parts)] = dict(rows=rows, info={k: v for k, v in info.items() if k != 'closures'})
            if name:
                json.dump(regions['+'.join(parts)], open(rk + '.tmp', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
                os.replace(rk + '.tmp', rk)
        log('region', parts, [(r['eps'], r.get('why')) for r in regions['+'.join(parts)]['rows']])
    if only:
        log('region-only done', only); sys.exit(0)
    # T at eps (selection within the evaluated regions): admitted, containing B and R, and no evaluated proper sub-region admitted
    T = {}
    for e in EPS:
        adm = [p for p in REGIONS if [r for r in regions['+'.join(p)]['rows'] if r['eps'] == e][0].get('admitted')]
        sel = [p for p in adm if not any(set(q) < set(p) for q in adm)]
        T[str(e)] = next((p for p in sel if 'R' in p), None)
        T['selected_' + str(e)] = sel
    return dict(tau_hi=thi, regions=regions, T=T, tau_curve=curve)


# ---------------------------------------------------------------- one law in force (an arm, or one frozen level of 'worn')
def evaluate_law(name, spec, log, **kw):
    P = P_of(spec); t0 = time.time(); out = dict()
    Q, G, inf = build(spec, **kw); pi, chk = LA.stationary(Q, check=True); lab = inf['lab']
    nS = len(P['Ks'])
    out['law'] = dict(N=inf['N'], stationary=chk, P_broken=float(pi[lab == 1].sum()), sigma=sigma_marginal(pi, G, nS).tolist(),
                      P_I0=float(pi[G[5] == 0].sum()),
                      P_broken_by_regime={str(c): float(pi[(G[3] == c) & (lab == 1)].sum() / pi[G[3] == c].sum()) for c in np.unique(G[3])})
    log(name, 'law', json.dumps(out['law']))
    if spec['sig'] in ('read', 'err'): out['rises'] = rise_decomposition(spec, pi, G, inf)
    run = runs_mask(spec, Q, G)
    out['L4'] = dict(mass_running=float(pi[run].sum()), frac_states_running=float(run.mean()), floor=RUN_FLOOR, pass_=bool(pi[run].sum() > RUN_FLOOR))
    ck = os.path.join(CKPT.get('dir', '.'), name + '.crit.json')
    if os.path.exists(ck):
        cr = json.load(open(ck)); log('criterion loaded from checkpoint', ck)
    else:
        cr = criterion(Q, G, inf, pi, log=log, name=name)
        json.dump(cr, open(ck + '.tmp', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)); os.replace(ck + '.tmp', ck)
    out['criterion'] = {k: v for k, v in cr.items() if k != 'tau_curve'}
    out['tau_curve'] = cr['tau_curve']
    rows_T = []
    for e in EPS:
        Tp = cr['T'][str(e)]
        if Tp is None: rows_T.append(dict(eps=e, admitted=False, why='no candidate admitted')); continue
        rows_T.append([r for r in cr['regions']['+'.join(Tp)]['rows'] if r['eps'] == e][0])
    out['L5'] = L5(spec, Q, G, inf, pi, rows_T, P, log=log, **kw)
    out['range'] = holding_range(dict(spec, **({'world': spec['world']})), cr['tau_hi'], log=log) if spec['sig'] != 'worn' else None
    out['sec'] = round(time.time() - t0)
    return out, cr['tau_hi']


def main(arm, outdir):
    os.makedirs(outdir, exist_ok=True); CKPT['dir'] = outdir; logf = open(os.path.join(outdir, arm + '.log'), 'a')

    def log(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    spec = dict(ARMS[arm]); t0 = time.time(); res = dict(arm=arm, spec=spec, eps=EPS, lams=LAMS)
    if spec['sig'] == 'oracle':
        spec['pu_table'] = oracle_table(log); res['pu_table'] = spec['pu_table']
    # L1 on the working law at lambda = 1
    ws = working_spec(spec); Qw, Gw, iw = build(ws, working=True)
    res['L1'] = L1(ws, Qw, Gw, iw); log('L1', json.dumps(res['L1']))
    if spec['sig'] == 'worn':
        # law in force reducible: each frozen level is a closed class; every clause read on the law in force per level
        P = P_of(spec); per = {}
        for lv in range(len(P['Ks'])):
            per[str(lv)], thi = evaluate_law(arm + '_level%d' % lv, spec, log, level=lv)
            per[str(lv)]['range'] = holding_range(dict(spec, world=spec['world']), thi, log=log)
        res['per_level'] = per
        rng = holding_range(dict(spec, world=spec['world']), REF_THI, log=log); res['range_ref'] = rng
    else:
        law, thi = evaluate_law(arm, spec, log); res.update(law); rng = law['range']
    res['L2L3'] = L2L3(spec, rng, log=log)
    json.dump(res, open(os.path.join(outdir, arm + '.json'), 'w'), indent=1, default=float)
    log('done', arm, round(time.time() - t0))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
