"""The loop conditions read for each of two self-records that set one gain, and for the composite gain.
    python -m bmcrit.two_setters.loop2 ARM OUTDIR            conditions on the reference band (every step checkpointed)
    python -m bmcrit.two_setters.loop2 range OUTDIR          the range of the intervention family at the reference tau_hi
    python -m bmcrit.two_setters.loop2 crit ARM OUTDIR       criterion selection; with TWO_REGION=parts one region only
Every step writes OUTDIR/ARM.steps/<step>.json (or .npy) and a restart loads it, so an interrupted run resumes at the
step it was in."""
import sys, os, json, math, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from ..regulator import model as M
from . import model2 as M2, crit2 as crit
from .. import linalg as LA, kry

EPS = [0.01, 0.05, 0.1]
LAMS = [1e-3, 1e-2, 0.1, 0.5, 2.0, 10.0, 100.0]
GAINS = [1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 4.0, 7.07, 12.0, 20.0, 40.0]
# the reference band: the regulator's (design.json): T = {B, R, Y, Sg}
REF_T0 = 2.9023522460240705
REF_THI = {'0.01': 5.201399974655272, '0.05': 28.157823498495837, '0.1': 60.26369106112502}
RUN_FLOOR = 1e-9
NULL_TOL = 1e-9
PB_BLIND = 0.5 * (0.5310399201214998 + 0.00019113331344934522)   # the oracle variant's rate table, pooled over regimes
ARMS = {
    'reference': dict(sig2=None),
    'both_reg':  dict(sig2='read', u2=M2.U_REG),
    'reg_rev':   dict(sig2='err', u2=M2.U_REV),
    'reg_blind': dict(sig2='blind', u2=M2.U_REG, pb=PB_BLIND),
}
REGIONS = [['B'] + [p for p, b in zip(['R', 'Y', 'Sg', 'Sg2'], bits) if b]
           for bits in [[(m >> k) & 1 for k in range(4)] for m in range(16)]] + [['B', 'R', 'Y', 'Sg', 'Sg2', 'I']]
SIDX = {1: 4, 2: 7}       # atom index of each setter in G


def build(spec, **kw):
    a = dict(sig2=spec.get('sig2'), u2=spec.get('u2', M2.U_REG), pb=spec.get('pb')); a.update(kw)
    return M2.build(**a)


def tv(p, q): return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


class Steps:
    def __init__(self, outdir, arm):
        self.d = os.path.join(outdir, arm + '.steps'); os.makedirs(self.d, exist_ok=True)

    def get(self, name, fn):
        f = os.path.join(self.d, name + '.json')
        if os.path.exists(f): return json.load(open(f))
        v = fn(); json.dump(v, open(f + '.tmp', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
        os.replace(f + '.tmp', f); return json.load(open(f))

    def arr(self, name, fn):
        f = os.path.join(self.d, name + '.npy')
        if os.path.exists(f): return np.load(f)
        v = fn(); np.save(f + '.tmp.npy', v); os.replace(f + '.tmp.npy', f); return v


def setters(spec): return [1] if spec.get('sig2') is None else [1, 2]


# ------------------------------------------------------------------ L1 per candidate (working law, generator)
def L1(spec, Qw, Gw, iw):
    q = Qw.tocoo(); off = q.row != q.col; r, c, v = q.row[off], q.col[off], q.data[off]
    rm = Gw[2][r] != Gw[2][c]
    ncomp, labels = connected_components(Qw, directed=True, connection='strong')
    leave = np.zeros(ncomp, bool); leave[labels[r[labels[r] != labels[c]]]] = True
    closed = [k for k in range(ncomp) if not leave[k]]
    Kt = iw['Kt']; out = dict(n_strong_components=int(ncomp), closed_classes=len(closed))
    for i in setters(spec):
        a = SIDX[i]; other = [x for x in crit.ATOMS if x != crit.ATOMS[a]]
        ko, _ = crit.code(Gw, other)
        kk = ko[r[rm]] * 64 + (Gw[2][c[rm]] - Gw[2][r[rm]] + 32); sl = Gw[a][r[rm]]; vv = v[rm]
        uk, inv = np.unique(kk, return_inverse=True)
        vmin = np.full(len(uk), np.inf); vmax = np.zeros(len(uk)); np.minimum.at(vmin, inv, vv); np.maximum.at(vmax, inv, vv)
        lev = {}
        for kx, s_ in zip(kk, sl): lev.setdefault(int(kx), set()).add(int(s_))
        present = np.bincount(ko, minlength=ko.max() + 1)
        dep = 0.0
        for j, kx in enumerate(uk):
            dep = max(dep, vmax[j] if len(lev[int(kx)]) < present[kx // 64] else vmax[j] - vmin[j])
        # reachability: every closed class holds two states that differ only in this setter's level and give R
        # different gains
        j = 7 if i == 1 else 4
        ok = []
        for k in closed:
            m = labels == k
            pairs = set(zip(Gw[a][m].tolist(), Gw[j][m].tolist()))
            good = any(Kt[(sa, sb) if i == 1 else (sb, sa)] != Kt[(ta, sb) if i == 1 else (sb, ta)]
                       for (sa, sb) in pairs for (ta, tb) in pairs if tb == sb and ta != sa)
            ok.append(good)
        out['S%d' % i] = dict(R_rate_max_dependence=float(dep), parent=bool(dep > 0), reaches_two_gains=bool(all(ok)),
                              pass_=bool(dep > 0 and all(ok)))
    return out


# ------------------------------------------------------------------ working laws at each lambda
def working_law(spec, lam):
    return working_law_kw(spec, lam)


def working_law_clamp(spec, lam, holdc):
    """The descriptive clamped laws accept a relative residual up to 1e-10 when S1 cannot reach 1e-12 (recorded)."""
    try:
        return working_law_kw(spec, lam, holdc=holdc)
    except RuntimeError:
        try:
            out = working_law_kw(spec, lam, tol=1e-10, holdc=holdc); out['relaxed_tol'] = 1e-10; return out
        except RuntimeError as e:   # recorded as failed; only out-of-range lambda may fail (checked in stage_a)
            return dict(failed=str(e))


def working_law_kw(spec, lam, tol=1e-12, **kw):
    Q, G, inf = build(spec, working=True, lam=lam, **kw); pi, chk = LA.stationary(Q, check=True, tol=tol)
    n2 = inf['sizes'][7]; J = np.zeros((3, n2)); np.add.at(J, (G[4], G[7]), pi)
    return dict(joint=J.tolist(), mean_gain=float(pi @ inf['K']), mean_lngain=float(pi @ np.log(inf['K'])),
                P_broken=float(pi[inf['lab'] == 1].sum()), stationary=chk, Kt=inf['Kt'].tolist())


def range_ref(outdir, log=print):
    """For each lambda and eps: in each regime, does some constant gain hold the label at REF_THI(eps)? (the regulator's
    holding_range with the S1 solver; constant-gain chains have no self-record, so the range is the same for
    every arm when read at the reference tau_hi.)"""
    f = os.path.join(outdir, 'range_ref.json')
    if os.path.exists(f): return json.load(open(f))
    P = M.params(); gains = sorted(set(GAINS + [float(k) for k in P['Ks']]))
    ts = sorted(REF_THI.values()); res = {}
    for lam in [1.0] + LAMS:
        hold = {}
        for K in gains:
            Q, G, inf = M.build(dict(P, Ks=[K]), world='two', sig='held', level=0, lam=lam)
            pi, _ = LA.stationary(Q); lab = inf['lab']
            for cc in (0, 1):
                m = (G[3] == cc) & (lab == 0); p0 = np.where(m, pi, 0.0); p0 /= p0.sum()
                vs = kry.propagate(Q.T.tocsr(), p0, ts, m=40, tol=1e-11)
                for t, vv in zip(ts, vs): hold[(K, cc, t)] = -math.log(max(float(vv[lab == 1].sum()), 1e-300))
        row = {}
        for e in EPS:
            t = REF_THI[str(e)]; best = {cc: max(hold[(K, cc, t)] for K in gains) for cc in (0, 1)}
            row[str(e)] = dict(in_range=bool(all(best[cc] > math.log(1 / e) for cc in (0, 1))),
                               best_D_by_regime={str(cc): best[cc] for cc in (0, 1)})
        res[str(lam)] = row; log('range lam', lam, {k: v['in_range'] for k, v in row.items()})
    json.dump(res, open(f, 'w'), indent=1); return res


# ------------------------------------------------------------------ L2, L3 per candidate and composite
def L2L3(spec, laws, rng):
    """laws: lambda -> working_law dict. Per candidate i (other setter j):
         p_i^lam = candidate's marginal; ktil_i(s) = sum_s' p_j^1(s') K(s, s') (the candidate's gain schedule with the
         other setter held to its working law at lambda = 1); dK_i(lam) = sum_s (p_i^lam(s) - p_i^1(s)) ktil_i(s);
         spread_i = max ktil_i - min ktil_i. Wrong way: a rise for lam > 1, a fall for lam < 1.
       Composite: the mean gain under the joint law, spread = max K - min K over the gains the setters can set."""
    out = {}; base = laws[1.0]; acc = max(laws[l]['stationary'].get('S2_l1_diff', 0.0) for l in laws)
    J = {l: np.array(laws[l]['joint']) for l in laws}; Kt = np.array(base['Kt'])
    cands = {}
    for i in setters(spec):
        pm = {l: (J[l].sum(1) if i == 1 else J[l].sum(0)) for l in laws}
        po1 = J[1.0].sum(0) if i == 1 else J[1.0].sum(1)
        kt = Kt @ po1 if i == 1 else po1 @ Kt
        cands['S%d' % i] = dict(p=pm, kt=kt)
    for nm, cd in cands.items():
        kt = cd['kt']; spread = float(kt.max() - kt.min()); res = dict(ktilde=kt.tolist(), spread=spread)
        dK = {l: float((cd['p'][l] - cd['p'][1.0]) @ kt) for l in LAMS}
        res['dK'] = {str(l): dK[l] for l in LAMS}
        res['marginal'] = {str(l): cd['p'][l].tolist() for l in laws}
        for e in EPS:
            inr = [l for l in LAMS if rng[str(l)][str(e)]['in_range']]
            tvs = {str(l): tv(cd['p'][l], cd['p'][1.0]) for l in inr}
            wrong = {str(l): (max(dK[l], 0.0) if l > 1 else max(-dK[l], 0.0)) for l in inr}
            mt = max(tvs.values(), default=0.0); mw = max(wrong.values(), default=0.0)
            tol = 2 * acc * float(kt.max())     # Delta K compares two laws, each with error up to acc
            res['eps%g' % e] = dict(lams_in_range=inr, tested=bool(any(l < 1 for l in inr) and any(l > 1 for l in inr)),
                                    tv=tvs, max_tv=mt, L2_pass=bool(mt > e), L2_decided=bool(abs(mt - e) > acc),
                                    wrong_way=wrong, max_wrong=mw, L3_bound=e * spread, L3_pass=bool(mw <= e * spread),
                                    L3_margin=e * spread - mw, L3_margin_normalized=(e * spread - mw) / spread if spread > 0 else None,
                                    L3_decided=bool(abs(e * spread - mw) > tol), S1S2_accuracy=acc)
        res['invariance'] = dict(max_tv_all_lambda=max(tv(cd['p'][l], cd['p'][1.0]) for l in LAMS), tol=max(NULL_TOL, 10 * acc))
        res['invariance']['invariant'] = bool(res['invariance']['max_tv_all_lambda'] <= res['invariance']['tol'])
        out[nm] = res
    # composite
    spread = float(Kt.max() - Kt.min()); res = dict(spread=spread)
    dK = {l: laws[l]['mean_gain'] - base['mean_gain'] for l in LAMS}; res['dK'] = {str(l): dK[l] for l in LAMS}
    res['mean_gain'] = {str(l): laws[l]['mean_gain'] for l in laws}
    for e in EPS:
        inr = [l for l in LAMS if rng[str(l)][str(e)]['in_range']]
        tvs = {str(l): tv(J[l].ravel(), J[1.0].ravel()) for l in inr}
        wrong = {str(l): (max(dK[l], 0.0) if l > 1 else max(-dK[l], 0.0)) for l in inr}
        mt = max(tvs.values(), default=0.0); mw = max(wrong.values(), default=0.0)
        res['eps%g' % e] = dict(lams_in_range=inr, tested=bool(any(l < 1 for l in inr) and any(l > 1 for l in inr)),
                                tv_joint=tvs, max_tv_joint=mt, L2_pass=bool(mt > e), wrong_way=wrong, max_wrong=mw,
                                L3_bound=e * spread, L3_pass=bool(mw <= e * spread), L3_margin=e * spread - mw,
                                L3_decided=bool(abs(e * spread - mw) > 2 * acc * float(Kt.max())))
    out['composite'] = res
    # checks (identities, no verdict): per-candidate normalized change = change of P(candidate eager); log-gain additivity
    chk = {}
    if len(cands) == 2:
        u = {1: np.array([1., 0, 0]), 2: np.array(spec['u2'], float)}
        w = math.log(M2.KHI / M2.KLO) / 2
        for i in (1, 2):
            cd = cands['S%d' % i]; sp_ = float(cd['kt'].max() - cd['kt'].min())
            chk['S%d_norm_vs_dPeager' % i] = max(abs((cd['p'][l] - cd['p'][1.0]) @ cd['kt'] / sp_ - (cd['p'][l] - cd['p'][1.0]) @ u[i]) for l in LAMS)
        chk['lngain_additivity'] = max(abs((laws[l]['mean_lngain'] - base['mean_lngain'])
                                           - w * sum((cands['S%d' % i]['p'][l] - cands['S%d' % i]['p'][1.0]) @ u[i] for i in (1, 2)))
                                       for l in LAMS)
        chk['composite_minus_sum_of_candidates'] = {str(l): dK[l] - out['S1']['dK'][str(l)] - out['S2']['dK'][str(l)] for l in LAMS}
    out['checks'] = chk
    out['all_lambda_composite_wrong'] = {str(l): (max(dK[l], 0) if l > 1 else max(-dK[l], 0)) for l in LAMS}
    return out


# ------------------------------------------------------------------ L4 per candidate (law in force)
def runs_mask(Q, G, a):
    q = Q.tocoo(); off = q.row != q.col; r, c, v = q.row[off], q.col[off], q.data[off]
    sm = G[a][r] != G[a][c]; joint = sm & (G[6][r] != G[6][c])
    run = np.zeros(Q.shape[0], bool); run[r[joint]] = True
    own = sm & ~joint
    if own.any():
        other = [x for x in crit.ATOMS if x != 'Y']; ko, _ = crit.code(G, other)
        kk = ko[r[own]] * 64 + (G[a][c[own]] - G[a][r[own]] + 32)
        uk, inv = np.unique(kk, return_inverse=True)
        vmin = np.full(len(uk), np.inf); vmax = np.zeros(len(uk)); np.minimum.at(vmin, inv, v[own]); np.maximum.at(vmax, inv, v[own])
        cnt = np.bincount(inv); ny = np.bincount(ko)[uk // 64]
        varies = ((vmax - vmin) > 1e-12 * np.maximum(1, vmax)) | (cnt < ny)
        sel = varies[inv]; run[r[own][sel]] = True
    return run


# ------------------------------------------------------------------ L5 on a band
def L5_on_band(spec, holds, pi, lab, band_rows, steps, tag, log=print):
    """holds: name -> (kw_lo, kw_hi) build options. band_rows: list of (key, eps, t_lo, t_hi). For each hold pair the
    closures are propagated once over the union of the bands' span grids (Krylov and uniformization), then each band's
    verdict is read on its own grid."""
    st = LA.starts_of(pi, lab); out = {}
    grids = {key: [t for t in crit.span_grid(thi, tlo, e) if t >= tlo - 1e-12] for key, e, tlo, thi in band_rows}
    U = sorted(set(t for g in grids.values() for t in g))
    for hn, (klo, khi) in holds.items():
        def f():
            Qs = {'lo': build(spec, **klo)[0], 'hi': build(spec, **khi)[0]}
            return dict(U=U, D1={k: LA.closures(Qs[k], lab, st, U, 'krylov')[0] for k in Qs},
                        D2={k: LA.closures(Qs[k], lab, st, U, 'unif')[0] for k in Qs})
        cl = steps.get('L5clos_%s_%s' % (tag, hn), f)
        pos = {crit.key(t): j for j, t in enumerate(cl['U'])}
        for key, e, tlo, thi in band_rows:
            g = grids[key]; ix = [pos[crit.key(t)] for t in g]
            D1 = {k: np.array(cl['D1'][k])[ix] for k in ('lo', 'hi')}; D2 = {k: np.array(cl['D2'][k])[ix] for k in ('lo', 'hi')}
            d1 = np.abs(D1['lo'] - D1['hi']); d2 = np.abs(D2['lo'] - D2['hi']); tol = math.log(1 + e)
            eta = max(float(np.max(np.abs(D1[k] - D2[k]))) for k in D1); j = int(np.argmax(d1))
            out.setdefault(hn, {})[key] = dict(band=[tlo, thi], n_spans=len(g), max_diff=float(d1.max()),
                                               max_diff_unif=float(d2.max()), at_span=g[j], margin=float(d1.max() - tol),
                                               eta=eta, decided=bool(abs(d1.max() - tol) > eta),
                                               L5_pass=bool(d1.max() > tol and d2.max() > tol),
                                               D_lo_at=float(D1['lo'][j]), D_hi_at=float(D1['hi'][j]))
            log('L5', tag, hn, key, json.dumps(out[hn][key]))
    return out


def holds_of(spec):
    h = {'composite': (dict(hold=M2.KLO), dict(hold=M2.KHI))}
    if spec.get('sig2') is not None:
        for i in (1, 2): h['S%d' % i] = (dict(holdc=(i, 0)), dict(holdc=(i, 1)))
    return h


# ------------------------------------------------------------------ law in force (solved once, checkpointed)
def inforce(Q, steps):
    fp = os.path.join(steps.d, 'inforce_pi.npy'); fc = os.path.join(steps.d, 'inforce_check.json')
    if os.path.exists(fp) and os.path.exists(fc): return np.load(fp), json.load(open(fc))
    pi, chk = LA.stationary(Q, check=True)
    json.dump(chk, open(fc + '.tmp', 'w')); np.save(fp + '.tmp.npy', pi); os.replace(fp + '.tmp.npy', fp); os.replace(fc + '.tmp', fc)
    return pi, chk


# ------------------------------------------------------------------ stage A
def stage_a(arm, outdir):
    spec = ARMS[arm]; steps = Steps(outdir, arm); logf = open(os.path.join(outdir, arm + '.log'), 'a'); t0 = time.time()

    def log(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    res = dict(arm=arm, spec={k: v for k, v in spec.items()}, eps=EPS, lams=LAMS, ref_band=dict(t0=REF_T0, thi=REF_THI))
    rng = range_ref(outdir, log); res['range'] = rng

    def l1():
        Qw, Gw, iw = build(spec, working=True); return L1(spec, Qw, Gw, iw)
    res['L1'] = steps.get('L1', l1); log('L1', json.dumps(res['L1']))
    laws = {}
    for lam in [1.0] + LAMS:
        laws[lam] = steps.get('work_lam%g' % lam, lambda: working_law(spec, lam))
        log('working lam', lam, np.round(np.array(laws[lam]['joint']), 5).tolist(), round(laws[lam]['mean_gain'], 5))
    res['working_laws'] = {str(l): v for l, v in laws.items()}
    res['L2L3'] = L2L3(spec, laws, rng)
    json.dump(dict(arm=arm, L1=res['L1'], L2L3=res['L2L3']), open(os.path.join(outdir, arm + '.L2L3.json'), 'w'), indent=1, default=float)
    Q, G, inf = build(spec); lab = inf['lab']
    pi, chk = inforce(Q, steps)
    n2 = inf['sizes'][7]; Jf = np.zeros((3, n2)); np.add.at(Jf, (G[4], G[7]), pi)
    res['law'] = dict(N=inf['N'], stationary=chk, P_broken=float(pi[lab == 1].sum()), joint=Jf.tolist(),
                      mean_gain=float(pi @ inf['K']), P_I0=float(pi[G[5] == 0].sum()),
                      P_broken_by_regime={str(c): float(pi[(G[3] == c) & (lab == 1)].sum() / pi[G[3] == c].sum()) for c in (0, 1)})
    log('law', json.dumps(res['law']))
    res['L4'] = {}
    for i in setters(spec):
        run = runs_mask(Q, G, SIDX[i]); m = float(pi[run].sum())
        res['L4']['S%d' % i] = dict(mass_running=m, pass_=bool(m > RUN_FLOOR))
    log('L4', json.dumps(res['L4']))
    rows = [('ref_eps%g' % e, e, REF_T0, REF_THI[str(e)]) for e in EPS]
    res['L5'] = L5_on_band(spec, holds_of(spec), pi, lab, rows, steps, 'ref', log)
    # Descriptive: candidate i's direction with the other setter's contribution to the gain
    # held at each end (u_j = 0 and u_j = 1), which cuts the path from j's setting through the world to i's inputs
    if spec.get('sig2') is not None:
        res['L3_other_clamped'] = {}
        for i in (1, 2):
            j = 2 if i == 1 else 1; u_i = np.array([1., 0, 0]) if i == 1 else np.array(spec['u2'], float)
            for uj in (0, 1):
                pm = {}
                for lam in [1.0] + LAMS:
                    wl = steps.get('clamp_S%d_u%d_lam%g' % (j, uj, lam), lambda: working_law_clamp(spec, lam, (j, uj)))
                    if 'failed' in wl:
                        assert not any(rng[str(lam)][str(e)]['in_range'] for e in EPS), 'clamp solve failed in range'
                        log('clamp solve failed (out of range)', j, uj, lam, wl['failed']); continue
                    Jx = np.array(wl['joint']); pm[lam] = Jx.sum(1) if i == 1 else Jx.sum(0)
                dP = {l: float((pm[l] - pm[1.0]) @ u_i) for l in LAMS if l in pm}
                row = dict(dP_eager={str(l): dP[l] for l in LAMS if l in dP})
                for e in EPS:
                    inr = [l for l in LAMS if rng[str(l)][str(e)]['in_range']]
                    mw = max([(max(dP[l], 0) if l > 1 else max(-dP[l], 0)) for l in inr], default=0.0)
                    row['eps%g' % e] = dict(max_wrong_normalized=mw, L3_pass=bool(mw <= e))
                res['L3_other_clamped']['S%d_with_S%d_held_u%d' % (i, j, uj)] = row
                log('clamped', i, j, uj, json.dumps(row))
    res['sec_total_this_launch'] = round(time.time() - t0)
    json.dump(res, open(os.path.join(outdir, arm + '.json'), 'w'), indent=1, default=float)
    log('done', arm)


# ------------------------------------------------------------------ stage B (criterion selection)
def stage_b(arm, outdir):
    spec = ARMS[arm]; steps = Steps(outdir, arm); logf = open(os.path.join(outdir, arm + '.crit.log'), 'a')

    def log(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    Q, G, inf = build(spec); lab = inf['lab']
    pi, _ = inforce(Q, steps); st = LA.starts_of(pi, lab)
    th = steps.get('tau_hi', lambda: dict(zip(['thi', 'curve'], crit.tau_hi(Q, lab, st, EPS))))
    thi = th['thi']; log('tau_hi', thi)
    cache = {}

    def Dcl(ts):
        need = [t for t in ts if crit.key(t) not in cache]
        if need:
            for t, d in zip(need, LA.closures(Q, lab, st, need)[0]): cache[crit.key(t)] = float(d)
        return np.array([cache[crit.key(t)] for t in ts])
    only = os.environ.get('TWO_REGION'); regions = {}   # TWO_REGION=prep: the law and tau_hi only (Batch prep job)
    for parts in REGIONS:
        nm = '+'.join(parts)
        if only and nm != only: continue

        def f():
            rows, info = crit.evaluate(Q, G, lab, pi, parts, EPS, thi, Dcl, log=log)
            return dict(rows=rows, info={k: v for k, v in info.items() if k != 'closures'})
        regions[nm] = steps.get('region_' + nm, f)
        log('region', nm, [(r['eps'], r.get('why')) for r in regions[nm]['rows']])
    if only: return
    T = {}
    for e in EPS:
        adm = [p for p in REGIONS if [r for r in regions['+'.join(p)]['rows'] if r['eps'] == e][0].get('admitted')]
        sel = [p for p in adm if not any(set(q) < set(p) for q in adm)]
        T[str(e)] = next((p for p in sel if 'R' in p), None); T['selected_' + str(e)] = sel
    out = dict(arm=arm, tau_hi=thi, regions=regions, T=T)
    # where a thing is admitted: L5 on its own band; the range at the arm's own tau_hi; L2/L3 re-read on that range
    rows = []
    for e in EPS:
        Tp = T[str(e)]
        if Tp is None: continue
        rw = [r for r in regions['+'.join(Tp)]['rows'] if r['eps'] == e][0]
        rows.append(('eps%g' % e, e, rw['band'][0], rw['band'][1]))
    if rows:
        out['L5_own'] = L5_on_band(spec, holds_of(spec), pi, lab, rows, steps, 'own', log)
        out['range_own'] = steps.get('range_own', lambda: range_at(thi, log))
        laws = {lam: steps.get('work_lam%g' % lam, lambda: working_law(spec, lam)) for lam in [1.0] + LAMS}
        out['L2L3_own'] = L2L3(spec, laws, out['range_own'])
    json.dump(out, open(os.path.join(outdir, arm + '.stageB.json'), 'w'), indent=1, default=float)
    log('stage B done', arm)


def range_at(thi, log):
    P = M.params(); gains = sorted(set(GAINS + [float(k) for k in P['Ks']]))
    ts = sorted(set(thi[str(e)] for e in EPS if thi.get(str(e)))); res = {}
    for lam in [1.0] + LAMS:
        hold = {}
        for K in gains:
            Q, G, inf = M.build(dict(P, Ks=[K]), world='two', sig='held', level=0, lam=lam)
            pi, _ = LA.stationary(Q); lab = inf['lab']
            for cc in (0, 1):
                m = (G[3] == cc) & (lab == 0); p0 = np.where(m, pi, 0.0); p0 /= p0.sum()
                for t, vv in zip(ts, kry.propagate(Q.T.tocsr(), p0, ts, m=40, tol=1e-11)):
                    hold[(K, cc, t)] = -math.log(max(float(vv[lab == 1].sum()), 1e-300))
        row = {}
        for e in EPS:
            t = thi.get(str(e))
            if not t: row[str(e)] = dict(in_range=False, note='no tau_hi'); continue
            best = {cc: max(hold[(K, cc, t)] for K in gains) for cc in (0, 1)}
            row[str(e)] = dict(in_range=bool(all(best[cc] > math.log(1 / e) for cc in (0, 1))), best_D_by_regime=best)
        res[str(lam)] = row; log('range_own lam', lam, {k: v['in_range'] for k, v in row.items()})
    return res


if __name__ == '__main__':
    if sys.argv[1] == 'range':
        os.makedirs(sys.argv[2], exist_ok=True); range_ref(sys.argv[2])
    elif sys.argv[1] == 'crit':
        os.makedirs(sys.argv[3], exist_ok=True); stage_b(sys.argv[2], sys.argv[3])
    else:
        os.makedirs(sys.argv[2], exist_ok=True); stage_a(sys.argv[1], sys.argv[2])
