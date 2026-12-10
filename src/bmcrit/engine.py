"""The criterion engine.

evaluate() runs the criterion on one region of a chain, given the chain's region module (regulator/crit.py,
two_setters/crit2.py or redundancy/crit_r.py: each a layout of atoms and parts over region.py, supplying Region,
span_grid and key) and the linear-algebra module,
with the closures taken as per-value keeps. Own return and interaction are decided under two readings of the closure
exponent from the same propagations, in one pass:
  'CR2'  the criterion as published: each label value's leak is read on its own, D_a = -ln(1 - keep_a);
         Delta_law = max_a [D_a(Q) - D_a(Q_r)]; delta = min over splits of max_a [D_a(Q) - D_a(cut)].
  'CR'   the earlier reading through the larger leak, D = -ln(1 - min_a keep_a); Delta_law = D(Q) - D(Q_r);
         delta = min over splits of D(Q) - D(cut). Kept for regression against runs made before the per-value reading.
Everything else (band top, lower edge, floor, parents, copy test, drive laws, gate, placements, tie rule, band) reads D
as the earlier code did and is shared by the two readings.
Accuracy: a second propagator (uniformization) at t0 and tau_hi of each eps; eta is reported for D and for the
per-value D_a."""
import math, time, itertools
import numpy as np

RULES = ('CR', 'CR2')


def Dmin(k):
    return -np.log(np.maximum(1 - np.min(k, axis=0), 1e-300))


def Dval(k):
    return -np.log(np.maximum(1 - np.asarray(k), 1e-300))


def loss(rule, kq, kx):
    """ln(leak_x / leak_q) under the rule, per span (positive: the law x leaks more)."""
    if rule == 'CR': return Dmin(kq) - Dmin(kx)
    return (Dval(kq) - Dval(kx)).max(0)


def evaluate(C, LA, Q, G, lab, pi, parts, eps_list, thi, Kcl_fn, log=print, cache=None):
    """C: the chain's region module (Region, span_grid, key); LA: its linalg module (keeps_krylov, keeps_unif,
    stationary). Kcl_fn(ts) -> keeps (2, len(ts)) of the actual law from the restricted ensembles (cached by caller).
    Returns dict(rows={'CR': [...], 'CR2': [...]}, info, pv) with pv the per-value numbers behind both rules.
    cache(name, fn) -> array: a checkpoint store for each law's propagation (a unit cut short resumes there)."""
    if cache is None: cache = lambda name, fn: np.asarray(fn())
    t00 = time.time(); Rg = C.Region(Q, G, lab, pi, parts); key = C.key
    ed = Rg.edge(); log('edge', parts, {k: ed[k] for k in ('t_mix', 'eps_star', 'D_k', 'mass_pi_min')}, round(time.time() - t00))
    grids = {}
    for e in eps_list:
        th = thi.get(str(e))
        if th is None or ed['mass_pi_min'] <= e or th < ed['t_mix']: continue
        grids[e] = C.span_grid(th, ed['t_mix'], e)
    U = sorted(set(t for g in grids.values() for t in g))
    rows = {r: [] for r in RULES}; info = dict(region=parts, edge=ed); pv = {}
    if not U:
        for e in eps_list:
            row = dict(eps=e, admitted=False, why='degenerate' if ed['mass_pi_min'] <= e else 'tau_hi < t0',
                       tau_hi=thi.get(str(e)), t0=ed['t_mix'])
            for r in RULES: rows[r].append(dict(row))
        return dict(rows=rows, info=info, pv=pv)
    Qr = Rg.replaced()
    Kq = dict(zip(map(key, U), cache('K_Q', lambda: Kcl_fn(U)).T))
    Kr = dict(zip(map(key, U), cache('K_Qr', lambda: LA.keeps_krylov(Qr, lab, Rg.starts, U)).T)); log('Q_r done', round(time.time() - t00))
    kq = lambda g: np.array([Kq[key(t)] for t in g]).T
    kr = lambda g: np.array([Kr[key(t)] for t in g]).T
    Dq = {k: float(Dmin(v[:, None])[0]) for k, v in Kq.items()}; Dr = {k: float(Dmin(v[:, None])[0]) for k, v in Kr.items()}
    dl = {r: {e: loss(r, kq(g), kr(g)) for e, g in grids.items()} for r in RULES}
    pv['leaks_t0_thi'] = {str(e): dict(Q=(1 - kq([g[0], g[-1]])).tolist(), Qr=(1 - kr([g[0], g[-1]])).tolist()) for e, g in grids.items()}
    # shortcut of the earlier code: CR fails own return at every eps -> CR2 does too (CR2's Delta_law >= CR's), nothing else computed
    fails_all = all(dl['CR'][e].max() > math.log(1 + e) for e in grids)
    if fails_all:
        for r in RULES:
            for e in eps_list:
                if e not in grids: rows[r].append(dict(eps=e, admitted=False, why='no candidate range')); continue
                d = dl[r][e]; orr = bool(d.max() <= math.log(1 + e))
                rows[r].append(dict(eps=e, dlaw=[float(d.min()), float(d.max())], own_return=orr, dlaw_at_tau_hi=float(d[-1]),
                                    tau_hi=thi.get(str(e)), t0=ed['t_mix'], admitted=False if not orr else None,
                                    why='own return' if not orr else 'own return only computed'))
        info['sec'] = round(time.time() - t00); return dict(rows=rows, info=info, pv=pv)
    par = Rg.parents(); pir = cache('pi_r', lambda: LA.stationary(Qr)[0]); pres = dict(zip(('residual', 'rel_residual'), LA.residual(Qr, pir)))
    Pe, mpir = Rg.held(pir, par)
    info.update(parents=par, P_e=Pe, mass_pir_min=mpir, pir_residual=pres)
    log('parents', par, 'P_e', Pe, 'mass_pir', mpir, round(time.time() - t00))
    Eat = Rg.Eat; FL = {}; TV = {}
    for kk in range(len(Eat) + 1):
        for F in itertools.combinations(Eat, kk):
            nm = '+'.join(C.NAME[a] for a in F) or '-'
            FL[nm] = dict(zip(map(key, U), cache('D_F_' + nm, lambda F=F: Rg.F_law_closures(list(F), U))))
            TV[nm] = Rg.tv_gate(pir, par, list(F))
    log('F-laws done', round(time.time() - t00)); info['TV'] = TV
    cl = Rg.cut_laws()
    cutK = {nm: dict(zip(map(key, U), cache('K_cut_' + nm.replace('|', '__'), lambda Qc=Qc: LA.keeps_krylov(Qc, lab, Rg.starts, U)).T))
            for nm, Qc in cl.items()}
    log('cut laws done', round(time.time() - t00))
    FZ = {}; base_rows = []
    for e in eps_list:
        tol = math.log(1 + e); row = dict(eps=e, tau_hi=thi.get(str(e)), t0=ed['t_mix'], nondeg=ed['mass_pi_min'] > e,
                                          floor=ed['D_k'] > math.log(2), TV_empty=TV['-'])
        if e not in grids:
            row.update(admitted=False, why='degenerate' if not row['nondeg'] else 'tau_hi < t0'); base_rows.append((row, None)); continue
        g0 = grids[e]; th = g0[-1]
        dr = np.array([Dr[key(t)] for t in g0])
        plateau = np.abs((dr - dr[-1]) - (math.log(th) - np.log(g0))) <= tol
        nEat = len(Eat); cands = []
        for F, Dm in FL.items():
            Fs = [] if F == '-' else F.split('+'); partial = 0 < len(Fs) < nEat
            okA = np.abs(np.array([Dm[key(t)] for t in g0]) - dr) <= tol
            for kind in ('F', 'L'):
                if kind == 'L' and TV[F] > e: continue
                base = okA if kind == 'F' else (plateau & (okA if len(Fs) == nEat else True))
                base = np.broadcast_to(base, (len(g0),)).copy()
                if not base[-1]: continue
                i = len(g0) - 1
                while i > 0 and base[i - 1]: i -= 1
                rank = (g0[i], len([p for p in Fs if p in par]), 0 if kind == 'L' else 1, len(Fs))
                cands.append(dict(kind=kind, F=F, Fs=Fs, partial=partial, base=base, rank=rank))
        cands.sort(key=lambda d: d['rank']); best = None; per = {}
        for cd in cands:
            if best is not None and cd['rank'] >= best['rank']: break
            ok = cd['base']
            if cd['partial']:
                if cd['F'] not in FZ:
                    Qf = Rg.frozen_only([C.PART[p] for p in cd['Fs']])
                    FZ[cd['F']] = dict(zip(map(key, U), Dmin(cache('K_fo_' + cd['F'], lambda Qf=Qf: LA.keeps_krylov(Qf, lab, Rg.starts, U)))))
                    log('frozen-only', cd['F'], round(time.time() - t00))
                ok = ok & (np.abs(np.array([FZ[cd['F']][key(t)] for t in g0]) - dr) <= tol)
                if not ok[-1]: per[cd['kind'] + ':' + cd['F']] = None; continue
                i = len(g0) - 1
                while i > 0 and ok[i - 1]: i -= 1
                cd = dict(cd, rank=(g0[i],) + cd['rank'][1:])
            per[cd['kind'] + ':' + cd['F']] = cd['rank'][0]
            if best is None or cd['rank'] < best['rank']: best = cd
        row['top_gaps'] = {F: float(Dm[key(th)] - dr[-1]) for F, Dm in FL.items()}
        row['plateau_from'] = next((g0[i] for i in range(len(g0)) if plateau[i:].all()), None)
        row['tau_lo_by'] = per
        if best is not None:
            lo = best['rank'][0]
            row.update(band=[lo, th], placement='a' if best['kind'] == 'F' else 'b', F=best['F'],
                       conditions=[p for p in best['Fs'] if p in par], n_band=len([t for t in g0 if t >= lo]))
        row['held'] = bool(mpir > e and Pe <= e)
        base_rows.append((row, best))
    for r in RULES:
        for row0, best in base_rows:
            row = dict(row0); e = row['eps']
            if e not in grids: rows[r].append(row); continue
            tol = math.log(1 + e); g0 = grids[e]; d = dl[r][e]
            row.update(dlaw=[float(d.min()), float(d.max())], own_return=bool(d.max() <= tol))
            if best is None:
                row.pop('held', None)
                row.update(admitted=False, why='own return' if not row['own_return'] else 'no placement at tau_hi'); rows[r].append(row); continue
            grid = [t for t in g0 if t >= row['band'][0]]
            if cutK:
                per_split = {nm: loss(r, kq(grid), np.array([cv[key(t)] for t in grid]).T) for nm, cv in cutK.items()}
                dd = np.min(list(per_split.values()), axis=0)
                row.update(delta=[float(dd.min()), float(dd.max())], interaction=bool(dd.min() >= tol),
                           weakest_split=min(per_split, key=lambda k: per_split[k].min()))
            row['admitted'] = bool(row['own_return'] and row.get('interaction', True) and not row['held'] and row['nondeg'] and row['floor'])
            row['why'] = 'admitted' if row['admitted'] else ('own return' if not row['own_return'] else (
                'interaction' if not row.get('interaction', True) else ('held' if row['held'] else 'floor')))
            rows[r].append(row)
    # accuracy: second propagator at t0 and tau_hi of each eps, for D (CR) and for the per-value D_a (CR2)
    acc = {}
    for e, g0 in grids.items():
        pts = sorted(set([g0[0], g0[-1]]))
        u_cl = cache('U_Q_%s' % e, lambda: LA.keeps_unif(Q, lab, Rg.starts, pts)); u_r = cache('U_Qr_%s' % e, lambda: LA.keeps_unif(Qr, lab, Rg.starts, pts))
        k_cl = kq(pts); k_r = kr(pts)
        eta = max(np.abs(Dmin(u_cl) - Dmin(k_cl)).max(), np.abs(Dmin(u_r) - Dmin(k_r)).max())
        eta2 = max(np.abs(Dval(u_cl) - Dval(k_cl)).max(), np.abs(Dval(u_r) - Dval(k_r)).max())
        acc[str(e)] = dict(spans=pts, eta=float(eta), eta_in_ln1e=float(eta / math.log(1 + e)),
                           eta_per_value=float(eta2), eta_per_value_in_ln1e=float(eta2 / math.log(1 + e)))
    info['accuracy_D5a'] = acc; log('D5a', acc)
    info['sec'] = round(time.time() - t00)
    return dict(rows=rows, info=info, pv=pv)


REPRO_FIELDS = ('admitted', 'why', 'own_return', 'placement', 'F', 'conditions', 'interaction', 'held', 'nondeg', 'floor')
REPRO_NUM = ('t0', 'tau_hi', 'dlaw', 'band', 'delta', 'TV_empty')


def compare_rows(a, b, tol=1e-7):
    """CR rows (a) against rows stored by the earlier code (b): verdict fields equal, numeric fields within tol relative."""
    eq = True; dmax = 0.0; where = []
    bb = {r['eps']: r for r in b}
    for ra in a:
        rb = bb.get(ra['eps'])
        if rb is None: eq = False; where.append((ra['eps'], 'missing')); continue
        for k in REPRO_FIELDS:
            if (ra.get(k) is None) != (rb.get(k) is None) or (ra.get(k) is not None and ra.get(k) != rb.get(k)):
                if not (k == 'admitted' and not ra.get(k) and not rb.get(k)):
                    eq = False; where.append((ra['eps'], k, ra.get(k), rb.get(k)))
        for k in REPRO_NUM:
            x, y = ra.get(k), rb.get(k)
            if x is None or y is None: continue
            x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
            if x.shape != y.shape: eq = False; where.append((ra['eps'], k, 'shape')); continue
            fin = np.isfinite(x) & np.isfinite(y)
            if fin.any(): dmax = max(dmax, float(np.max(np.abs(x[fin] - y[fin]) / np.maximum(1.0, np.abs(y[fin])))))
    return dict(verdicts_equal=eq, max_rel_diff=dmax, mismatches=where[:6], pass_=bool(eq and dmax <= tol))
