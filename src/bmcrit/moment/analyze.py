"""The preregistered criteria, evaluated from the run files of bmcrit.moment.run.

    python -m bmcrit.moment.analyze OUT      writes OUT/analysis.json and prints the verdicts

The keys of analysis.json are described in outputs/README.md. BANDS holds the time bands of the regulator under the
criterion, from its stored criterion runs.
"""
import os, sys, json, math, glob
import numpy as np
from . import chain

L125, L115 = math.log(1.25), math.log(1.15)
QS = [0.002, 0.0447, 1.0]; LAMS = [0.02, 0.2, 2.0, 6.32, 20.0]; KCS = [0.0005, 0.005, 0.05]
BANDS = {'design': dict(lo=2.90, hi={0.01: 5.20, 0.05: 28.2, 0.1: 60.3}),
         'noisy': dict(lo=22.3, hi={0.05: 27.6, 0.1: 58.2}),
         'clear': dict(lo=1.00, hi={0.01: 5.03})}


def load(out):
    D = {}
    for f in glob.glob(os.path.join(out, '*.json')):
        d = json.load(open(f))
        if 'task' in d: D[d['task']] = d
    return D


def V(x): return math.inf if x is None else x          # censored (beyond U_MAX) -> inf


def sp_of(res, tag=''):
    a = V(res['spR' + tag]['sp']); b = V(res['spS' + tag]['sp']) if ('spS' + tag) in res else 0.0
    return max(a, b)


def fmt(x, d=3):
    if x is None: return 'cens.'
    if isinstance(x, float) and math.isinf(x): return '>4000'
    if isinstance(x, bool): return str(x)
    if isinstance(x, (int, float)):
        if x == 0: return '0'
        return f'{x:.{d}g}'
    return str(x)


def surv_at(curve, u):
    T, S = np.array(curve['T']), np.array(curve['S'])
    return float(np.interp(u, T, S)) if u <= T[-1] else float(S[-1])


def analyse_runs(out):
    D = load(out); A = {}; lines = []
    one = {}
    for q in QS:
        for lam in LAMS:
            k = f'one_lam{lam:g}_q{q:g}'
            if k in D: one[(q, lam)] = D[k]['result']
    # ---------------- C1
    c1 = []; excluded = []
    for (q, lam), R in one.items():
        for K in chain.GAINS:
            H = R[f'H{K:g}']; tau = H['res']['mom']['tau']; tan = H['tau_an']
            if tan < 0.5: continue
            Ti = H['T_intact']; s3 = math.exp(-3 * tan / Ti)      # survival over 3 tau_an under the actual law, exponential dwell
            row = dict(q=q, lam=lam, K=K, tau=tau, tau_an=tan, ratio=(tau / tan if tau else None), surv3=s3, T_intact=Ti)
            if s3 < 0.5: excluded.append(row); continue
            row['ok'] = tau is not None and abs(math.log(tau / tan)) <= L115; c1.append(row)
    A['C1'] = dict(rows=c1, excluded=excluded, PASS=all(r['ok'] for r in c1), n=len(c1), n_fail=sum(not r['ok'] for r in c1))
    # ---------------- C2a, C2b, C3
    c2a, c2b, c3 = [], [], []
    for (q, lam), R in one.items():
        S, F = R['S']['res'], R['F']['res']
        tS, tF = S['mom']['tau'], F['mom']['tau']
        c2a.append(dict(q=q, lam=lam, Kmean=R['S']['Kmean'], tauS=tS, tauF=tF, ratio=tS / tF, ok=abs(math.log(tS / tF)) <= L125))
        for s in range(3):
            if f'mom|{s}' in S:
                ts = S[f'mom|{s}']['tau']
                c2b.append(dict(q=q, lam=lam, s=s, mass=R['S']['sigma_marginal'][s], tau_s=ts, tauS=tS, ratio=ts / tS, ok=abs(math.log(ts / tS)) <= L125))
        spS = sp_of(S); mS = V(S['mS']['sp']); spF = V(F['spR']['sp'])
        r = spS / mS if mS > 0 else math.inf
        verdict = 'holds' if abs(math.log(r)) <= L125 else ('reaches past' if r > 1.25 else 'falls short')
        c3.append(dict(q=q, lam=lam, SP=spS, SP_R=V(S['spR']['sp']), SP_Sigma=V(S['spS']['sp']), M_Sigma=mS, ratio=r, verdict=verdict,
                       SP_F=spF, SP_vs_F=spS / spF, SP_eq_F=abs(math.log(spS / spF)) <= L125, tauS=tS, SP_over_tau=spS / tS))
    A['C2a'] = dict(rows=c2a, PASS=all(r['ok'] for r in c2a), n=len(c2a))
    A['C2b'] = dict(rows=c2b, PASS=all(r['ok'] for r in c2b), n=len(c2b))
    vs = [r['verdict'] for r in c3]
    A['C3'] = dict(rows=c3, verdict='HOLDS' if all(v == 'holds' for v in vs) else ('FAILS' if all(v != 'holds' for v in vs) else 'MIXED'))
    # ---------------- C4
    vol = []
    for lam in LAMS:
        pts = [(q, one[(q, lam)]['S']['res']) for q in QS if (q, lam) in one]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                (qa, a), (qb, b) = pts[i], pts[j]
                ta, tb = a['mom']['tau'], b['mom']['tau']; sa, sb = sp_of(a), sp_of(b)
                # the part of the move not reproduced by a held gain K* (grid gain nearest the 'from' world's mean gain)
                Ka = one[(qa, lam)]['S']['Kmean']; Ks_ = min(chain.GAINS, key=lambda g: abs(math.log(g / Ka)))
                ha = one[(qa, lam)][f'H{Ks_:g}']['res']['mom']['tau']; hb = one[(qb, lam)][f'H{Ks_:g}']['res']['mom']['tau']
                Fa = one[(qa, lam)]['F']['res']; Fb = one[(qb, lam)]['F']['res']
                vol.append(dict(lam=lam, q_from=qa, q_to=qb, dln_tau=math.log(tb / ta), dln_sp=math.log(sb / sa),
                                dln_ratio=math.log((sb / tb) / (sa / ta)), Kstar=Ks_, dln_tau_held=math.log(hb / ha),
                                dln_tau_sigma=math.log(tb / ta) - math.log(hb / ha),
                                dln_Kmean=math.log(one[(qb, lam)]['S']['Kmean'] / Ka),
                                dln_ratio_F=math.log((V(Fb['spR']['sp']) / Fb['mom']['tau']) / (V(Fa['spR']['sp']) / Fa['mom']['tau']))))
    volvol = []
    for lam in [2.0, 20.0]:
        Rk = {kc: D.get(f'vol_kc{kc:g}_lam{lam:g}') for kc in KCS}
        for tag in ['', '|C0', '|C1']:
            pts = [(kc, Rk[kc]['result']['res']) for kc in KCS if Rk[kc]]
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    (ka, a), (kb, b) = pts[i], pts[j]
                    ta, tb = a['mom' + tag]['tau'], b['mom' + tag]['tau']; sa, sb = sp_of(a, tag), sp_of(b, tag)
                    volvol.append(dict(lam=lam, start=tag or 'pi', kc_from=ka, kc_to=kb, dln_tau=math.log(tb / ta), dln_sp=math.log(sb / sa),
                                       dln_ratio=math.log((sb / tb) / (sa / ta))))
    c4vol_total = any(abs(r['dln_tau']) >= L125 for r in vol)
    c4vol = any(abs(r['dln_tau']) >= L125 and abs(r['dln_tau_sigma']) >= L125 for r in vol)
    c4vv = any(abs(r['dln_sp']) >= L125 and abs(r['dln_ratio']) >= L125 for r in volvol)
    c4sep = any(abs(r['dln_ratio']) >= L125 and (abs(r['dln_tau']) >= L125 or abs(r['dln_sp']) >= L125) for r in vol + volvol)
    k106 = 'HOLDS' if (c4vol and c4vv and c4sep) else ('FAILS' if not (c4vol or c4vv or c4sep) else 'PARTIAL')
    A['C4'] = dict(vol=vol, volvol=volvol, C4_vol=c4vol, C4_vol_any_route=c4vol_total, C4_volvol=c4vv, C4_sep=c4sep, K106=k106,
                   max_abs_dln_tau_vol=max(abs(r['dln_tau']) for r in vol), max_abs_dln_ratio_vol=max(abs(r['dln_ratio']) for r in vol),
                   max_abs_dln_sp_volvol=max(abs(r['dln_sp']) for r in volvol) if volvol else None,
                   max_abs_dln_ratio_volvol=max(abs(r['dln_ratio']) for r in volvol) if volvol else None)
    # contrast arm: design-type worlds T(kc)
    tk = []
    for kc in KCS:
        d = D.get(f'design_kc{kc:g}')
        if not d: continue
        r = d['result']['res']
        for tag in ['', '|C0', '|C1']:
            tk.append(dict(kc=kc, start=tag or 'pi', tau=r['mom' + tag]['tau'], SP=sp_of(r, tag), M_Sigma=V(r['mS' + tag]['sp']),
                           Kmean=d['result'].get('Kmean' + tag) if tag else d['result']['Kmean']))
    A['T_contrast'] = tk
    # ---------------- C5 (descriptive)
    c5 = []
    dh = D.get('design_held_kc0.0005'); dz = D.get('design_kc0.0005')
    def place(x, band, eps):
        if x is None or eps not in band['hi']: return None
        return 'below' if x < band['lo'] else ('inside' if x <= band['hi'][eps] else 'above')
    def add(world, setting, tau, sp, K=None):
        b = BANDS[world]
        row = dict(world=world, setting=setting, tau=tau, SP=sp, W25=(2.5 / K if K else None))
        for e in (0.01, 0.05, 0.1):
            row[f'tau@{e}'] = place(tau, b, e); row[f'SP@{e}'] = place(sp, b, e)
        c5.append(row)
    if dz:
        r = dz['result']['res']
        add('design', 'Sigma working (pi)', r['mom']['tau'], sp_of(r))
        for c in (0, 1): add('design', f'Sigma working (regime {"noisy" if c == 0 else "clear"} start)', r[f'mom|C{c}']['tau'], sp_of(r, f'|C{c}'))
    if dh:
        for K in (7.07, 0.01):
            r = dh['result'][f'H{K:g}']['res']
            add('design', f'held K={K:g} (pi)', r['mom']['tau'], V(r['spR']['sp']), K)
            for c in (0, 1): add('design', f'held K={K:g} (regime {"noisy" if c == 0 else "clear"} start)', r[f'mom|C{c}']['tau'], V(r[f'spR|C{c}']['sp']), K)
    for world, key in (('noisy', (0.002, 20.0)), ('clear', (1.0, 0.02))):
        if key not in one: continue
        R = one[key]
        add(world, 'Sigma working', R['S']['res']['mom']['tau'], sp_of(R['S']['res']))
        for K in (7.07, 0.01): add(world, f'held K={K:g}', R[f'H{K:g}']['res']['mom']['tau'], V(R[f'H{K:g}']['res']['spR']['sp']), K)
    A['C5'] = c5
    # law in force
    lif = []
    for key in ('lif_lam20_q0.002', 'lif_lam0.02_q1'):
        d = D.get(key)
        if d:
            r = d['result']['res']; lif.append(dict(task=key, tau=r['mom']['tau'], SP_R=V(r['spR']['sp']), SP_Sigma=V(r['spS']['sp']), M_Sigma=V(r['mS']['sp']),
                                                  Kmean=d['result']['Kmean'], sigma_marginal=d['result']['sigma_marginal']))
    A['LIF'] = lif
    return A


if __name__ == '__main__':
    A = analyse_runs(sys.argv[1])
    json.dump(A, open(os.path.join(sys.argv[1], 'analysis.json'), 'w'), indent=1, default=float)
    for k in ('C1', 'C2a', 'C2b'):
        print(k, 'PASS' if A[k]['PASS'] else 'FAIL', A[k].get('n'), A[k].get('n_fail'))
    print('C3', A['C3']['verdict']); print('C4', {k: A['C4'][k] for k in A['C4'] if not isinstance(A['C4'][k], list)})
