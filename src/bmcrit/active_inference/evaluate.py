"""The four conditions computable without a body (setting, reading, direction, running) for the attentional level,
and the geometry contrast, from the runs' outputs (self-record paper, Appendix F).
Usage: python -m bmcrit.active_inference.evaluate <outputs_dir>  -> prints and writes <outputs_dir>/verdicts.json"""
import json, os, sys
import numpy as np

D = sys.argv[1]
EPS = [0.01, 0.05, 0.1]
DK = 1.5
LREF = '0.5'
load = lambda a: json.load(open(os.path.join(D, f'{a}.json')))
hi, lo = load('code_fixed_hi'), load('code_fixed_lo')
lams = [k for k in hi['rows']]
Lam = [k for k in lams if max(hi['rows'][k]['bal_acc'], lo['rows'][k]['bal_acc']) >= 0.6]
V = dict(range=Lam, bal_acc={k: [hi['rows'][k]['bal_acc'], lo['rows'][k]['bal_acc']] for k in lams})


def verdicts(d, kind):
    rows = d['rows']
    out = {}
    # setting
    if kind == 'code':
        ok = all(min(rows[k]['pfocus'], 1 - rows[k]['pfocus']) - 2 * rows[k]['pfocus_se'] > 0 for k in Lam)
    else:
        ok = all(sum(m > 1e-4 for m in rows[k]['ghist']) >= 2 for k in Lam)
    out['setting'] = 'holds' if ok else 'fails'
    others = [k for k in Lam if k != LREF]
    for e in EPS:
        lo_ = max(rows[k]['tv'] - 2 * rows[k]['tv_se'] for k in others)
        hi_ = max(rows[k]['tv'] + 2 * rows[k]['tv_se'] for k in others)
        out[f'reading@{e}'] = 'holds' if lo_ > e else ('fails' if hi_ <= e else 'undecided')
        wlo = max(rows[k]['wrong_way'] - 2 * rows[k]['wrong_way_se'] for k in Lam)
        whi = max(rows[k]['wrong_way'] + 2 * rows[k]['wrong_way_se'] for k in Lam)
        out[f'direction@{e}'] = 'fails' if wlo > e * DK else ('holds' if whi <= e * DK else 'undecided')
    r = rows[LREF]
    out['running'] = 'holds' if r['run'] - 2 * r['run_se'] > 0 else 'fails'
    out['holding'] = 'not computable (no body, label or thing)'
    k_tv = max(others, key=lambda k: rows[k]['tv'] - 2 * rows[k]['tv_se'])
    k_w = max(Lam, key=lambda k: rows[k]['wrong_way'])
    out['margins'] = dict(
        max_tv=dict(lam=k_tv, tv=rows[k_tv]['tv'], se=rows[k_tv]['tv_se']),
        max_wrong_way=dict(lam=k_w, W=rows[k_w]['wrong_way'], se=rows[k_w]['wrong_way_se'],
                           tolerances=[e * DK for e in EPS]),
        gbar={k: rows[k]['gbar'] for k in lams},
        run_mass={k: (rows[k]['run'], rows[k]['run_se']) for k in lams},
        tv={k: (rows[k]['tv'], rows[k]['tv_se']) for k in lams},
        burn_check={k: (rows[k]['gbar_first_half'], rows[k]['gbar_second_half']) for k in lams})
    return out


for arm, kind in [('code', 'code'), ('belief', 'belief'), ('code_fixed_hi', 'code'),
                  ('code_fixed_lo', 'code'), ('code_surrogate', 'code'), ('belief_surrogate', 'belief')]:
    if os.path.exists(os.path.join(D, f'{arm}.json')):
        V[arm] = verdicts(load(arm), kind)
# validity gates
gates = {}
for b in ('code_fixed_hi', 'code_fixed_lo'):
    rows = load(b)['rows']
    gates[b] = all(rows[k]['tv'] == 0 and rows[k]['run'] == 0 and rows[k]['wrong_way'] == 0 for k in lams)
for s in ('code_surrogate', 'belief_surrogate'):
    if s in V:
        gates[s] = (V[s]['reading@0.01'] == 'fails', V[s]['direction@0.01'] == 'holds')
V['validity_gates'] = gates
gp = os.path.join(D, 'geometry.json')
g = json.load(open(gp)) if os.path.exists(gp) else dict(categorical={}, gaussian={})
G = {}
for s0, rows in g['categorical'].items():
    dev = max(abs(r['J_rec'] / r['J_data'] - 1) for r in rows)
    dev9 = max(abs(r['J_rec_tol9'] / r['J_data'] - 1) for r in rows)
    by = {r['gamma']: r for r in rows}
    G[s0] = dict(G1_max_rel_dev=dev, G1_max_rel_dev_tol9=dev9, G1=dev <= 1e-6,
                 G1_float64_12digits_max_rel_dev=max(abs(r['J_rec_float64_12digits'] / r['J_data'] - 1) for r in rows),
                 G1_float64_first_gamma_dev_gt_1e6=next((r['gamma'] for r in rows if abs(r['J_rec_float64_12digits'] / r['J_data'] - 1) > 1e-6), None),
                 G2_ratio=by[2.0]['d_post_meandata'] / by[0.5]['d_post_meandata'],
                 G2_ratio_expected=by[2.0]['d_post_expected'] / by[0.5]['d_post_expected'],
                 G3_ratio=by[2.0]['J_rec_noisy'] / by[0.5]['J_rec_noisy'])
    G[s0]['G2'] = not (1 / 1.1 <= G[s0]['G2_ratio'] <= 1.1)
    G[s0]['G3'] = G[s0]['G3_ratio'] > 1.1
gerr = 0.0; inv = True
for key, rows in g['gaussian'].items():
    for r in rows:
        gerr = max(gerr, abs(r['J_rec_numeric'] / r['J_rec'] - 1), abs(r['d_post_numeric'] / r['d_post'] - 1))
        if key.endswith('sigma_r=0.0'):
            inv &= abs(r['J_rec'] / r['J_data'] - 1) < 1e-12
G['G4'] = dict(max_rel_err=gerr, invariant_at_sigma_r0=inv, pass_=gerr <= 1e-6 and inv)
V['geometry'] = G
json.dump(V, open(os.path.join(D, 'verdicts.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in V.items()}, indent=1, default=str)[:20000])
