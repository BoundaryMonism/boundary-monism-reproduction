"""Appendix D of the criterion paper, from the stored outputs: floor sensitivity, closure-curve monotonicity, and the
designed cases' band-top ratio.

(a) Floor. Every admitted (case, region, label, grid tolerance) with its gap degree d_k, and which admissions a floor
    of ln 4 or ln 10 in place of ln 2 would remove (selections are not recomputed).
(b) Monotonicity. On every stored closure curve, the largest rise of D_cl and the number of crossings of each grid
    level ln(1/eps). The holder and designed cases' curves are recomputed on a dense span grid (recompute=True).
(c) Designed cases. tau_hi / (t_exit ln(1/(1-eps))) at eps = 0.05, and the smallest eps at which tau_hi >= t0
    (recompute=True).

    python -m bmcrit.numerics [--recompute]     writes runs/numerics/tables.json

The stored result of the published run is outputs/criterion/numerics/stored_tables.json."""
import sys, json, math, glob, os
import numpy as np

from .paths import outputs, run_dir
from .npztree import load_tree

L4, L10 = math.log(4), math.log(10)
GRID = ['0.01', '0.02', '0.05', '0.1', '0.2']
REG_ARMS = ('design', 'err_lo', 'oracle', 'design_noisy', 'design_clear')


def _floor(rows):
    return dict(n_admitted=len(rows), min_Dk=min((r['D_k'] for r in rows), default=None),
                lost_ln4=[r for r in rows if r['D_k'] <= L4], lost_ln10=[r for r in rows if r['D_k'] <= L10])


# ---------------- (a) floor
def floor_textbook():
    rows = []
    for p in sorted(glob.glob(outputs('criterion', 'textbook', 'eval_*.json'))):
        d = json.load(open(p))
        for reg, v in d['regions'].items():
            for g in v['grid']:
                if g.get('admitted'):
                    rows.append(dict(case=d['case'], region=reg, eps=g['eps'], D_k=v['window']['D_k']))
    return _floor(rows)


def floor_two_objects():
    rows = []
    for p in sorted(glob.glob(outputs('criterion', 'two-objects', 'eval_*.json'))):
        d = json.load(open(p)); name = os.path.basename(p)[5:-5]
        for e in GRID:
            for reg in d['grid'][e]['admitted']:
                rows.append(dict(case=name, region=reg, eps=float(e), D_k=d['static'][reg]['D_k']))
    return _floor(rows)


def floor_toggle():
    rows = []
    for p in sorted(glob.glob(outputs('criterion', 'toggle', 'eval_R*.json'))):
        d = json.load(open(p)); st = d['stats']
        for g in d['grid']:
            if g.get('admitted'):
                rows.append(dict(case='%s %s' % (d['regime'], d['label']), region=d['region'], eps=g['eps'],
                                 D_k=st['window']['D_k']))
    return _floor(rows)


def floor_grain():
    rows = []
    for p in sorted(glob.glob(outputs('criterion', 'grain', 'arm_G_*.json'))):
        d = json.load(open(p))
        for key, it in d['items'].items():
            for e, g in it['grid'].items():
                if isinstance(g, dict) and g.get('admitted'):
                    rows.append(dict(case=d['arm'], region=it['region'], label=it['label'], eps=float(e),
                                     D_k=it['summary']['window']['D_k']))
    return _floor(rows)


def floor_disjoint():
    rows = []
    for p in sorted(glob.glob(outputs('criterion', 'disjointness', 'arm_*.json'))):
        d = json.load(open(p))
        regs = d['primary']['regions']
        for be in d['primary']['by_eps']:
            if round(be['eps'], 6) not in (0.01, 0.02, 0.05, 0.1, 0.2): continue
            for key in be.get('admitted', be.get('selected', [])):
                k = key if isinstance(key, str) else ' @ '.join(key)
                if k in regs and 'window' in regs[k]:
                    rows.append(dict(case=d['arm'], region=k, eps=be['eps'], D_k=regs[k]['window']['D_k']))
    return _floor(rows)


def floor_regulator():
    rows = []
    for arm in REG_ARMS:
        d = json.load(open(outputs('self-record', 'regulator', 'run', '%s.crit.json' % arm)))
        for reg, v in d['regions'].items():
            e = v['info'].get('edge') or {}
            for r in v['rows']:
                if r.get('admitted') and e.get('D_k') is not None:
                    rows.append(dict(case=arm, region=reg, eps=r['eps'], D_k=e['D_k']))
    return _floor(rows)


def floor_holders():
    """D_k from the projected window (Table D2's computation), admitted grid points from the holder records."""
    q = {}
    for l in open(outputs('criterion', 'numerics', 'qsd_compare.jsonl')):
        r = json.loads(l); q[r['case']] = r
    rows = []
    for r in json.load(open(outputs('criterion', 'holders', 'records.json'))):
        x = q.get('holder: ' + r['case'])
        if r.get('admitted') and x and x.get('tf_proj'):
            rows.append(dict(case=r['case'], eps=r['eps'], D_k=math.log(x['tL_proj'] / x['tf_proj'])))
    return _floor(rows)


FLOOR = [('textbook', floor_textbook), ('two objects', floor_two_objects), ('toggle', floor_toggle),
         ('grain', floor_grain), ('disjoint', floor_disjoint), ('regulator', floor_regulator),
         ('holders', floor_holders)]


# ---------------- (b) monotonicity
def mono(ts, D, epss=(0.01, 0.02, 0.05, 0.1, 0.2)):
    ts = np.asarray(ts, float); D = np.asarray(D, float)
    ok = np.isfinite(D); ts, D = ts[ok], D[ok]
    inc = np.diff(D)
    rise = float(inc.max()) if len(inc) else 0.0
    cross = {}
    for e in epss:
        s = np.sign(D - math.log(1 / e)); s = s[s != 0]
        cross[str(e)] = int((np.diff(s) != 0).sum())
    return dict(n=len(ts), t_range=[float(ts[0]), float(ts[-1])], largest_rise=rise,
                rel_largest_rise=float(rise / max(D.max(), 1e-300)), crossings=cross)


def mono_stored():
    """every closure curve stored with the outputs (textbook, two objects, toggle switch, regulator)"""
    res = {}
    for p in sorted(glob.glob(outputs('criterion', 'textbook', 'curves_*.npz'))):
        d = load_tree(p); name = os.path.basename(p)[7:-4]
        for prop in ('P1', 'P2'):
            ts, L = d['cl::%s::ts' % prop], d['cl::%s::L' % prop]
            res['textbook %s %s' % (name, prop)] = mono(ts, -np.log(np.maximum(L.max(0), 1e-300)))
    for p in sorted(glob.glob(outputs('criterion', 'two-objects', '*_*.npz'))):
        d = load_tree(p); name = os.path.basename(p)[:-4]
        res['two objects %s' % name] = mono(d['T_cl'], d['D_cl'])
    for reg in ('R1', 'R2'):
        d = np.load(outputs('criterion', 'toggle', 'closure_%s.npz' % reg))
        for prop in ('PA', 'PB'):
            ts, L = d[prop + '_ts'], d[prop + '_L']
            for k in range(L.shape[0] // 2):
                D = -np.log(np.maximum(np.maximum(L[2 * k], L[2 * k + 1]), 1e-300))
                res['toggle %s label-pair %d %s' % (reg, k, prop)] = mono(ts, D)
    for p in sorted(glob.glob(outputs('self-record', 'regulator', 'run', '*.crit.json'))):
        d = json.load(open(p)); name = os.path.basename(p)[:-10]
        if 'tau_curve' in d:
            res['regulator %s' % name] = mono(d['tau_curve']['ts'], d['tau_curve']['D'], (0.01, 0.05, 0.1))
    return res


def mono_holders(log=print):
    """the holder cases' closure curves on 400 spans, under the stable numerics of the reported values"""
    from .dense import stable as S, criterion as C
    res = {}
    with S.stable_numerics():
        for name, mk in S.CASES:
            if name == 'fixed trap': continue
            C._CACHE.clear(); B = mk()
            thi = C.tau_hi(B, 0.01)
            ts = np.geomspace(0.01, max(thi, 10) * 40, 400)
            res['holder %s' % name] = mono(ts, [C.Dval(B, 'cl', t) for t in ts])
            log('  holder %s' % name)
    return res


def mono_rows(log=print):
    """the designed cases' closure curves on 500 spans"""
    from .dense import rows as R, criterion as C
    res = {}
    for src, case, region, truth in R.ROWS:
        B = C.build(src, case, region)
        ts = np.geomspace(1e-3, 1e5, 500)
        D = [R.closure(B['spQ'], B['starts'], B['lab'], t) for t in ts]
        res['row %s %s {%s}%s' % (src, case, region, '' if not B['rev'] else ' (reversible Q_r)')] = mono(ts, D)
    log('  designed rows')
    return res


# ---------------- (c) designed-case ratio
def designed(log=print):
    from .dense import rows as R, criterion as C
    import scipy.linalg as la
    out = []
    for src, case, region, truth in R.ROWS:
        B = C.build(src, case, region)
        q = C.qsd_check(B)
        t0 = q['t_mix'] if q['t_mix'] > 0 else q['t_min']
        tex = min(1 / np.sort(-la.eigvals(B['Q'][np.ix_(B['lab'] == a, B['lab'] == a)]).real)[0] for a in (0, 1))
        thi = C.tau_hi(B, 0.05)
        f = lambda e: C.tau_hi(B, e) - t0
        lo, hi = 1e-6, 0.499
        if f(hi) < 0: emin = None
        elif f(lo) >= 0: emin = lo
        else:
            for _ in range(60):
                m = math.sqrt(lo * hi)
                if f(m) >= 0: hi = m
                else: lo = m
            emin = hi
        out.append(dict(row='%s %s {%s}' % (src, case, region), t0=t0, t_exit=tex, tau_hi_05=thi,
                        ratio=thi / (tex * math.log(1 / (1 - 0.05))), eps_star=q['eps_star'], eps_min_band=emin,
                        emin_over_epsstar=(emin / q['eps_star']) if emin and q['eps_star'] > 0 else None))
    log('  designed ratios')
    rr = [o['ratio'] for o in out]
    cmp = [o['emin_over_epsstar'] for o in out if o['eps_star'] > 1e-2 and o['emin_over_epsstar']]
    return dict(rows=out, ratio_range=[min(rr), max(rr)],
                emin_over_epsstar_range_where_epsstar_gt_1e_2=[min(cmp), max(cmp)] if cmp else None)


def tables(recompute=False, log=print):
    res = dict(floor={k: f() for k, f in FLOOR}, monotone=mono_stored())
    if recompute:
        res['monotone'].update(mono_holders(log)); res['monotone'].update(mono_rows(log))
        res['designed'] = designed(log)
    return res


def stored():
    return json.load(open(outputs('criterion', 'numerics', 'stored_tables.json')))


if __name__ == '__main__':
    r = tables('--recompute' in sys.argv)
    os.makedirs(run_dir('numerics'), exist_ok=True); p = os.path.join(run_dir('numerics'), 'tables.json')
    json.dump(r, open(p, 'w'), indent=1, default=float)
    for fam, f in r['floor'].items():
        print('floor %-12s admitted %3d  lost at ln 4: %d  lost at ln 10: %d' % (fam, f['n_admitted'], len(f['lost_ln4']), len(f['lost_ln10'])))
    bad = [k for k, v in r['monotone'].items() if v['rel_largest_rise'] > 1e-6 or any(c > 1 for c in v['crossings'].values())]
    print('closure curves', len(r['monotone']), 'with a rise above 1e-6 relative or a repeated crossing:', len(bad))
    print('wrote', p)
