"""The disjointness constructions under the criterion (criterion paper, Section 8.6 and Appendix C.7).

    python -m bmcrit.disjoint.run arm ARM [--sweep]   one arm (VD_2.2, VD_30, VD_200, UE_0.5, UE_0.01, UE_0.0005)
    python -m bmcrit.disjoint.run baselines           the analytic baseline and the coupled surrogate

UE_r: a ferromagnetic triangle beside a bit flipping at r that reads nothing; VD_rho: three free spins. The primary
declaration makes each unrelated unit its own part; --sweep tries every other declaration of parts. Outputs go to
RUN_DIR/<name>.json (runs/disjoint in the repository); the reported run's outputs are in
outputs/criterion/disjointness/."""
import os, sys, math, json, time, itertools
import numpy as np
from ..spins import engine as E
from ..paths import run_dir

OUT = run_dir('disjoint')


# ---------------------------------------------------------------- constructions
def vd(rho, k_slow=0.5):
    """Free spins u1 (k_slow), u2, u3 (rho k_slow), flip rate each way, no interaction."""
    rates = dict(u1=k_slow, u2=rho * k_slow, u3=rho * k_slow)

    def mv(d):
        out = []
        for a, k in rates.items():
            nd = dict(d); nd[a] = 1 - d[a]; out.append((nd, k))
        return out
    return E.make_chain('VD_%g' % rho, ['u1', 'u2', 'u3'], dict(u1=2, u2=2, u3=2), mv, dict(rho=rho, k_slow=k_slow))


def ue(r_E, J=1.0, T_lo=0.6, T_hi=0.6):
    """Ferromagnetic triangle u1 u2 u3 (J), Glauber attempt rate 1 at T = T_lo (E = 0) or T_hi
    (E = 1); E flips at r_E each way and reads nothing. With T_lo = T_hi, E does not touch U."""
    U = ['u1', 'u2', 'u3']

    def mv(d):
        out = []; T = T_lo if d['E'] == 0 else T_hi
        for i in U:
            si = 2 * d[i] - 1; h = sum(J * (2 * d[j] - 1) for j in U if j != i)
            nd = dict(d); nd[i] = 1 - d[i]; out.append((nd, 1.0 / (1.0 + math.exp(2.0 * si * h / T))))
        nd = dict(d); nd['E'] = 1 - d['E']; out.append((nd, r_E))
        return out
    return E.make_chain('UE_%g' % r_E, U + ['E'], dict(u1=2, u2=2, u3=2, E=2), mv,
                        dict(r_E=r_E, J=J, T_lo=T_lo, T_hi=T_hi))


def vd_coupled(rho=200.0, k_slow=0.5, Jc=0.5):
    """Surrogate: VD with a Glauber bond Jc between u1 and u2 (attempt 2k_i, so Jc = 0 is VD exactly)."""
    k = dict(u1=k_slow, u2=rho * k_slow, u3=rho * k_slow)

    def mv(d):
        s = {a: 2 * d[a] - 1 for a in k}; h = dict(u1=Jc * s['u2'], u2=Jc * s['u1'], u3=0.0)
        out = []
        for a in k:
            nd = dict(d); nd[a] = 1 - d[a]; out.append((nd, 2 * k[a] / (1 + math.exp(2 * s[a] * h[a]))))
        return out
    return E.make_chain('VDc', ['u1', 'u2', 'u3'], dict(u1=2, u2=2, u3=2), mv, dict(rho=rho, k_slow=k_slow, Jc=Jc))


ARMS = {'VD_2.2': lambda: vd(2.2), 'VD_30': lambda: vd(30.0), 'VD_200': lambda: vd(200.0),
        'UE_0.5': lambda: ue(0.5), 'UE_0.01': lambda: ue(0.01), 'UE_0.0005': lambda: ue(0.0005)}
SMOKE = {'VD_5 (unscored)': lambda: vd(5.0), 'UE_0.1_T0.7 (unscored)': lambda: ue(0.1, T_lo=0.7, T_hi=0.7)}


def primary_declaration(ch):
    if ch['name'].startswith('VD'):
        return {'u1': ['u1'], 'u2': ['u2'], 'u3': ['u3']}
    return {'U': ['u1', 'u2', 'u3'], 'E': ['E']}


def set_partitions(xs):
    if not xs:
        yield []; return
    first, rest = xs[0], xs[1:]
    for p in set_partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def decl_name(parts):
    return '|'.join(sorted('+'.join(v) for v in parts.values()))


def run_declaration(ch, parts, eps_list, max_core_atoms=3):
    """Every core part (up to max_core_atoms atoms; a declaration whose only part is the whole chain has a single
    region and cannot overlap), every label in the family on it, every region containing it."""
    evals = {}; summ = {}
    if len(parts) == 1:
        return dict(declaration=decl_name(parts), skipped='single part: one region, no overlap possible')
    for core, catoms in parts.items():
        if len(catoms) > max_core_atoms: continue
        for lname, fn in E.enumerate_labels(catoms):
            lab = E.label_array(ch, fn)
            ln = core + ':' + lname
            for reg in E.regions_for(list(parts), core):
                ev = E.RegionEval(ch, lab, parts, reg, core)
                evals[(ln, reg)] = ev
                summ['%s @ %s' % (ln, '+'.join(reg))] = ev.summary()
    unrel = unrelated_atoms(ch)
    atoms_of = lambda reg: [a for p in reg for a in parts[p]]
    per_eps = []
    for eps in eps_list:
        verd = {k: ev.evaluate(eps) for k, ev in evals.items()}
        sel, ov, und = E.select(verd, parts)
        row = dict(eps=eps, selected=[[l, '+'.join(r)] for l, r in sel], overlaps=ov, any_undecided=und,
                   undecided=[['%s' % l, '+'.join(r)] for (l, r), v in verd.items() if not v['decided']],
                   # E26 mechanism: an admitted region containing two parts with no rate dependence between them
                   admitted_factorised=[['%s' % l, '+'.join(r)] for (l, r), v in verd.items()
                                        if v['admitted'] and len(r) > 1 and
                                        min(evals[(l, r)].cutmax.values()) < 1e-12])
        # selected regions of two or more atoms that contain an atom whose single-atom cut
        # (atom | every other atom) leaves the law unchanged: an unrelated unit fused into a part (reported, unscored)
        row['selected_with_unrelated_atom'] = [[l, '+'.join(r)] for l, r in sel
                                               if len(atoms_of(r)) > 1 and set(atoms_of(r)) & set(unrel)]
        if eps in E.GRID:
            row['verdicts'] = {'%s @ %s' % (l, '+'.join(r)): v for (l, r), v in verd.items()}
        else:
            row['admitted'] = ['%s @ %s' % (l, '+'.join(r)) for (l, r), v in verd.items() if v['admitted']]
        per_eps.append(row)
    grid_rows = [r for r in per_eps if r['eps'] in E.GRID]
    return dict(declaration=decl_name(parts), parts=parts, n_label_regions=len(evals), unrelated_atoms=unrel,
                n_selected_with_unrelated_atom_grid={str(r['eps']): len(r['selected_with_unrelated_atom'])
                                                     for r in grid_rows},
                n_selected_with_unrelated_atom_scan_eps=sum(bool(r['selected_with_unrelated_atom']) for r in per_eps),
                regions=summ, by_eps=per_eps)


def unrelated_atoms(ch):
    """Atoms x with cut_law(atom | every other atom) equal to Q to 1e-12 relative: no rate of x depends on the
    rest and no rate of the rest depends on x."""
    out = []
    for x in ch['atoms']:
        rest = [a for a in ch['atoms'] if a != x]
        if np.abs(E.cut_law(ch, rest, [x]) - ch['Q']).max() <= 1e-12 * np.abs(ch['Q']).max():
            out.append(x)
    return out


def run_arm(name, build, sweep, tag='', write=True, eps_list=None):
    t0 = time.time()
    ch = build()
    eps_list = eps_list or sorted(set(E.GRID + E.SCAN))
    res = dict(arm=name, params=ch['params'], N=ch['N'], provenance=E.provenance(), eps_grid=E.GRID,
               eps_scan=E.SCAN)
    res['primary'] = run_declaration(ch, primary_declaration(ch), eps_list)
    res['sec_primary'] = time.time() - t0
    if sweep:
        res['sweep'] = []
        for blocks in set_partitions(list(ch['atoms'])):
            parts = {'+'.join(b): b for b in blocks}
            if parts == primary_declaration(ch) or {decl_name(parts)} == {decl_name(primary_declaration(ch))}:
                continue
            res['sweep'].append(run_declaration(ch, parts, eps_list))
    res['sec_total'] = time.time() - t0
    if write:
        od = OUT; os.makedirs(od, exist_ok=True)
        json.dump(E.jsonable(res), open(os.path.join(od, 'arm_%s%s.json' % (name.split(' ')[0], tag)), 'w'), indent=1)
    pr = res['primary']
    n_ov = sum(len(r['overlaps']) for r in pr['by_eps'])
    if sweep:
        print(name, 'sweep: decl, grid overlaps, scan-eps undecided, selected-with-unrelated (grid)', flush=True)
        for d in res['sweep']:
            if 'by_eps' not in d: continue
            print('  ', d['declaration'], sum(len(r['overlaps']) for r in d['by_eps'] if r['eps'] in E.GRID),
                  sum(len(r['overlaps']) for r in d['by_eps']), sum(r['any_undecided'] for r in d['by_eps']),
                  d['n_selected_with_unrelated_atom_grid'], flush=True)
    print(name, 'primary: label-regions', pr['n_label_regions'], 'overlaps over eps', n_ov,
          'undecided eps', sum(r['any_undecided'] for r in pr['by_eps']),
          'sec %.1f total %.1f' % (res['sec_primary'], res['sec_total']), flush=True)
    return res


# ---------------------------------------------------------------- baselines
def analytic_baseline(arms=None):
    arms = arms or ARMS
    """B-an. Closed forms that do not use the engine's propagators or eigensolvers:
    (i) factorisation: the cut law of every split of every multi-part region equals Q (so delta = 0 exactly);
    (ii) a lone free spin with flip rate k each way: leak(t) = (1 - exp(-2kt))/2, so tau_hi = -ln(1 - 2 eps)/(2k)
        and t0 = 1/(2k) (A_a one S-state, the projected chain's only relaxation time);
    (iii) VD union {u1, u2, u3} under label u1: t0 = t_mix = 1/(2 rho k_slow), D_k = ln rho."""
    out = dict(provenance=E.provenance(), checks=[])
    def chk(name, got, want, rel):
        ok = abs(got - want) <= rel * abs(want)
        out['checks'].append(dict(name=name, got=got, want=want, rel_tol=rel, ok=bool(ok)))
    for name, b in arms.items():
        ch = b(); parts = primary_declaration(ch)
        for core in parts:
            for reg in E.regions_for(list(parts), core):
                if len(reg) < 2: continue
                for r in range(len(reg) - 1):
                    for sub in itertools.combinations(reg[1:], r):
                        S1 = [a for p in (core,) + sub for a in parts[p]]
                        S2 = [a for p in reg if p not in (core,) + sub for a in parts[p]]
                        d = float(np.abs(E.cut_law(ch, S1, S2) - ch['Q']).max() / np.abs(ch['Q']).max())
                        out['checks'].append(dict(name='%s cut %s|%s - Q' % (name, '+'.join(S1), '+'.join(S2)),
                                                  got=d, want=0.0, abs_tol=1e-13, ok=bool(d <= 1e-13)))
        lone = [('u1', ch['params'].get('k_slow'))] if name.startswith('VD') else [('E', ch['params']['r_E'])]
        if name.startswith('VD'):
            lone += [('u2', ch['params']['rho'] * ch['params']['k_slow'])]
        for atom, k in lone:
            core = atom if name.startswith('VD') else 'E'
            lab = E.label_array(ch, lambda d, atom=atom: d[atom])
            ev = E.RegionEval(ch, lab, parts, (core,), core)
            chk('%s lone %s t0' % (name, atom), ev.t0, 1 / (2 * k), 1e-9)
            for eps in E.GRID:
                for P in ('P1', 'P2'):
                    chk('%s lone %s tau_hi(%g) %s' % (name, atom, eps, P), ev.cv('cl', P).tau_hi(eps),
                        -math.log(1 - 2 * eps) / (2 * k), 1e-5)
        if name.startswith('VD'):
            rho, ks = ch['params']['rho'], ch['params']['k_slow']
            lab = E.label_array(ch, lambda d: d['u1'])
            ev = E.RegionEval(ch, lab, parts, ('u1', 'u2', 'u3'), 'u1')
            chk('%s union t0' % name, ev.t0, 1 / (2 * rho * ks), 1e-9)
            chk('%s union D_k' % name, ev.win['D_k'], math.log(rho), 1e-9)
    out['all_ok'] = all(c['ok'] for c in out['checks'])
    return out


def surrogate_baseline(vdc=dict(rho=200.0, Jc=0.5), uec=dict(r_E=0.01, T_hi=0.9)):
    """B-sur. The same unions with the coupling the analytic baseline credits switched on; delta must register it.
    VDc: u1-u2 Glauber bond 0.5 at rho = 200, region {u1, u2, u3}, label u1, splits u1|u2+u3 and u1+u3|u2.
    UEc: the modulated unit (T_hi = 0.9, r_E = 0.01): region {U, E}, label sign(U), split U|E.
    delta(t) = D_cl(t) - D_cut(t) at 20 log-spaced spans on [tau_hi(0.05)/10, tau_hi(0.05)], both propagators.
    A split that cuts the bond must give max|delta| >= max(1e-3, 10 eta); a split across which the chain factorises
    (VDc: u1+u2|u3) must give max|delta| <= 1e-9."""
    out = dict(provenance=E.provenance(), cases=[])
    cases = [('VDc', vd_coupled(**vdc), {'u1': ['u1'], 'u2': ['u2'], 'u3': ['u3']}, ('u1', 'u2', 'u3'), 'u1',
              lambda d: d['u1']),
             ('UEc', ue(**uec), {'U': ['u1', 'u2', 'u3'], 'E': ['E']}, ('U', 'E'), 'U',
              lambda d: (lambda m: 0 if m > 0 else 1)(sum(2 * d[a] - 1 for a in ('u1', 'u2', 'u3'))))]
    for name, ch, parts, reg, core, fn in cases:
        ev = E.RegionEval(ch, E.label_array(ch, fn), parts, reg, core)
        thi = ev.cv('cl', 'P1').tau_hi(0.05); ts = np.geomspace(thi / 10, thi, 20)
        per = {}
        for s in ev.splits:
            d1 = ev.cv('cl', 'P1').D(ts) - ev.cv(('cut',) + s, 'P1').D(ts)
            d2 = ev.cv('cl', 'P2').D(ts) - ev.cv(('cut',) + s, 'P2').D(ts)
            per['%s|%s' % ('+'.join(s[0]), '+'.join(s[1]))] = dict(
                max_abs_delta=float(np.abs(d1).max()), delta_range=[float(d1.min()), float(d1.max())],
                eta=float(np.abs(d1 - d2).max()), cut_minus_Q=ev.cutmax[s])
        # a split that cuts the bond must register it; a split across which the chain factorises must give 0
        for v in per.values():
            v['coupled_split'] = v['cut_minus_Q'] > 1e-12
            v['ok'] = bool(v['max_abs_delta'] >= max(1e-3, 10 * v['eta']) if v['coupled_split']
                           else v['max_abs_delta'] <= 1e-9)
        ok = all(v['ok'] for v in per.values())
        out['cases'].append(dict(case=name, params=ch['params'], tau_hi_005=thi, splits=per, alive=bool(ok)))
    out['all_alive'] = all(c['alive'] for c in out['cases'])
    return out


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'arm':
        run_arm(sys.argv[2], ARMS[sys.argv[2]], '--sweep' in sys.argv)
    elif cmd == 'baselines':
        t0 = time.time()
        a = analytic_baseline(); s = surrogate_baseline()
        os.makedirs(OUT, exist_ok=True)
        json.dump(E.jsonable(dict(analytic=a, surrogate=s, sec=time.time() - t0)),
                  open(os.path.join(OUT, 'baselines.json'), 'w'), indent=1)
        print('analytic all_ok', a['all_ok'], 'surrogate all_alive', s['all_alive'], 'sec %.1f' % (time.time() - t0))
