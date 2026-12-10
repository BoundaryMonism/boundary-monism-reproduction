"""The ferromagnetic grain under the criterion (criterion paper, Section 8.3 and Appendix C.6).

    python -m bmcrit.grain.grain arm NAME         one arm and its analytic checks (names: ARMS); writes
                                                  RUN_DIR/analytic_arm_NAME.json and RUN_DIR/arm_NAME.json
    python -m bmcrit.grain.grain stage STAGE      every unfinished arm of a stage, serially (1: N <= 8 and controls;
                                                  2: N = 10 grains; 3: N = 10 proper subsets)
    python -m bmcrit.grain.grain analytic [STAGE] recompute the analytic checks from scratch

RUN_DIR is runs/grain in the repository (BMCRIT_RUN_DIR overrides). The stored outputs of the reported run are in
outputs/criterion/grain/. Outputs are stamped with the engine's, this file's and analytic_cw.py's hashes."""
import os, sys, math, json, time, hashlib, itertools
import numpy as np
from ..spins import engine as E
from . import analytic_cw as A
from ..paths import run_dir

OUT = run_dir('grain')


def write_json_atomic(obj, path):
    """Write JSON to a temporary file in the same folder, then rename it into place (atomic on POSIX)."""
    tmp = path + '.tmp.%d' % os.getpid()
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def stamp():
    p = E.provenance()
    p['driver_sha256'] = sha(__file__)
    p['analytic_sha256'] = sha(A.__file__)
    return p


# ---------------------------------------------------------------- chains
def glauber(dE, beta):
    x = beta * dE
    return 1.0 / (1.0 + math.exp(x)) if x < 700 else 0.0


def grain_chain(N, J, T=1.0, pattern=None, name=None):
    """N spins s1..sN (value 1 = up, sigma = 2v - 1), all-to-all. Energy E = -(J / 2N) (sum_i xi_i sigma_i)^2 with
    xi = pattern (default all +1: the Curie-Weiss ferromagnet; a balanced +-1 pattern gives the Mattis surrogate,
    the same couplings with their signs scrambled, J_ij = J xi_i xi_j / N). Glauber single-spin flips: spin i flips at
    1 / (1 + exp(beta dE_i)), dE_i = (2J/N)(xi_i sigma_i m_xi - 1), m_xi = sum_j xi_j sigma_j. The heat bath is a
    fixed condition (R29) and is not an atom. Reversible with the Boltzmann law."""
    xi = [1] * N if pattern is None else list(pattern)
    atoms = ['s%d' % (i + 1) for i in range(N)]
    beta = 1.0 / T

    def mv(d):
        sg = [2 * d[a] - 1 for a in atoms]
        mx = sum(x * s for x, s in zip(xi, sg))
        out = []
        for i, a in enumerate(atoms):
            dE = (2.0 * J / N) * (xi[i] * sg[i] * mx - 1)
            nd = dict(d); nd[a] = 1 - d[a]; out.append((nd, glauber(dE, beta)))
        return out
    nm = name or ('G_N%d_J%g' % (N, J))
    return E.make_chain(nm, atoms, {a: 2 for a in atoms}, mv, dict(N=N, J=J, T=T, pattern=xi, dynamics='Glauber'))


def sign_label(atoms):
    """Sign of the magnetization of `atoms`: 0 for sum > 0, 1 for sum < 0, -1 (tie) for sum = 0."""
    def fn(d):
        m = sum(2 * d[a] - 1 for a in atoms)
        return 0 if m > 0 else (1 if m < 0 else -1)
    return fn


def parts_of(ch):
    """Each spin one atom and one part ."""
    return {a: [a] for a in ch['atoms']}


# ---------------------------------------------------------------- symmetric evaluation
class SymRegionEval(E.RegionEval):
    """The engine's RegionEval with its enumerations restricted to one representative per symmetry class, for chains
    invariant under every permutation of the spins (the Curie-Weiss grain) and labels that read the magnetization of
    a support set inside the region. Under such a permutation Q, pi, the label, the starts and c_S are invariant, so
    (i) every frozen set F of environment spins of one size gives the same F-law, frozen-only law, TV_F and parent
    count, and (ii) every split of the region with the same numbers (a, b) of support and non-support spins on one
    side gives the same cut law up to relabeling, hence the same closure exponents. Representatives: F = the first f
    environment spins (f = 0..|E|); splits by (a, b) modulo exchanging the sides. Every other line is the engine's
    RegionEval.__init__ verbatim; _eval, evaluate and summary are inherited unchanged. The test
    tests/test_grain.py::test_symmetric_reduction_matches_full_engine checks equality with the full enumeration.

    The core: a magnetization label reads every spin of its support, each spin is its own part, so the core spans
    several parts. The cut law's splits are then every bipartition of the region along parts ; the engine's
    `core` argument only names side S1."""

    def __init__(self, chain, lab, parts, region_parts, support):
        self.chain = chain; self.parts = parts; self.region_parts = tuple(region_parts); self.core = region_parts[0]
        atoms = [a for p in region_parts for a in parts[p]]
        self.atoms = [a for a in chain['atoms'] if a in atoms]
        cs = dict(Q=chain['Q'], N=chain['N'], pi=chain['pi'], lab=lab, atoms=chain['atoms'], sizes=chain['sizes'],
                  c=chain['c'])
        B = E.tb.build_region(cs, self.atoms)
        if B['Env']:
            pir = B['pir']
            if not (np.isfinite(pir).all() and np.abs(pir @ B['Qr']).max() < 1e-10 * np.abs(B['Qr']).max()):
                B['pir'] = E.C.stat_limit(B['Qr'], chain['pi'])
        self.B = B
        q = E.C.qsd_check(B); self.qsd = q
        self.t0 = q['t_mix'] if q['t_mix'] > 0 else q['t_min']
        self.win = E.tb.window(B)
        self.Pe, self.mass_r = E.C.R.Pe(B, B['pir'])
        self.mass_pi = float(min(chain['pi'][lab == a].sum() for a in (0, 1)))
        Env = B['Env']
        self.Fsets = [tuple(Env[:f]) for f in range(len(Env) + 1)]               # representatives
        self.TV = {F: E.C.tv_gate(B, F) for F in self.Fsets}
        sup = set(support)
        Ain = [p for p in self.region_parts if parts[p][0] in sup]
        Rout = [p for p in self.region_parts if parts[p][0] not in sup]
        self.splits = []; seen = set()
        for a in range(len(Ain) + 1):
            for b in range(len(Rout) + 1):
                if a + b == 0 or a + b == len(self.region_parts): continue
                key = min((a, b), (len(Ain) - a, len(Rout) - b))
                if key in seen: continue
                seen.add(key)
                S1p = tuple(Ain[:key[0]] + Rout[:key[1]])
                S2p = tuple(p for p in self.region_parts if p not in S1p)
                self.splits.append((S1p, S2p))
        lw = {'cl': E.tb.full_blocks(chain['Q'], B)}
        lw['r'] = E.tb.full_blocks(B['Qr'], B) if Env else lw['cl']
        for F in self.Fsets:
            lw[('F', F)] = E.tb.flaw_blocks(B, F) if Env else lw['cl']
            if 0 < len(F) < len(Env):
                lw[('frz', F)] = E.tb.full_blocks(E.C.frozen_only(B, F), B)
        self.cutmax = {}
        for S1p, S2p in self.splits:
            S1 = [a for p in S1p for a in parts[p]]; S2 = [a for p in S2p for a in parts[p]]
            Qc = E.cut_law(chain, S1, S2)
            self.cutmax[(S1p, S2p)] = float(np.abs(Qc - chain['Q']).max() / np.abs(chain['Q']).max())
            lw[('cut', S1p, S2p)] = E.tb.full_blocks(Qc, B)
        self.laws = {k: E.curves_of(v) for k, v in lw.items()}


# ---------------------------------------------------------------- batched propagation of Q for several labels
def _key(blocks):
    """The engine's curves_of cache key (crit_engine.curves_of), recomputed."""
    h = hashlib.sha1()
    for G, sts, nas in blocks:
        h.update(np.ascontiguousarray(G).tobytes())
        for v in list(sts) + list(nas): h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def label_blocks(chain, lab):
    pi = chain['pi']
    piA = [pi[lab == a].sum() for a in (0, 1)]
    B = dict(lab=lab, starts=[np.where(lab == a, pi, 0) / piA[a] for a in (0, 1)])
    return E.tb.full_blocks(chain['Q'], B)


def prefill(chain, labs):
    """Propagate Q once for every label in `labs` (both propagators, the engine's grids) and put each label's curves
    in the engine's cache under the key curves_of would compute. The propagation is tb.grid_leaks unchanged; only
    the start/label pairs of several labels ride on one pass. Returns the keys."""
    blks = [label_blocks(chain, lab) for lab in labs]
    keys = [_key(b) for b in blks]
    todo = [i for i, k in enumerate(keys) if k not in E._CURVES]
    if not todo: return keys
    G = chain['Q']
    sts = [s for i in todo for s in blks[i][0][1]]; nas = [v for i in todo for v in blks[i][0][2]]
    ts1, L1 = E.tb.grid_leaks([(G, sts, nas)], 'pade', 32, E.TMIN)
    ts2, L2 = E.tb.grid_leaks([(G, sts, nas)], 'unif', 24, E.TMIN * 2 ** (1 / 48))
    for j, i in enumerate(todo):
        sl = slice(2 * j, 2 * j + 2)
        E._CURVES[keys[i]] = dict(P1=E.Curve(ts1, L1[sl]), P2=E.Curve(ts2, L2[sl]))
    return keys


# ---------------------------------------------------------------- diagnostics
def product_cut_law(chain):
    """Reported diagnostic (not a clause): every spin's flips averaged over the pi-marginal of all the others
    (the cut law's averaging applied to the finest split), so the spins are independent. Spin i's averaged rate is read from
    the engine's cut_law with S1 = {i}, S2 = the rest."""
    N = chain['N']; Q = chain['Q']; atoms = chain['atoms']
    Qp = np.zeros_like(Q)
    states = chain['states']; pos = {s: k for k, s in enumerate(states)}
    for i, a in enumerate(atoms):
        Qc = E.cut_law(chain, [a], [b for b in atoms if b != a])
        for x, s in enumerate(states):
            y = list(s); y[i] = 1 - y[i]; Qp[x, pos[tuple(y)]] = Qc[x, pos[tuple(y)]]
    np.fill_diagonal(Qp, -Qp.sum(1))
    return Qp


def per_split_delta(ev, eps):
    """delta per split on the band (P1), for the report: {split name: [min, max]}."""
    r = ev._eval(eps, 'P1')
    if not r.get('band'): return None
    thi = r['tau_hi']; g0 = np.array(E.C.span_grid(thi, ev.t0, eps)); band = g0[g0 >= r['band'][0]]
    Dcl = ev.cv('cl', 'P1').D(band)
    out = {}
    for s in ev.splits:
        d = Dcl - ev.cv(('cut',) + s, 'P1').D(band)
        out['%d|%d' % (len(s[0]), len(s[1])) + ('' if len(ev.splits) <= 6 else ':' + '+'.join(s[0]))] = [
            float(d.min()), float(d.max())]
    return out


# ---------------------------------------------------------------- arms
NS = [2, 4, 6, 8, 10]
JS = [0.1, 0.5, 1.0, 1.5, 2.0, 3.0]
SUBSET_N10 = {1.5: [1, 5, 9], 3.0: [1, 5, 9]}


def balanced_pattern(N):
    return [1] * (N // 2) + [-1] * (N // 2)


def arm_spec(name):
    """Arm names: G_N<N>_J<J> (Curie-Weiss grain), U_N<N> (surrogate: J = 0), X_N<N> (surrogate: Mattis pattern at
    J = 3, N <= 8)."""
    kind, rest = name.split('_', 1)
    N = int(rest.split('_')[0][1:])
    if kind == 'G':
        J = float(rest.split('_J')[1])
        subs = list(range(1, N)) if N <= 8 else SUBSET_N10.get(J, [])
        return dict(kind='G', N=N, J=J, build=lambda: grain_chain(N, J, name=name), subsets=subs,
                    z1=(N <= 8), sym=True)
    if kind == 'U':
        return dict(kind='U', N=N, J=0.0, build=lambda: grain_chain(N, 0.0, name=name), subsets=[], z1=False, sym=True)
    if kind == 'X':
        return dict(kind='X', N=N, J=3.0, build=lambda: grain_chain(N, 3.0, pattern=balanced_pattern(N), name=name),
                    subsets=[], z1=False, sym=False)
    raise KeyError(name)


def stage_arms(stage):
    if stage == '1':
        return (['G_N%d_J%g' % (N, J) for N in NS if N <= 8 for J in JS] + ['U_N%d' % N for N in NS if N <= 8] +
                ['X_N%d' % N for N in NS if N <= 8])
    if stage == '2':
        return ['G_N10_J%g' % J for J in JS] + ['U_N10']
    if stage == '3':
        # one arm per (J, k), so the costliest items run in parallel
        return ['G_N10_J%g:sub%d' % (J, k) for J in SUBSET_N10 for k in SUBSET_N10[J]]
    raise KeyError(stage)


ARMS = stage_arms('1') + stage_arms('2') + stage_arms('3')


def eval_region(ev, label, region):
    """Grid verdicts (P1 with decidedness) and the 160-point scan."""
    grid = {}
    for eps in E.GRID:
        v = ev.evaluate(eps)
        if not math.isfinite(v['tau_hi']): v['flag'] = 'tau_hi beyond the propagation grid'
        grid[str(eps)] = v
    scan = []
    for eps in E.SCAN:
        v = ev.evaluate(eps); scan.append([eps, bool(v['admitted']), v['why'], bool(v['decided'])])
    adm = [e for e, a, _, _ in scan if a]
    return dict(label=label, region='+'.join(region), summary=ev.summary(), grid=grid, scan=scan,
                eps_min_scan=(min(adm) if adm else None), eps_max_scan=(max(adm) if adm else None))


def run_arm(name):
    t_start = time.time()
    sub_only = ':sub' in name
    base = name.split(':')[0]
    spec = arm_spec(base)
    if sub_only and name.split(':sub')[1]:
        spec['subsets'] = [int(name.split(':sub')[1])]
    ch = spec['build']()
    parts = parts_of(ch); atoms = ch['atoms']; N = spec['N']
    res = dict(arm=name, params=ch['params'], n_states=ch['N'], provenance=stamp(), items={})
    labM = E.label_array(ch, sign_label(atoms))
    do_subs = sub_only or N <= 8
    sub_labs = {k: E.label_array(ch, sign_label(atoms[:k])) for k in spec['subsets']} if do_subs else {}
    lab_z1 = E.label_array(ch, sign_label(atoms[:1])) if (spec['z1'] and not sub_only) else None
    t = time.time()
    if spec['sym']:
        prefill(ch, ([] if sub_only else [labM]) + list(sub_labs.values()) +
                ([lab_z1] if lab_z1 is not None else []))
    res['sec_prefill'] = time.time() - t
    if not sub_only:
        t = time.time()
        if spec['sym']:
            ev = SymRegionEval(ch, labM, parts, tuple(atoms), atoms)
        else:
            ev = E.RegionEval(ch, labM, parts, tuple(atoms), atoms[0])
        it = eval_region(ev, 'M', atoms)
        it['delta_per_split'] = {str(e): per_split_delta(ev, e) for e in E.GRID}
        it['n_splits'] = len(ev.splits)
        if spec['kind'] == 'G':
            # reported diagnostic: the full product cut (every spin independent)
            Qp = product_cut_law(ch)
            cp = E.curves_of(E.tb.full_blocks(Qp, ev.B))
            diag = {}
            for eps in E.GRID:
                r = ev._eval(eps, 'P1')
                if not r.get('band'): diag[str(eps)] = None; continue
                g0 = np.array(E.C.span_grid(r['tau_hi'], ev.t0, eps)); band = g0[g0 >= r['band'][0]]
                d = ev.cv('cl', 'P1').D(band) - cp['P1'].D(band)
                diag[str(eps)] = [float(d.min()), float(d.max())]
            it['delta_full_product_cut'] = diag
            it['product_cut_tau_hi'] = {str(e): cp['P1'].tau_hi(e) for e in E.GRID}
        it['sec'] = time.time() - t
        res['items']['grain|M'] = it
        print(name, 'grain M', {e: (v['why'], v['decided']) for e, v in it['grid'].items()},
              'D_k %.4f' % it['summary']['window']['D_k'], 'eps_min %s' % it['eps_min_scan'], 'sec %.1f' % it['sec'],
              flush=True)
        if lab_z1 is not None:
            t = time.time()
            evz = SymRegionEval(ch, lab_z1, parts, tuple(atoms), atoms[:1])
            itz = eval_region(evz, 'z1', atoms); itz['sec'] = time.time() - t
            res['items']['grain|z1'] = itz
            print(name, 'grain z1', {e: v['why'] for e, v in itz['grid'].items()}, 'sec %.1f' % itz['sec'], flush=True)
    if do_subs:
        for k, lab in sub_labs.items():
            t = time.time()
            reg = tuple(atoms[:k])
            evk = SymRegionEval(ch, lab, parts, reg, reg)
            itk = eval_region(evk, 'm%d' % k, reg); itk['sec'] = time.time() - t
            res['items']['sub%d|m%d' % (k, k)] = itk
            print(name, 'subset k=%d' % k, {e: (v['why'], v['decided']) for e, v in itk['grid'].items()},
                  'sec %.1f' % itk['sec'], flush=True)
    res['sec'] = time.time() - t_start
    od = OUT
    print(name, 'done sec %.1f' % res['sec'], flush=True)
    res['_outdir'] = od
    return res      # the curves stay cached so the analytic checks of this arm reuse them; callers clear the cache


# ---------------------------------------------------------------- analytic baseline (lumped chains vs the engine)
SPANS = np.geomspace(0.01, 1000.0, 12)


def lndiff(curve, lk):
    """Largest |ln leak (engine) - ln leak (lumped)| over SPANS where the lumped leak exceeds 1e-9 (below that the
    lumped value 1 - sum(...) loses relative precision)."""
    ts = [t for t in SPANS if lk(t) > 1e-9]
    return float(np.abs(curve.D(np.array(ts)) + np.log([lk(t) for t in ts])).max()), len(ts)


def analytic_arm(name, checks):
    base = name.split(':')[0]
    spec = arm_spec(base)
    if spec['kind'] == 'X': return
    ch = spec['build'](); atoms = ch['atoms']; N, J = spec['N'], spec['J']
    parts = parts_of(ch)

    def chk(nm, got, want, rel=None, abs_=None):
        if abs_ is not None: ok = abs(got - want) <= abs_
        else: ok = abs(got - want) <= rel * max(abs(want), 1e-300)
        checks.append(dict(name='%s %s' % (name, nm), got=float(got), want=float(want), rel_tol=rel, abs_tol=abs_,
                           ok=bool(ok)))
    q = A.quantities(N, J)
    labM = E.label_array(ch, sign_label(atoms))
    chk('pi(tie)', ch['pi'][labM == -1].sum(), q['pi_tie'], abs_=1e-12)
    chk('pi(A+)', ch['pi'][labM == 0].sum(), q['pi_plus'], abs_=1e-12)
    if ':sub' in name:
        ks = [int(name.split(':sub')[1])] if name.split(':sub')[1] else SUBSET_N10.get(J, [])
    else:
        prefill(ch, [labM])
        ev = SymRegionEval(ch, labM, parts, tuple(atoms), atoms)
        chk('t_L (window) = lumped 1/lambda_1', ev.win['t_L'], q['t_L'], rel=1e-9)
        checks.append(dict(name='%s D_k <= lumped bound' % name, got=ev.win['D_k'], want=q['Dk_lump'],
                           ok=bool(ev.win['D_k'] <= q['Dk_lump'] + 1e-9)))
        if N == 2:
            cf = A.pair_closed_form(J)
            chk('N=2 D_k = beta J', ev.win['D_k'], cf['D_k'], rel=1e-9)
            chk('N=2 t0 = 1/2', ev.t0, cf['t0'], rel=1e-9)
        for P in ('P1', 'P2'):
            cv = ev.cv('cl', P)
            for e in E.GRID:
                chk('tau_hi M %g %s' % (e, P), cv.tau_hi(e), q['tau_hi'][e], rel=1e-5)
            d, n = lndiff(cv, q['_leak'])
            chk('ln leak M at %d spans %s' % (n, P), d, 0.0, abs_=1e-6)
            for (S1p, S2p) in ev.splits:
                a = len(S1p)
                tb = A.two_block(N, J, a)
                lk = tb['leak'](tb['Qcut'], 'M')
                d, n = lndiff(ev.cv(('cut', S1p, S2p), P), lk)
                chk('ln leak M under cut %d|%d at %d spans %s' % (a, N - a, n, P), d, 0.0, abs_=1e-6)
        ks = list(range(1, N)) if N <= 8 else []
    # subset labels: Q's leak of m_k against the two-block lumped chain (support = block 1)
    if ks:
        labs = {k: E.label_array(ch, sign_label(atoms[:k])) for k in ks}
        keys = prefill(ch, list(labs.values()))
        for (k, lab), key in zip(labs.items(), keys):
            tb = A.two_block(N, J, k)
            lk = tb['leak'](tb['Q'], 'm1')
            for P in ('P1', 'P2'):
                d, n = lndiff(E._CURVES[key][P], lk)
                chk('ln leak m%d at %d spans %s' % (k, n, P), d, 0.0, abs_=1e-6)


def analytic(names):
    t = time.time(); checks = []
    for n in names:
        analytic_arm(n, checks); E._CURVES.clear()
        print('analytic', n, 'ok' if all(c['ok'] for c in checks) else 'FAIL', flush=True)
    return dict(provenance=stamp(), checks=checks, all_ok=all(c['ok'] for c in checks), sec=time.time() - t)


def run_and_check(name):
    """One arm, then its analytic checks on the curves it cached. The checks file is written first and the
    arm file last, both atomically, so an existing out/arm_<ARM>.json means the arm and its checks are complete."""
    res = run_arm(name); od = res.pop('_outdir')
    checks = []; t = time.time(); analytic_arm(name, checks); E._CURVES.clear()
    a = dict(arm=name, provenance=stamp(), checks=checks, all_ok=all(c['ok'] for c in checks), sec=time.time() - t)
    tag = name.replace(':', '_')
    os.makedirs(od, exist_ok=True)
    write_json_atomic(E.jsonable(a), os.path.join(od, 'analytic_arm_%s.json' % tag))
    write_json_atomic(E.jsonable(res), os.path.join(od, 'arm_%s.json' % tag))
    print('analytic', name, 'all_ok', a['all_ok'], flush=True)
    return a


def stage_analytic(stage):
    """Gather the stage's per-arm analytic files into out/analytic_<stage>.json (raises if an arm is missing)."""
    checks = []; missing = []
    for n in stage_arms(stage):
        p = os.path.join(OUT, 'analytic_arm_%s.json' % n.replace(':', '_'))
        if not os.path.exists(p): missing.append(n); continue
        checks += json.load(open(p))['checks']
    a = dict(provenance=stamp(), stage=stage, checks=checks, missing=missing,
             all_ok=(not missing) and all(c['ok'] for c in checks))
    write_json_atomic(a, os.path.join(OUT, 'analytic_%s.json' % stage))
    return a


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'arm':
        run_and_check(sys.argv[2])
    elif cmd == 'analytic':
        # recompute the analytic checks from scratch (re-propagates; for audit)
        names = stage_arms(sys.argv[2]) if len(sys.argv) > 2 else ARMS
        a = analytic(names); os.makedirs(OUT, exist_ok=True)
        tag = sys.argv[2] if len(sys.argv) > 2 else 'all'
        write_json_atomic(E.jsonable(a), os.path.join(OUT, 'analytic_recomputed_%s.json' % tag))
        print('analytic all_ok', a['all_ok'], 'sec %.1f' % a['sec'])
    elif cmd == 'stage':
        for n in stage_arms(sys.argv[2]):
            if not os.path.exists(os.path.join(OUT, 'arm_%s.json' % n.replace(':', '_'))): run_and_check(n)
        print('analytic stage', sys.argv[2], 'all_ok', stage_analytic(sys.argv[2])['all_ok'], flush=True)

