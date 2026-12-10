"""The comparison with Markov blankets (criterion paper, Section 9 and Appendix E.5): flow-dependence partitions of
the regulator's atoms under three translations of the chain into a dependency graph, and the stationary conditional
mutual information of internal and external atoms given the blanket.

    T1  atom i depends on atom j when some half rate of i changes when only j's value changes
    T2  T1, plus mutual dependence between atoms that change together in one transition (the joint Y-Sigma move)
    T3  Y and Sigma merged into one coordinate

    python -m bmcrit.regulator.blankets ARM     (ARM in design, err_lo, oracle) -> runs/blankets/ARM.blanket.json

The stored results are outputs/criterion/regulator/region_set/ARM.blanket.json."""
import sys, os, json, math, itertools
import numpy as np

from . import crit, loop
from ..paths import run_dir

EPS = loop.EPS
CANON = ['B', 'R', 'Y', 'Sg', 'I', 'D', 'C']
ALLOWED = {'e': set('esa'), 's': set('esa'), 'a': set('sam'), 'm': set('sam')}   # Friston 2019, Eq. 1.21
SELECTED = {'design': ['B', 'R', 'Y', 'Sg'], 'err_lo': ['B', 'R', 'Y'], 'oracle': ['B', 'R', 'Y']}

ATOM = crit.PART                                    # part name -> model atom
HAND = {                                            # dependency graph read by hand from model.py (Baseline for T1)
    'design': {'B': {'D', 'R'}, 'D': {'C'}, 'R': {'Y', 'Sg', 'B'}, 'C': set(), 'Sg': {'Y', 'I', 'B', 'C'}, 'I': {'B'}, 'Y': {'B', 'C'}},
    'err_lo': {'B': {'D', 'R'}, 'D': {'C'}, 'R': {'Y', 'Sg', 'B'}, 'C': set(), 'Sg': {'I', 'B', 'C'}, 'I': {'B'}, 'Y': {'B', 'C'}},
}


def dep_T1(Q, G, lab, pi):
    """T1 (primary): atom i depends on atom j when some half rate of i (a move's rate counted toward each atom it
    changes) changes when only j's value changes: the parent relation of the criterion applied to the one-atom region {i}."""
    return {p: set(crit.Region(Q, G, lab, pi, [p]).parents()) for p in CANON}


def dep_T2(Q, G, d1):
    """T2: as T1, plus mutual dependence between atoms that change together in one transition (the joint Y-Sigma move)"""
    d = {k: set(v) for k, v in d1.items()}
    q = Q.tocoo(); off = q.row != q.col; r, c = q.row[off], q.col[off]
    ch = np.stack([G[crit.ATOMS.index(ATOM[p])][r] != G[crit.ATOMS.index(ATOM[p])][c] for p in CANON])
    joint = set()
    for i, j in itertools.combinations(range(len(CANON)), 2):
        if (ch[i] & ch[j]).any(): joint.add((CANON[i], CANON[j]))
    for a, b in joint: d[a].add(b); d[b].add(a)
    return d, sorted(joint)


def dep_T3(Q, G, lab, pi, d1):
    """T3: Y and Sigma merged into one coordinate YSg; its half rates are those of the pair (one-region {Y, Sg});
    another atom depends on YSg when it depends on Y or on Sigma."""
    d = {}
    for k, v in d1.items():
        if k in ('Y', 'Sg'): continue
        d[k] = (set(v) - {'Y', 'Sg'}) | ({'YSg'} if v & {'Y', 'Sg'} else set())
    d['YSg'] = set(crit.Region(Q, G, lab, pi, ['Y', 'Sg']).parents())
    return d


def partitions(dep):
    at = sorted(dep); out = []
    for asg in itertools.product('esam', repeat=len(at)):
        if 'm' not in asg or 'e' not in asg: continue
        r = dict(zip(at, asg))
        if all(r[j] in ALLOWED[r[i]] for i in at for j in dep[i] if j != i): out.append(r)
    return out


def model_atoms(names):
    out = []
    for n in names: out += ['Y', 'S'] if n == 'YSg' else [ATOM[n]]
    return out


def entropy(pi, G, atoms):
    if not atoms: return 0.0
    cy, ny = crit.code(G, atoms); p = np.bincount(cy, weights=pi, minlength=ny); p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def cmi(pi, G, m, e, b):
    """I(m; e | b) in nats under pi, from joint entropies of atom sets"""
    M_, E_, B_ = model_atoms(m), model_atoms(e), model_atoms(b)
    return entropy(pi, G, M_ + B_) + entropy(pi, G, E_ + B_) - entropy(pi, G, B_) - entropy(pi, G, M_ + E_ + B_)


def blanket(arm, Q, G, inf, pi, log):
    lab = inf['lab']; d1 = dep_T1(Q, G, lab, pi); d2, joint = dep_T2(Q, G, d1); d3 = dep_T3(Q, G, lab, pi, d1)
    res = dict(graphs={T: {k: sorted(v) for k, v in d.items()} for T, d in (('T1', d1), ('T2', d2), ('T3', d3))},
               joint_moves=joint)
    if arm in HAND: res['T1_matches_hand'] = bool({k: set(v) for k, v in d1.items()} == HAND[arm])
    sel = SELECTED[arm]
    for T, d in (('T1', d1), ('T2', d2), ('T3', d3)):
        sel_T = sorted(set('YSg' if (T == 'T3' and x in ('Y', 'Sg')) else x for x in sel))
        rows = []
        for p in partitions(d):
            m = sorted(k for k in p if p[k] == 'm'); e = sorted(k for k in p if p[k] == 'e')
            b = sorted(k for k in p if p[k] in 'sa')
            I = cmi(pi, G, m, e, b)
            rows.append(dict(roles=p, internal=m, blanket=b, external=e, particle=sorted(m + b), cmi=I,
                             ci={str(x): bool(I <= math.log(1 + x)) for x in EPS},
                             internal_is_selected=bool(m == sel_T), particle_is_selected=bool(sorted(m + b) == sel_T)))
        res[T] = dict(n=len(rows), selected=sel_T, partitions=rows,
                      B_roles=sorted(set(r['roles']['B'] for r in rows)),
                      any_internal_is_selected=any(r['internal_is_selected'] for r in rows),
                      any_particle_is_selected=any(r['particle_is_selected'] for r in rows),
                      n_ci={str(x): sum(r['ci'][str(x)] for r in rows) for x in EPS},
                      min_cmi=min((r['cmi'] for r in rows), default=None))
        log(arm, T, 'partitions', len(rows), 'B roles', res[T]['B_roles'], 'CI pass', res[T]['n_ci'])
    return res


def run(arm, log=print):
    """the blanket comparison for one arm of the regulator, from its chain"""
    from .. import units
    C, LA, Q, G, lab, pi, thi, eps = units.setup('regfull', arm)
    if pi is None: pi = LA.stationary(Q)[0]
    return blanket(arm, Q, G, dict(lab=lab), pi, log)


if __name__ == '__main__':
    arm = sys.argv[1]
    r = run(arm)
    os.makedirs(run_dir('blankets'), exist_ok=True)
    p = os.path.join(run_dir('blankets'), arm + '.blanket.json')
    json.dump(dict(arm=arm, blanket=r), open(p, 'w'), indent=1); print('wrote', p)
