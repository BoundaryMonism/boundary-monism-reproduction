"""Fidelity of each port: the chain at lambda = 1 against a direct simulation of the published rule in the same world
(criterion paper, Appendix E.6; self-record paper, Appendix C.2).

For one rule at one number of levels: the exact stationary law of the chain gives, per regime, the mean and standard
deviation of ln K, the mean gain and the time broken; wsim in mode 'rule' (the rule's continuous state, no levels) gives
the same four. The port passes when each difference is within its tolerance plus two standard errors in both regimes.
TOL was fixed before the comparison first ran.

    python -m bmcrit.ports.fidelity hgf 7 OUT.json      # about ten minutes
"""
import copy, json, sys, time
import numpy as np
from . import rules, rmodel, sim
from ..regulator import model as M
from .. import linalg as LA

TOL = dict(F1=0.35, F2=0.55, F3=0.05, F4=0.05, z=2.0)      # mean ln K; sd ln K; mean K (share of the range); time broken
RUNS = [('sh', 7), ('rb', 7), ('aif', 7), ('bog', 7), ('bog', 9), ('hgf', 7), ('hgf', 9)]


def design(name, levels):
    rd = copy.deepcopy(rules.RD); rd.setdefault('levels_by_rule', {})[name] = levels; return rd


def rule_side(name, levels, nrep=16, T_burn=2000.0, T_rec=60000.0):
    """the published rule simulated in the regulator's world"""
    rd = design(name, levels); P = M.params(); P['Ks'] = [float(k) for k in rules.make(name, rd=rd).Ks]
    out, _, _ = sim.Sim(P, name, mode='rule', rd=rd).replicas(nrep, T_burn, T_rec, 202000)
    return sim.summarize(out, levels)


def chain_side(name, levels):
    """the port's exact stationary law"""
    R = rules.make(name, rd=design(name, levels)); P = M.params(); P['Ks'] = [float(k) for k in R.Ks]
    gd, gx, gy = M.grids(P); Q, G, inf = rmodel.build(P, rules.kernel(R, gy)); pi, _ = LA.stationary(Q)
    return sim.chain_stats(pi, G, R.Ks, inf['lab'])


def judge(chain, rule):
    """per regime, the four differences (rule minus chain) and whether each is within tolerance"""
    spread = rules.RD['K_hi'] - rules.RD['K_lo']; out = {}
    for c in ('0', '1'):
        d = {}
        for f, key, tol in (('F1', 'mean_lnK', TOL['F1']), ('F2', 'sd_lnK', TOL['F2']), ('F3', 'mean_K', TOL['F3'] * spread),
                            ('F4', 'P_broken', TOL['F4'])):
            x = rule[c][key] - chain[c][key]
            d['d_' + key] = x; d[f] = bool(abs(x) <= tol + TOL['z'] * rule[c][key + '_se'])
        out[c] = d
    return out


def passes(j): return all(j[c][f] for c in j for f in ('F1', 'F2', 'F3', 'F4'))


def run(name, levels):
    t = time.time(); a = chain_side(name, levels); b = rule_side(name, levels); j = judge(a, b)
    return dict(rule=name, levels=levels, exact=a, sim_rule=b, fidelity=j, passes=passes(j), sec=round(time.time() - t))


if __name__ == '__main__':
    r = run(sys.argv[1], int(sys.argv[2])); json.dump(r, open(sys.argv[3], 'w'), indent=1)
    print(r['rule'], r['levels'], 'passes' if r['passes'] else 'fails')
