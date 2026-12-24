"""The second engine on the holder and designed cases.

    python -m bmcrit.second.run holders OUT.jsonl       # 13 cases at five tolerances
    python -m bmcrit.second.run designed OUT.jsonl      # the 16 designed rows, at eps = 0.05 (about 15 minutes)
"""
import json, sys, time
import numpy as np
from . import cases, engine as J

EPS = (0.01, 0.02, 0.05, 0.1, 0.2)
KEEP = ('parents', 'tau_hi', 'tau_hi_m1', 't_mix', 't0', 'TV0', 'P_e', 'minpir', 'band', 'placement', 'F', 'named', 'tied_with_best',
        'Delta_law_range', 'own_return', 'eta_units', 'env_held', 'delta_range', 'interaction', 'admitted', 'reason')


def verdict(o):
    """the first clause that excludes, in the package's words; own return is read before the band"""
    if o.get('own_return') is False: return 'own return'
    if o.get('band') is None: return o['reason']
    if o['env_held']: return 'environment-held'
    if o.get('interaction') is False: return 'interaction'
    return 'admitted'


def holder(name, eps):
    f, S = next((f, S) for n, f, S in cases.CASES if n == name)
    ch = f(); mass = min(ch.pi[ch.label == a].sum() for a in (0, 1)); r = dict(case=name, eps=eps, minpi=float(mass))
    if mass <= eps: return dict(r, verdict='degenerate')
    reg = J.Region(ch, S); o = J.evaluate(reg, eps, methods=('pade', 'mpeig'), splits=[[0]] if len(S) > 1 else None)
    r.update({k: o.get(k) for k in KEEP}); r['verdict'] = verdict(o)
    G, st, ou = reg.QF([]); t = [o['tau_hi']]
    r['field_removal_top'] = float(J.Dfrom(J.leaks(ch.Q, reg.mu, reg.out, t, 'pade'))[0] - J.Dfrom(J.leaks(G, st, ou, t, 'pade'))[0])
    return _plain(r)


def designed(case, region, eps):
    ch, S = cases.designed(case, region); o = J.evaluate(J.Region(ch, S), eps, methods=('pade', 'eig'))
    r = dict(case=case, region=region, eps=eps); r.update({k: o.get(k) for k in KEEP}); r['verdict'] = verdict(o)
    return _plain(r)


def _plain(r): return json.loads(json.dumps(r, default=lambda x: x.item() if hasattr(x, 'item') else list(x)))


if __name__ == '__main__':
    from ..dense import rows
    with open(sys.argv[2], 'w') as out:
        for it in ([(n, e) for n, _, _ in cases.CASES for e in EPS] if sys.argv[1] == 'holders' else [(c, g) for _, c, g, _ in rows.ROWS]):
            t = time.time(); r = holder(*it) if sys.argv[1] == 'holders' else designed(*it, 0.05)
            out.write(json.dumps(r) + '\n'); out.flush(); print(it, r['verdict'], '%.1f s' % (time.time() - t), flush=True)
