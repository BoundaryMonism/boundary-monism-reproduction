"""The selections read with the measured settling time in place of t0. A selection made at tolerance eps stays when the
band's top tau_hi is at least the settling time; a larger lower edge only removes spans, so no other verdict changes."""
import math

from ..repro.common import load_json

# which excess factors replace t0 = max_a t_a: the norm, the worst starting state (against its reversible baseline) or
# the restricted start (against the same baseline)
MEASURES = {'norm': ('E1',), 'worst state': ('E2_0.05', 'E2_0.01', 'E2_0.2'), 'restricted start': ('E3',)}


def stored():
    """(measures by key, the selections with their band tops)"""
    m = load_json('criterion', 'settling', 'measures.json')
    tg = load_json('criterion', 'settling', 'toggle.json')
    for key, vals in tg.items():
        m[key] = dict(values=vals, t0=max(v['ta'] for v in vals))
    return m, load_json('criterion', 'settling', 'selections.json')


def edge(measure, factors=()):
    """max over label values of t_a times the largest of 1 and the named factors"""
    return max(v['ta'] * max([1.0] + [v['E'][f] for f in factors]) if v['n'] > 1 else 0.0 for v in measure['values'])


def moved(m, sel, factors):
    """the selected regions (row, region, tolerances) that lose their band when t0 is replaced"""
    out = []
    for s in sel:
        if s['status'] != 'selected': continue
        t = edge(m[s['key']], factors)
        lost = [e for e, h in s['tau_hi'].items() if h < t]
        if lost: out.append((s['row'], s['region'], lost))
    return out


def non_reversible(measure):
    return any(v.get('defect', 0) > 1e-10 for v in measure['values'])


def norm_ratio(measure):
    """the norm's settling time over t0"""
    return edge(measure, ('E1',)) / edge(measure)
