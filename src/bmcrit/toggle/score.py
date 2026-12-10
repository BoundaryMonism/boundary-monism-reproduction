"""Scoring the toggle switch's verdicts against the expected answers set from the literature before computing:
scored labels L1, L_U, L_O in R1 and R2 at the grid eps; a T1 region is expected admitted at eps iff eps lies in its
T1 window (tau_hi(eps) >= t_f(S) and min_a pi(A_a) > eps, the eval's 'T1_window_tf'); a T2 region is expected never
admitted; a label's selection is the set of minimal admitted regions among all computed regions of that label,
expected {the answers' T1 region} where T1 admits it and empty otherwise. 160 units: 13 scored regions x 5 eps x 2
regimes + 3 selections x 5 eps x 2 regimes. Each grid entry also carries 'admitted3' and 'accepted3' (three-valued
verdicts under the accuracy rule and under ten times its eta); a selection is decided when the set of minimal
admitted regions is the same under every completion of the label's undecided admissions.

    python -m bmcrit.toggle.score EVAL_DIR [--key admitted] [--decided-key admitted3|accepted3] [--out FILE]"""
import sys, os, json, itertools, argparse
from . import chain as CH

GRID = [0.01, 0.02, 0.05, 0.1, 0.2]


def in_window(segs, e):
    return any(a <= e * (1 + 1e-12) and e <= b * (1 + 1e-12) for a, b in segs)


def load(d, R, lab, reg):
    fn = os.path.join(d, 'eval_%s_%s_%s.json' % (R, lab, '+'.join(reg)))
    return json.load(open(fn)) if os.path.exists(fn) else None


def tri_min_set(regs, adm3):
    """Minimal admitted regions under every completion of undecided admissions; returns (set or None if it depends
    on undecided ones)."""
    unk = [r for r in regs if adm3[r] == 'undecided']
    outs = set()
    for bits in itertools.product([False, True], repeat=len(unk)):
        a = {r: (adm3[r] == 'true') for r in regs}
        a.update(dict(zip(unk, bits)))
        ad = [r for r in regs if a[r]]
        outs.add(frozenset(r for r in ad if not any(set(o) < set(r) for o in ad)))
    return next(iter(outs)) if len(outs) == 1 else None


DKEYS = ('admitted3', 'accepted3')


def score(d, key='admitted', dkey='accepted3'):
    units = []
    for R in ('R1', 'R2'):
        for lab in ('L1', 'LU', 'LO'):
            spec = CH.LABELS[lab]
            regs = list(spec['regions'])
            ev = {r: load(d, R, lab, r) for r in regs}
            t1reg = CH.SELECT_EXPECTED[lab]
            for i, e in enumerate(GRID):
                adm = {}; adm3 = {k: {} for k in DKEYS}
                for r in regs:
                    if ev[r] is None:
                        adm[r] = None
                        for k in DKEYS: adm3[k][r] = 'undecided'
                        continue
                    g = next(x for x in ev[r]['grid'] if abs(x['eps'] - e) < 1e-12)
                    adm[r] = bool(g[key])
                    for k in DKEYS: adm3[k][r] = g.get(k, 'true' if g[key] else 'false')
                for r, rule in spec['regions'].items():
                    if rule not in ('T1', 'T2'): continue
                    exp = in_window(ev[r]['T1_window_tf'], e) if rule == 'T1' else False
                    dec = {k: adm3[k][r] != 'undecided' for k in DKEYS}
                    units.append(dict(R=R, label=lab, region='+'.join(r), eps=e, kind='admission', rule=rule,
                                      expected=exp, got=adm[r], agree=(adm[r] == exp), decided=dec[dkey],
                                      decided_s1=dec['admitted3'], decided_s10=dec['accepted3']))
                ad = [r for r in regs if adm[r]]
                got = frozenset(r for r in ad if not any(set(o) < set(r) for o in ad))
                exp_sel = frozenset([t1reg]) if in_window(ev[t1reg]['T1_window_tf'], e) else frozenset()
                dec = {k: tri_min_set(regs, adm3[k]) is not None for k in DKEYS}
                und10 = ['+'.join(r) for r in regs if adm3['accepted3'][r] == 'undecided']
                units.append(dict(R=R, label=lab, region=None, eps=e, kind='selection', expected=sorted('+'.join(r) for r in exp_sel),
                                  got=sorted('+'.join(r) for r in got), agree=(got == exp_sel), decided=dec[dkey],
                                  decided_s1=dec['admitted3'], decided_s10=dec['accepted3'], undecided_regions_s10=und10))
    return units


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--key', default='admitted')
    ap.add_argument('--decided-key', default='accepted3', choices=DKEYS); ap.add_argument('--out'); a = ap.parse_args()
    u = score(a.dir, a.key, a.decided_key)
    n = len(u); ag = sum(x['agree'] for x in u)
    d1 = sum(x['decided_s1'] for x in u); d10 = sum(x['decided_s10'] for x in u)
    print('units %d  agree %d  decided at s=1 %d  decided at s=10 (accepted, A2) %d' % (n, ag, d1, d10))
    print('agree among units decided at s=1: %d of %d; at s=10: %d of %d' % (
        sum(x['agree'] for x in u if x['decided_s1']), d1, sum(x['agree'] for x in u if x['decided_s10']), d10))
    print('disagreements (nominal):')
    for x in u:
        if not x['agree']:
            print(' ', x['R'], x['label'], x['kind'], x['region'] or '', x['eps'], 'expected', x['expected'], 'got', x['got'])
    fails = [x for x in u if not x['decided_s10']]
    print('A2 failures (scored units not decided at s=10): %d' % len(fails))
    for x in fails:
        print(' ', x['R'], x['label'], x['kind'], x['region'] or '', x['eps'], 'decided at s=1:', x['decided_s1'],
              ('undecided regions at s=10: ' + ', '.join(x['undecided_regions_s10'])) if x['kind'] == 'selection' else '')
    print('A2 %s' % ('passes' if not fails else 'fails'))
    if a.out: json.dump(u, open(a.out, 'w'), indent=1)
