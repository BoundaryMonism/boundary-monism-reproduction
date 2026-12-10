"""The predictions for the two objects in a bowl, set before computing (criterion paper, Section 8.5): the selected
region per setting and label, the named fixed conditions for the well label, and the admission intervals.

score(ev) scores stored or recomputed evaluations (evaluate.run_case outputs by case name) against them."""
GRID = ['0.01', '0.02', '0.05', '0.1', '0.2']
PRED_SEL = {('F1', 'ballcoh'): 'Bp', ('F2', 'ballcoh'): 'Bp', ('M', 'ballcoh'): 'Bp',
            ('F1', 'bowlcoh'): 'Wp', ('F2', 'bowlcoh'): 'Wp', ('M', 'bowlcoh'): 'Wp',
            ('F1', 'well'): 'X', ('F2', 'well'): 'X', ('M', 'well'): 'X+T'}
PRED_COND = {('F1', 'well'): [], ('F2', 'well'): ['t'], ('M', 'well'): []}
PRED_INT = {('F1', 'ballcoh'): (0.005, 0.288), ('F2', 'ballcoh'): (0.005, 0.288), ('M', 'ballcoh'): (0.005, 0.288),
            ('F1', 'bowlcoh'): (0.005, 0.288), ('F2', 'bowlcoh'): (0.005, 0.288), ('M', 'bowlcoh'): (0.005, 0.288),
            ('F1', 'well'): (0.005, 0.269), ('F2', 'well'): (0.005, 0.269), ('M', 'well'): (0.005, 0.499)}


def score(ev):
    """ev: {'SETTING_LABEL': evaluation}. A predicted interval is matched when the selected region's one admission
    segment has the predicted ends to three decimals; it is unchecked when the segment runs to the end of the scan
    below the predicted end."""
    out = dict(cells=0, sel_hits=0, cond_n=0, cond_hits=0, int_n=0, int_hits=0, int_unchecked=0, both=[], misses=[])
    for (s, l), want in PRED_SEL.items():
        r = ev['%s_%s' % (s, l)]
        for e in GRID:
            g = r['grid'][e]; sel = g['selected']; out['cells'] += 1
            if sel == [want]:
                out['sel_hits'] += 1
                out['cond_n'] += 1
                if sorted(g['eval'][want].get('conditions') or []) == sorted(PRED_COND.get((s, l), [])): out['cond_hits'] += 1
            else: out['misses'].append((s, l, e, sel))
            out['both'] += [(s, l, e, rn) for rn in sel if {'Bp', 'Wp'} <= set(rn.split('+'))]
        iv = r['intervals'].get(want, {}); segs = iv.get('segments', []); lo, hi = PRED_INT[(s, l)]
        out['int_n'] += 1
        if len(segs) == 1 and segs[0][1] >= iv['scan_hi'] * (1 - 1e-9) and iv['scan_hi'] < hi - 1e-3:
            out['int_unchecked'] += 1
        elif len(segs) == 1 and (round(segs[0][0], 3), round(segs[0][1], 3)) == (lo, hi):
            out['int_hits'] += 1
    return out
