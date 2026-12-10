"""Figure 4: the grain. Left: gap degree d_k against the finite-N barrier beta*dF_N for every ordered arm (J >= 1.5).
Right: finest admitted tolerance (scan) against exp(-d_k), with the line of equality.
Data: outputs/criterion/grain/arm_G_*.json (d_k, eps_min_scan); barrier from grain/analytic_cw.quantities."""
import os, sys, json
import json, glob, math, sys
from ...grain import analytic_cw as A
from .style import *
import numpy as np
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig4_grain.png."""
    os.makedirs(out_dir, exist_ok=True)
    cols = {1.5: REGION, 2.0: ENV, 3.0: AQUA}; marks = {2: 'o', 4: 's', 6: '^', 8: 'D', 10: 'v'}
    rows = []
    for p in glob.glob(outputs('criterion', 'grain', 'arm_G_N*_J*.json')):
        d = json.load(open(p)); N = d['params']['N']; J = d['params']['J']
        if J < 1.5 or '_sub' in p: continue
        it = d['items']['grain|M']
        rows.append(dict(N=N, J=J, dk=it['summary']['window']['D_k'], emin=it['eps_min_scan'],
                         barrier=A.quantities(N, J)['barrier']))
    json.dump(rows, open(os.path.join(out_dir, 'fig4_data.json'), 'w'), indent=1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for r in sorted(rows, key=lambda r: (r['J'], r['N'])):
        a1.plot(r['barrier'], r['dk'], marks[r['N']], color=cols[r['J']], ms=6, mec='white', mew=0.8)
        if r['emin'] and r['emin'] > 0.005 * 1.0001:
            a2.plot(math.exp(-r['dk']), r['emin'], marks[r['N']], color=cols[r['J']], ms=6, mec='white', mew=0.8)
    a1.axhline(math.log(2), color=INK2, lw=0.8, ls=':'); a1.text(6.0, math.log(2) + 0.25, 'floor ln 2', color=INK2)
    a1.set_xlabel(r'barrier $\beta\Delta F_N$ (nats)'); a1.set_ylabel(r'gap degree $d_k$'); a1.set_title('(a) degree against barrier', loc='left')
    x = np.array([0.003, 0.5]); a2.plot(x, x, color=INK2, lw=0.8, ls='--'); a2.set_xscale('log'); a2.set_yscale('log')
    a2.set_xlabel(r'$e^{-d_k}$'); a2.set_ylabel(r'finest admitted $\varepsilon$'); a2.set_title('(b) finest tolerance (scan floor 0.005)', loc='left')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls='', marker='o', color=cols[j], label=r'$\beta J$ = %g' % j) for j in (1.5, 2.0, 3.0)]
    h += [Line2D([], [], ls='', marker=marks[n], color=INK2, label='N = %d' % n) for n in (2, 4, 6, 8, 10)]
    fig.legend(handles=h, loc='lower center', ncol=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(out_dir, 'fig4_grain.png'))
    _log(len(rows), sum(1 for r in rows if r['emin'] and r['emin'] > 0.005 * 1.0001))
