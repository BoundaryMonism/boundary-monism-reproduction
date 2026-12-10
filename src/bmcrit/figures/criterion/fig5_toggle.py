"""Figure 5: the toggle switch. (a) atoms and couplings; (b) every computed region containing the core, under the
protein-level label L_U (core U) and the operator label L_O (core O_U), at each grid eps in regimes R1 and R2, colored
by deciding clause; the selected region outlined. Data: outputs/criterion/toggle/eval_R*_L[UO]_*.json."""
import os, sys, json
import json, glob
from .style import *
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Patch
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig5_toggle.png."""
    os.makedirs(out_dir, exist_ok=True)
    GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
    data = {}
    for p in glob.glob(outputs('criterion', 'toggle', 'eval_R*_L[UO]_*.json')):
        d = json.load(open(p))
        data[(d['regime'], d['label'], d['region'])] = {g['eps']: g['why'] for g in d['grid']}
    def nice(r):
        m = {'U': 'U', 'V': 'V', 'OU': '$O_U$', 'OV': '$O_V$'}
        return '{' + ', '.join(m[a] for a in sorted(r.split('+'), key=lambda a: ['U', 'V', 'OU', 'OV'].index(a))) + '}'
    def clause(w):
        if w == 'admitted': return 'admitted'
        if 'own return' in w and 'band empty' not in w: return 'own return'
        if 'band empty' in w or 'tau_hi' in w: return 'band empty'
        if 'floor' in w: return 'floor'
        return w
    COL = {'admitted': REGION, 'own return': ENV, 'band empty': '#cccccc', 'floor': VIOLET}
    fig = plt.figure(figsize=(7.2, 4.2))
    ax0 = fig.add_axes([0.0, 0.15, 0.24, 0.75]); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1); ax0.axis('off'); ax0.set_aspect('equal')
    pos = {'U': (0.25, 0.70), 'V': (0.75, 0.70), 'OU': (0.25, 0.30), 'OV': (0.75, 0.30)}
    lab = {'U': 'U', 'V': 'V', 'OU': '$O_U$', 'OV': '$O_V$'}
    for a, xy in pos.items():
        ax0.add_patch(Circle(xy, 0.11, fc=REGION if a in 'UV' else AQUA, ec='none')); ax0.text(*xy, lab[a], ha='center', va='center', color='white')
    def arr(a, b, rad=0.0):
        ax0.add_patch(FancyArrowPatch(pos[a], pos[b], arrowstyle='-|>', mutation_scale=9, color=INK2, lw=1.0, shrinkA=13, shrinkB=13, connectionstyle='arc3,rad=%g' % rad))
    arr('OU', 'U', 0.25); arr('OV', 'V', -0.25); arr('V', 'OU', 0.0); arr('U', 'OV', 0.0)
    ax0.text(0.5, 0.05, 'operator gates its protein\'s birth;\nthe other protein binds the operator', ha='center', fontsize=6.5, color=INK2)
    ax0.text(0.0, 0.95, '(a) atoms and couplings', fontsize=8)
    ax = fig.add_axes([0.37, 0.15, 0.62, 0.75])
    rows = []
    for L, core in (('LU', 'U'), ('LO', 'OU')):
        regs = sorted({r for (g, l, r) in data if l == L}, key=lambda r: (len(r.split('+')), r))
        for r in regs: rows.append((L, r))
    for i, (L, r) in enumerate(rows):
        y = len(rows) - 1 - i
        for j, (reg) in enumerate(('R1', 'R2')):
            for k, e in enumerate(GRID):
                x = j * 6 + k
                w = data.get((reg, L, r), {}).get(e)
                c = clause(w) if w else None
                ax.add_patch(Rectangle((x, y), 0.92, 0.85, fc=COL.get(c, 'white'), ec='white'))
                if c == 'admitted': ax.add_patch(Rectangle((x, y), 0.92, 0.85, fc='none', ec=INK, lw=1.2))
        ax.text(-0.3, y + 0.42, ('$L_U$ ' if L == 'LU' else '$L_O$ ') + nice(r), ha='right', va='center', fontsize=6.3)
    for j, reg in enumerate(('R1', 'R2')):
        for k, e in enumerate(GRID): ax.text(j * 6 + k + 0.46, -0.6, '%g' % e, ha='center', fontsize=6, rotation=90, va='top')
        ax.text(j * 6 + 2.5, len(rows) + 0.3, reg, ha='center', fontsize=7.5)
    ax.axhline(len(rows) - 8 - 0.07, color=INK2, lw=0.6)
    ax.set_xlim(-0.2, 11); ax.set_ylim(-2.2, len(rows) + 1); ax.axis('off')
    ax.set_title('(b) deciding clause by region, regime and $\\varepsilon$', loc='left')
    h = [Patch(fc=COL[c], label=c) for c in ('admitted', 'own return', 'band empty', 'floor')]
    fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.66, 0.0))
    fig.savefig(os.path.join(out_dir, 'fig5_toggle.png')); print(len(rows))
