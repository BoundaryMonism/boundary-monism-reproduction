"""Figure 7: the regulator. (a) the seven atoms and their dependence edges (an arrow j -> i when a rate of i depends
on j; the T1 graph of regfull's blanket units, which equals the graph read from the model), the selected region
{B, R, Y, Sigma} outlined; (b) per arm and grid eps, the selected region and the verdict on the region holding Sigma.
Data: outputs/criterion/regulator/region_set/summary.json (rows and selections) and design.blanket.json (graph)."""
import os, sys, json
import json
from .style import *
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Patch
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig7_regulator.png."""
    os.makedirs(out_dir, exist_ok=True)
    OUT = outputs('criterion', 'regulator', 'region_set') + os.sep
    G = json.load(open(OUT + 'design.blanket.json'))['blanket']['graphs']['T1']
    S = json.load(open(OUT + 'summary.json'))

    fig = plt.figure(figsize=(7.2, 3.3))
    ax = fig.add_axes([0.0, 0.02, 0.46, 0.9]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off'); ax.set_aspect('equal')
    pos = {'C': (0.12, 0.80), 'D': (0.12, 0.40), 'B': (0.42, 0.40), 'Y': (0.42, 0.78), 'R': (0.70, 0.40),
           'Sg': (0.70, 0.78), 'I': (0.92, 0.60)}
    name = {'Sg': '$\\Sigma$', 'D': 'W'}
    inside = {'B', 'R', 'Y', 'Sg'}
    ax.add_patch(FancyBboxPatch((0.33, 0.29), 0.46, 0.60, boxstyle='round,pad=0.01,rounding_size=0.06',
                                fc='none', ec=REGION, lw=1.4, ls='--'))
    for a, xy in pos.items():
        ax.add_patch(Circle(xy, 0.065, fc=REGION if a in inside else ENV, ec='none'))
        ax.text(*xy, name.get(a, a), ha='center', va='center', color='white', fontsize=8.5)
    for tgt, srcs in G.items():
        for src in srcs:
            rad = 0.25 if {src, tgt} in ({'B', 'R'}, {'B', 'Y'}) else 0.0
            if {src, tgt} == {'B', 'Sg'}: rad = -0.2
            if (src, tgt) == ('C', 'Sg'): rad = -0.35
            ax.add_patch(FancyArrowPatch(pos[src], pos[tgt], arrowstyle='-|>', mutation_scale=7, color=INK2, lw=0.7,
                                         shrinkA=9, shrinkB=9, connectionstyle='arc3,rad=%g' % rad))
    ax.text(0.0, 0.97, '(a) atoms; arrow $j \\to i$: a rate of $i$ depends on $j$', fontsize=7.5)
    ax.text(0.56, 0.19, 'selected region', color=REGION, fontsize=7, ha='center')

    ax2 = fig.add_axes([0.52, 0.12, 0.47, 0.72]); ax2.axis('off')
    arms = [('design', 'regulator'), ('err_lo', 'error-size variant'), ('oracle', 'oracle variant')]
    EPS = ['0.01', '0.05', '0.1']
    COL = {'selected': REGION, 'dropped': AQUA, 'band': '#cccccc'}
    q1 = S['q1']
    for i, (arm, lab) in enumerate(arms):
        y = 2 - i
        ax2.text(-0.15, y + 0.4, lab, ha='right', va='center', fontsize=7.5)
        for j, e in enumerate(EPS):
            info = q1[arm]
            sel = info['selection'][e]['selected']
            adm = info['selection'][e]['admitted']
            if 'B+R+Y+Sg' in sel: f = 'selected'
            elif 'B+R+Y+Sg' in adm: f = 'dropped'
            else: f = 'band'
            ax2.add_patch(Rectangle((j * 1.6, y), 1.5, 0.85, fc=COL[f], ec='white'))
            txt = '{' + ', '.join(name.get(a, a) for a in sel[0].split('+')) + '}'
            ax2.text(j * 1.6 + 0.75, y + 0.42, txt, ha='center', va='center', fontsize=6.6,
                     color='white' if f != 'band' else INK)
    for j, e in enumerate(EPS):
        ax2.text(j * 1.6 + 0.75, 3.05, '$\\varepsilon$ = ' + e, ha='center', fontsize=7.5)
    ax2.set_xlim(-0.2, 4.8); ax2.set_ylim(-0.1, 3.4)
    fig.text(0.60, 0.95, '(b) selected region; fill: verdict on $\\{B, R, Y, \\Sigma\\}$', fontsize=7.5)
    h = [Patch(fc=COL['selected'], label='selected'), Patch(fc=COL['dropped'], label='admitted, dropped by minimality'),
         Patch(fc=COL['band'], label='band empty')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.72, 0.0), fontsize=6.3, handlelength=1.2, columnspacing=1.0)
    fig.savefig(os.path.join(out_dir, 'fig7_regulator.png'))
