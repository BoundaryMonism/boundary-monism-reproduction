"""Figure 1: the rule on the regulator, two panels. (a) Two-regime world: the thing {B, R, Y, Sigma} (blue) and the
subject's region (violet outline). (b) A world in which the criterion leaves Sigma outside the thing; the subject's
region still holds it. Couplings follow the regulator's chain (companion paper, Appendix E.1)."""
import os, sys, json
import os, sys
from .style import plt, SELF, REGION, INK, INK2
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig1_rule.png."""
    os.makedirs(out_dir, exist_ok=True)
    POS = {'C': (0.9, 4.4), 'W': (0.9, 2.5), 'B': (3.4, 2.5), 'Y': (5.9, 2.5), 'R': (5.9, 0.55), 'S': (8.4, 2.5), 'I': (8.4, 4.4)}
    NAME = {'C': 'regime C', 'W': 'disturbance\nW', 'B': 'body B\n(broken?)', 'Y': 'readings Y', 'R': 'record R\ngain K',
            'S': 'self-record Σ', 'I': 'integrity I'}
    FIELD = {'R': 'first-order belief', 'S': 'learned precision'}
    EDGES = [('C', 'W', 'pace'), ('C', 'Y', 'noise'), ('W', 'B', 'push'), ('B', 'Y', 'draw'), ('Y', 'R', 'reads'), ('R', 'B', 'counter-push'),
             ('Y', 'S', 'reads'), ('S', 'R', 'sets K'), ('I', 'S', 'gates')]


    def box(ax, k):
        x, y = POS[k]; w, h = 1.9, 0.8
        col = SELF if k == 'S' else INK
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.04', fc='white', ec=col, lw=1.4 if k == 'S' else 0.9, zorder=3))
        ax.text(x, y, NAME[k], ha='center', va='center', fontsize=5.6, color=col, zorder=4)
        if k in FIELD:
            ax.text(x, y - h / 2 - 0.13, FIELD[k], ha='center', va='top', fontsize=5.6, color=INK2, style='italic', zorder=4)


    def arrow(ax, a, b, lab):
        (x1, y1), (x2, y2) = POS[a], POS[b]
        col = SELF if a == 'S' or b == 'S' else INK2
        rad = 0.3 if (a, b) == ('R', 'B') else (-0.25 if (a, b) == ('C', 'Y') else 0.0)
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=7, color=col, lw=0.8,
                                     shrinkA=20, shrinkB=20, connectionstyle='arc3,rad=%g' % rad, zorder=2))
        if lab:
            dx, dy = {('C', 'Y'): (0.6, 0.55), ('R', 'B'): (-0.55, -0.35), ('S', 'R'): (0.45, -0.35)}.get((a, b), (0, 0))
            ax.text((x1 + x2) / 2 + dx + (0.12 if x1 == x2 else 0), (y1 + y2) / 2 + dy + (0.42 if y1 == y2 else 0), lab, fontsize=5.2,
                    color=col, ha='left' if x1 == x2 else 'center', va='bottom', zorder=4)


    def region(ax, keys, col, pad, ls='-', lw=1.2, fill=True):
        xs = [POS[k][0] for k in keys]; ys = [POS[k][1] for k in keys]
        x0, x1, y0, y1 = min(xs) - 1.05 - pad, max(xs) + 1.05 + pad, min(ys) - 0.75 - pad, max(ys) + 0.55 + pad
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0.05', fc=col if fill else 'none',
                                    alpha=0.10 if fill else 1, ec=col, ls=ls, lw=lw, zorder=1))
        if not fill:
            ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0.05', fc='none', ec=col, ls=ls, lw=lw, zorder=1))


    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for ax, inside, title in ((axes[0], True, '(a) Self-record inside the thing'),
                              (axes[1], False, '(b) Self-record outside the thing')):
        ax.set_xlim(-0.3, 9.9); ax.set_ylim(-1.1, 5.3); ax.axis('off')
        if inside:
            region(ax, ['B', 'Y', 'R', 'S'], REGION, 0.05)
            region(ax, ['B', 'Y', 'R', 'S'], SELF, 0.2, ls='--', fill=False)
        else:
            region(ax, ['B', 'Y', 'R'], REGION, 0.05)
            region(ax, ['B', 'Y', 'R', 'S'], SELF, 0.2, ls='--', fill=False)
        for a, b, lab in EDGES:
            arrow(ax, a, b, lab)
        for k in POS:
            box(ax, k)
        x, y = POS['Y']
        ax.annotate('λ: scale the\nreading noise', xy=(x - 0.3, y + 0.42), xytext=(x - 1.6, y + 1.75), fontsize=6.0, color=SELF,
                    ha='left', arrowprops=dict(arrowstyle='-|>', color=SELF, lw=0.9, mutation_scale=7))
        ax.text(-0.15, -1.0, 'blue fill: the thing    violet dashed: the subject\'s region', fontsize=5.8, color=INK2)
        ax.set_title(title, loc='left')
    fig.savefig(os.path.join(out_dir, 'fig1_rule.png'), bbox_inches='tight')
