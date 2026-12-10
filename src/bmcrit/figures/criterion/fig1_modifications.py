"""Figure 1: the three modifications on a schematic chain (two-atom region, three-atom environment)."""
import os, sys, json
from .style import *
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig1_modifications.png."""
    os.makedirs(out_dir, exist_ok=True)
    R = {'s1': (0.30, 0.62), 's2': (0.30, 0.30)}
    E = {'e1': (0.74, 0.80), 'e2': (0.80, 0.46), 'e3': (0.70, 0.14)}
    def atom(ax, xy, name, col, hatch=None, faded=False):
        ax.add_patch(Circle(xy, 0.085, fc=col if not hatch else 'white', ec=col, lw=1.4, alpha=0.35 if faded else 1.0,
                            hatch=hatch, zorder=3))
        ax.text(*xy, name, ha='center', va='center', color=INK if (hatch or faded) else 'white', fontsize=8, zorder=4)
    def arrow(ax, a, b, col=INK2, cut=False, ls='-'):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8, color=col, lw=1.0, ls=ls,
                                     shrinkA=11, shrinkB=11, connectionstyle='arc3,rad=0.12', zorder=2))
        if cut:
            dx, dy = b[0] - a[0], b[1] - a[1]
            mx, my = (a[0] + b[0]) / 2 + 0.06 * dy, (a[1] + b[1]) / 2 - 0.06 * dx
            ax.plot([mx - 0.025, mx + 0.025], [my - 0.035, my + 0.035], color=RED, lw=1.8, zorder=5)
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.1))
    titles = ['(a) chain law', '(b) replaced law $Q_r$', '(c) drive law, $e_1$ frozen', '(d) cut law $s_1 \\,|\\, s_2$']
    for k, ax in enumerate(axs):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(titles[k], loc='left')
        ax.add_patch(FancyBboxPatch((0.17, 0.17), 0.26, 0.58, boxstyle='round,pad=0.02', fc='none', ec=REGION, lw=0.8, ls='--'))
        pairs = [('s1', 'e1'), ('s2', 'e2'), ('s2', 'e3')]
        for (r, e) in pairs:
            # environment drives region
            arrow(ax, E[e], R[r], col=ENV)
            # region into environment's rates
            arrow(ax, R[r], E[e], col=REGION, cut=(k in (1, 2)), ls='--' if k in (1, 2) else '-')
        if k == 3:
            arrow(ax, R['s1'], R['s2'], col=REGION, cut=True); arrow(ax, R['s2'], R['s1'], col=REGION, cut=True)
        else:
            arrow(ax, R['s1'], R['s2'], col=REGION); arrow(ax, R['s2'], R['s1'], col=REGION)
        for n, xy in R.items(): atom(ax, xy, '$%s_%s$' % (n[0], n[1]), REGION)
        for n, xy in E.items():
            if k == 2:
                atom(ax, xy, '$e_%s$' % n[1], ENV, hatch='////' if n == 'e1' else None, faded=(n != 'e1'))
            elif k == 1:
                atom(ax, xy, '$e_%s$' % n[1], ENV, faded=True)
            else:
                atom(ax, xy, '$e_%s$' % n[1], ENV)
    axs[1].text(0.5, 0.0, 'environment averaged over $c_S$', ha='center', fontsize=7, color=INK2, transform=axs[1].transAxes)
    axs[2].text(0.5, 0.0, 'as (b); $e_1$ frozen, $e_2, e_3$ averaged', ha='center', fontsize=7, color=INK2, transform=axs[2].transAxes)
    axs[3].text(0.5, 0.0, 'each side averaged over the other', ha='center', fontsize=7, color=INK2, transform=axs[3].transAxes)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'fig1_modifications.png')); print('ok')
