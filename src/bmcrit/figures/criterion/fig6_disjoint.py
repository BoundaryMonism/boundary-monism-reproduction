"""Figure 6: the triangle-and-bit construction drawn twice (the disjointness run, arm r_E = 0.0005, eps = 0.1).
(a) the bit z declared as its own part: the triangle's region is the only selection. (b) z fused into a part with u3:
the part {u3, z} is selected carrying z's value, and the whole chain is selected carrying the sign of u3 + z; the two
selected regions overlap."""
import os, sys, json
from .style import *
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig6_disjoint.png."""
    os.makedirs(out_dir, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.6))
    P = {'u1': (0.25, 0.75), 'u2': (0.12, 0.35), 'u3': (0.45, 0.35), 'z': (0.85, 0.35)}
    for k, ax in enumerate(axs):
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(0, 1.0); ax.set_aspect('equal'); ax.axis('off')
        for a, b in (('u1', 'u2'), ('u2', 'u3'), ('u3', 'u1')):
            ax.plot(*zip(P[a], P[b]), color=REGION, lw=1.4, zorder=1)
        for a, xy in P.items():
            ax.add_patch(Circle(xy, 0.07, fc=REGION if a != 'z' else ENV, ec='none', zorder=3))
            ax.text(*xy, '$%s_%s$' % (a[0], a[1]) if a != 'z' else '$z$', ha='center', va='center', color='white', zorder=4)
        if k == 0:
            ax.add_patch(FancyBboxPatch((0.03, 0.23), 0.53, 0.64, boxstyle='round,pad=0.02', fc='none', ec=INK, lw=1.4))
            ax.text(0.30, 0.08, 'selected: the triangle', ha='center', fontsize=7)
            ax.set_title('(a) $z$ its own part', loc='left')
        else:
            ax.add_patch(FancyBboxPatch((0.35, 0.24), 0.61, 0.22, boxstyle='round,pad=0.02', fc='none', ec=INK2, lw=0.9, ls='--'))
            ax.text(0.66, 0.53, 'part $\\{u_3, z\\}$', ha='center', fontsize=6.5, color=INK2)
            ax.add_patch(FancyBboxPatch((0.37, 0.26), 0.57, 0.18, boxstyle='round,pad=0.02', fc='none', ec=ENV, lw=1.6))
            ax.add_patch(FancyBboxPatch((0.01, 0.20), 0.99, 0.70, boxstyle='round,pad=0.02', fc='none', ec=INK, lw=1.4))
            ax.text(0.5, 0.08, "selected: $\\{u_3,z\\}$ (value of $z$) and the whole chain", ha='center', fontsize=7)
            ax.set_title('(b) $z$ fused with $u_3$', loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'fig6_disjoint.png')); print('ok')
