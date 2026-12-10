"""Figure 4: schematic of the similarity contrast (no data). Relative judged distance at matched discrimination against
the ratio of assigned precisions; flat for the records' geometry, sqrt(ratio) for posterior-belief geometry; the +-10%
bound."""
import os, sys, json
import os, sys
import numpy as np
from .style import plt, SELF, INK, INK2, BAND
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig4_contrast.png."""
    os.makedirs(out_dir, exist_ok=True)
    r = np.linspace(1, 7, 300)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.axhspan(1 / 1.1, 1.1, color=BAND, lw=0)
    ax.plot(r, np.ones_like(r), color=SELF, lw=2, label="records' geometry")
    ax.plot(r, np.sqrt(r), color=INK, lw=1.4, label='posterior-belief geometry')
    ax.axvline(1.21, color=INK2, lw=0.6, ls=':'); ax.text(1.27, 2.45, 'ratio 1.21:\nleaves the bound', fontsize=6.3, color=INK2)
    ax.text(6.9, 1.0, '±10% bound', ha='right', va='bottom', fontsize=6.3, color=INK2)
    ax.set_xlim(1, 7); ax.set_ylim(0.85, 2.9)
    ax.set_xlabel('ratio of assigned precisions at matched discrimination'); ax.set_ylabel('relative judged distance')
    ax.legend(loc='center right', fontsize=6.8)
    fig.savefig(os.path.join(out_dir, 'fig4_contrast.png'), bbox_inches='tight')
