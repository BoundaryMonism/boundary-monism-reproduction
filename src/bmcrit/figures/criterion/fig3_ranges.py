"""Figure 3: the output, ranges of tolerance. (a) textbook cases (intervals from outputs/criterion/textbook/eval_*.json,
first propagator; expected answers from the frozen answer rules, T1 window for self-held regions, none for the others);
(b) designed cases (admission intervals of the designed rows, outputs/criterion/designed/rows.json, as
printed in the paper)."""
import os, sys, json
import json, math
from .style import *
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig3_ranges.png."""
    os.makedirs(out_dir, exist_ok=True)
    GRID = [0.01, 0.02, 0.05, 0.1, 0.2]
    def ev(case, reg):
        d = json.load(open(outputs('criterion', 'textbook', 'eval_%s.json' % case))); v = d['regions'][reg]
        return v['intervals_P1'], v['T1_window_tf']
    tb = [('Barrier, slow: {X}', 'A1', 'X', True), ('Barrier, intermediate 1: {X}', 'A2', 'X', False),
          ('Barrier, intermediate 2: {X}', 'A2b', 'X', False), ('Barrier, resonant: {X}', 'A3', 'X', True),
          ('Barrier, average barrier: {X}', 'A4', 'X', True), ('Hasselmann: {Y}', 'H1', 'Y', True),
          ('Slaving 1, follower sign: {F}', 'S1F', 'F', False), ('Slaving 1, follower sign: {F, D}', 'S1F', 'F+D', True),
          ('Slaving 1, driver sign: {D}', 'S1D', 'D', True), ('Slaving 2, follower sign: {F}', 'S2F', 'F', False),
          ('Slaving 2, follower sign: {F, D}', 'S2F', 'F+D', True), ('Slaving 2, driver sign: {D}', 'S2D', 'D', True)]
    rows_a = []
    for name, case, reg, self_held in tb:
        iv, t1 = ev(case, reg); rows_a.append((name, iv, t1 if self_held else []))
    dz = [('Fed three-spin unit', [[0.005, 0.499]], True), ('Unit in a reacting loop', [], False),
          ('Slaved unit', [[0.0226, 0.0379]], False), ('Follower of a moving block', [], False),
          ('Four-spin holder block', [[0.0090, 0.4935]], True), ('Independent four-spin block', [[0.0090, 0.4935]], True),
          ('Recorder, reacting environment', [], False), ('Six-spin block', [[0.005, 0.499]], True),
          ('Three-spin block', [[0.1209, 0.499]], True), ('Modulated three-spin unit', [[0.0065, 0.499]], True),
          ('Five-spin loop', [], False), ('Follower, driver block', [[0.0325, 0.0336]], False),
          ('Weak follower, driver block', [], False)]
    rows_b = [(n, iv, iv if sh else []) for n, iv, sh in dz]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.2))
    for ax, rows, title in ((axs[0], rows_a, '(a) Textbook cases'), (axs[1], rows_b, '(b) Designed cases')):
        for i, (name, iv, exp) in enumerate(rows):
            y = len(rows) - 1 - i
            for a, b in exp:
                ax.add_patch(plt.Rectangle((a, y - 0.32), b - a, 0.64, fc='none', ec=INK2, lw=0.9, ls='--'))
            for a, b in iv:
                ax.add_patch(plt.Rectangle((a, y - 0.22), b - a, 0.44, fc=REGION, ec='none'))
                for g in GRID:
                    if a <= g < b: ax.plot(g, y, 'o', ms=3.2, color='white', mec=INK, mew=0.6, zorder=4)
            ax.text(0.0045, y, name + ' ', ha='right', va='center', fontsize=6.5)
        ax.set_xscale('log'); ax.set_xlim(0.005, 0.5); ax.set_ylim(-0.7, len(rows) - 0.3); ax.set_yticks([])
        ax.set_xlabel(r'tolerance $\varepsilon$'); ax.set_title(title, loc='left')
        ax.spines['left'].set_visible(False)
        for g in GRID: ax.axvline(g, color=BAND, lw=0.6, zorder=0)
    axs[0].axvline((math.sqrt(3) - 1) / 2, color=RED, lw=0.9, ls=':'); axs[0].text(0.366, len(rows_a) - 0.4, 'ceiling', color=RED, fontsize=6.5, ha='center')
    for yy, x in ((len(rows_b) - 1 - 2, 0.0379), (len(rows_b) - 1 - 11, 0.0336)):
        axs[1].text(x * 1.12, yy, 'knife edge', va='center', fontsize=6.5, color=INK2)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(fc=REGION, label='admitted'), Patch(fc='none', ec=INK2, ls='--', label='expected answer'),
         Line2D([], [], ls='', marker='o', ms=3.2, color='white', mec=INK, label='selected at a grid tolerance')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.6, -0.01))
    fig.subplots_adjust(left=0.235, right=0.985, wspace=0.95, bottom=0.17, top=0.93)
    fig.savefig(os.path.join(out_dir, 'fig3_ranges.png')); print('ok')
