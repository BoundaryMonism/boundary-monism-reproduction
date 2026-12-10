"""Figure 2: the five conditions on the regulator and its controls, from the stored outputs of the regulator run
(outputs/self-record/regulator/run/*.json). No new model run."""
import os, sys, json
import json, os, sys
import numpy as np
from .style import plt, CASES, SELF, INK, INK2, BAND, RED, AQUA
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig2_loop.png."""
    os.makedirs(out_dir, exist_ok=True)
    LV = outputs('self-record', 'regulator', 'run') + os.sep
    ARMS = {'regulator': 'design', 'oracle variant': 'oracle', 'reversed variant': 'reversed',
            'reversed error-size variant': 'err_hi', 'error-size variant': 'err_lo'}
    D = {k: json.load(open(LV + v + '.json')) for k, v in ARMS.items()}

    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.55, wspace=0.32)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, :])

    g1 = D['regulator']['L2L3']['laws']['1.0']['mean_gain']
    tol = 0.1 * 7.06
    xs = np.logspace(-3.2, 2.2, 50)
    axa.fill_between(xs[xs >= 1], g1 + tol, 7.6, color=BAND, lw=0)
    axa.fill_between(xs[xs <= 1], -0.3, g1 - tol, color=BAND, lw=0)
    axa.text(0.0011, 2.75, 'wrong way beyond\ntolerance (ε = 0.1)', color=INK2, fontsize=6.3, va='top')
    axa.text(1.15, 7.5, 'wrong way beyond\ntolerance', color=INK2, fontsize=6.3, va='top')
    order = ['oracle variant', 'reversed variant', 'reversed error-size variant', 'error-size variant', 'regulator']
    for name in order:
        d = D[name]; inr = d['L2L3']['eps0.01']['lams_in_range']
        lams = sorted(set(inr) | {1.0})
        g = [d['L2L3']['laws'][str(float(l))]['mean_gain'] for l in lams]
        lw = 2.0 if name == 'regulator' else 1.2
        axa.plot(lams, g, '-o', color=CASES[name], lw=lw, ms=3, label=name, zorder=3 if name == 'regulator' else 2)
        lt = [l for l in lams if l != 1.0]
        tv = [0.5 * np.abs(np.array(d['L2L3']['laws'][str(float(l))]['sigma']) - np.array(d['L2L3']['laws']['1.0']['sigma'])).sum()
              for l in lt]
        tvp = [max(t, 1e-13) for t in tv]
        axb.plot(lt, tvp, '-o', color=CASES[name], lw=lw, ms=3, zorder=3 if name == 'regulator' else 2)
    axa.set_xscale('log'); axa.set_ylim(-0.3, 7.6)
    axa.set_xlabel('reading-noise multiplier λ'); axa.set_ylabel('mean gain of the record')
    axa.set_title('(a) Direction: mean gain against reading noise', loc='left')
    axa.axvline(1, color=INK2, lw=0.6, ls=':')
    axb.set_xscale('log'); axb.set_yscale('log'); axb.set_ylim(1e-13, 2)
    for e, dy in ((0.01, 0.45), (0.05, 1.0), (0.1, 2.1)):
        axb.axhline(e, color=INK2, lw=0.5, ls='--')
    axb.text(0.0011, 3e-3, 'dashed: ε = 0.01, 0.05, 0.1', fontsize=6.3, color=INK2, va='top')
    axb.set_xlabel('reading-noise multiplier λ'); axb.set_ylabel("self-record's shift (total variation)")
    axb.set_title('(b) Reading: shift of the self-record against λ = 1', loc='left')
    axb.axvline(1, color=INK2, lw=0.6, ls=':')
    axb.text(1.3, 3e-12, 'oracle variant: ~10⁻¹¹', fontsize=6.5, color=CASES['oracle variant'])
    axa.legend(loc='upper center', bbox_to_anchor=(1.05, -0.2), ncol=5, fontsize=6.8, handlelength=1.6)

    # (c) verdict grid. Y = holds, N = fails, '-' = no selected region holding the record; 'r' = read on the regulator's band
    rows = [('regulator', 'all three', 'inside', 'YYYYY'),
            ('oracle variant', 'all three', 'outside', 'YNYNY'),
            ('reversed variant', 'none', '-', 'YYNYr'),
            ('reversed error-size variant', 'none', '-', 'YYNYr'),
            ('error-size variant', 'all three', 'outside', 'YYYYY'),
            ('no-difference world', 'none', '-', 'YYYYn'),
            ('benign world', 'none', '-', 'YYYYn'),
            ('worn variant', 'none', '-', 'YYYNr')]
    cols = ['thing holding\nthe record', 'self-record\nin the thing', 'setting', 'reading', 'direction', 'running', 'holding']
    axc.set_xlim(0, len(cols)); axc.set_ylim(len(rows), -1.0); axc.axis('off')
    for j, c in enumerate(cols):
        axc.text(j + 0.5, -0.45, c, ha='center', va='center', fontsize=6.8, color=INK)
    for i, (name, thing, inside, v) in enumerate(rows):
        axc.text(-0.05, i + 0.5, name, ha='right', va='center', fontsize=7, color=CASES.get(name, INK))
        axc.text(0.5, i + 0.5, thing, ha='center', va='center', fontsize=7)
        axc.text(1.5, i + 0.5, inside, ha='center', va='center', fontsize=7)
        for k, ch in enumerate(v):
            x = 2 + k
            ok = ch in 'Yr'
            fc = '#e8e3fb' if ok else '#fbe0e0'
            axc.add_patch(plt.Rectangle((x + 0.08, i + 0.12), 0.84, 0.76, fc=fc, ec='none'))
            lab = {'Y': 'holds', 'N': 'fails', 'r': 'holds*', 'n': 'fails*'}[ch]
            axc.text(x + 0.5, i + 0.5, lab, ha='center', va='center', fontsize=7, color=INK if ok else RED)
    axc.text(0, len(rows) + 0.35, '"All three": selected at ε = 0.01, 0.05 and 0.1. * Read on the regulator\'s band, since no selected region holds the record. '
             'The worn variant\'s self-record is frozen at each of its levels.', fontsize=6.3, color=INK2, va='top')
    axc.set_title('(c) Verdicts of the five conditions', loc='left', x=-0.18)
    fig.savefig(os.path.join(out_dir, 'fig2_loop.png'), bbox_inches='tight')
    _log('ok')
