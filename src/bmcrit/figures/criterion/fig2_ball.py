"""Figure 2: the ball's closure exponent in four bowls at eps = 0.05 (data: ../compute/out/curves.json,
regenerated holder cases)."""
import os, sys, json
import json, math
import numpy as np
from .style import *
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig2_ball.png."""
    os.makedirs(out_dir, exist_ok=True)
    cv = json.load(open(outputs('criterion', 'holders', 'curves.json')))
    panels = [('fixed bowl', '(a) Fixed bowl'), ('strong tilt 1e-6', '(b) Strong tilt, flips at $10^{-6}$'),
              ('strong tilt 30', '(c) Strong tilt, flips at 30'), ('weak tilt 1e-6', '(d) Weak tilt, flips at $10^{-6}$')]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), sharey=True)
    for ax, (key, title) in zip(axs.ravel(), panels):
        c = cv[key]; t = np.array(c['t']); eps = c['eps']
        if c['band']:
            ax.axvspan(c['band'][0], c['band'][1], color=BAND, lw=0, zorder=0)
        ax.plot(t, c['frz'], color=REGION, lw=1.6, ls='--', label=r'frozen drive $Q_{\mathrm{frz}}$')
        ax.plot(t, c['avg'], color=ENV, lw=1.6, ls='-.', label=r'averaged drive $Q_{\mathrm{avg}}$')
        ax.plot(t, c['r'], color=AQUA, lw=2.6, alpha=0.6, label=r'replaced law $Q_r$')
        ax.plot(t, c['cl'], color=INK, lw=1.2, label=r'$D_{\mathrm{cl}}$ (chain)')
        ax.axhline(math.log(1 / eps), color=INK2, lw=0.8, ls=':')
        ax.axvline(c['t0'], color=INK2, lw=0.8); ax.axvline(c['tau_hi'], color=INK2, lw=0.8)
        ax.text(c['t0'], 9.3, r' $t_0$', color=INK2, va='top'); ax.text(c['tau_hi'], 9.3, r'$\tau_{\rm hi}$ ', color=INK2, va='top', ha='right')
        ax.set_xscale('log'); ax.set_ylim(0, 9.5); ax.set_xlim(t[0], t[-1]); ax.set_title(title, loc='left')
        note = 'band empty' if not c['band'] else 'band [%.3g, %.4g]' % tuple(c['band'])
        ax.text(0.03, 0.05, note, transform=ax.transAxes, ha='left', va='bottom', color=INK)
    for ax in axs[1]: ax.set_xlabel(r'span $\tau$')
    for ax in axs[:, 0]: ax.set_ylabel(r'closure exponent $D(\tau)$ (nats)')
    axs[0, 0].text(0.03, math.log(20) + 0.15, r'$\ln(1/\varepsilon)$', transform=axs[0, 0].get_yaxis_transform(), color=INK2)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(out_dir, 'fig2_ball.png')); print('ok')
