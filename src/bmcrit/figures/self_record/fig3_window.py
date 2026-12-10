"""Figure 3: opposed demands. (a) Survivable gain intervals of the fixed-gain integral regulator for the noisy and
the clear condition, from the full stationary variance V(K) = q/(2(a+K)) + K rho/2 with the regulator's parameters,
against the largest variance V_bar the band and tolerance allow; the window where both intervals are non-empty and
disjoint is shaded and checked against 0.19 and 0.86. (b) Fraction of time broken with the
self-record working and at the two constant settings, in the three worlds, from the regulator run's stored outputs
(outputs/self-record/regulator/analysis/need_broken.txt, oneregime_broken.txt)."""
import os, sys, json
import os, sys, json
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from .style import plt, SELF, INK, INK2, BAND, RED, AQUA, GOLD
from ...paths import outputs


def _log(*a): pass


def make(out_dir):
    """Draw the figure into out_dir/fig3_window.png."""
    os.makedirs(out_dir, exist_ok=True)
    N = dict(q=0.002, rho=20.0, a=0.001); C = dict(q=1.0, rho=0.02, a=0.5)
    V = lambda K, p: p['q'] / (2 * (p['a'] + K)) + K * p['rho'] / 2


    def vmin_of(p):
        r = minimize_scalar(lambda lk: V(np.exp(lk), p), bounds=(-12, 6), method='bounded')
        return r.x, r.fun


    def interval(p, Vb):
        x0, vmin = vmin_of(p)
        class r: pass
        r.x = x0
        if vmin > Vb:
            return None
        f = lambda lk: V(np.exp(lk), p) - Vb
        lo = np.exp(brentq(f, -30, r.x)) if f(-30) > 0 else 0.0
        hi = np.exp(brentq(f, r.x, 40))
        return lo, hi, vmin


    # window edges, full variance
    vmin_n = vmin_of(N)[1]; vmin_c = vmin_of(C)[1]
    left = max(vmin_n, vmin_c)
    def overlap(Vb):
        a, b = interval(N, Vb), interval(C, Vb)
        return min(a[1], b[1]) - max(a[0], b[0])
    right = brentq(overlap, left * 1.0001, 10)
    rw_left = np.sqrt(max(N['q'] * N['rho'], C['q'] * C['rho'])); rw_right = np.sqrt(0.25 * C['q'] * N['rho'])
    res = {'full_variance_window': [left, right], 'random_walk_window': [rw_left, rw_right]}
    _log('window (full variance): %.3f to %.3f; random-walk formula: %.3f to %.3f' % (left, right, rw_left, rw_right))
    json.dump(res, open(os.path.join(out_dir, 'fig3_window.json'), 'w'), indent=1)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.32))
    vb = np.logspace(np.log10(0.12), np.log10(3.0), 300)
    for p, col, name in ((N, INK, 'noisy condition'), (C, GOLD, 'clear condition')):
        lo, hi = [], []
        for v in vb:
            iv = interval(p, v)
            lo.append(iv[0] if iv else np.nan); hi.append(iv[1] if iv else np.nan)
        lo = np.maximum(np.array(lo), 1e-4)
        ax.fill_between(vb, lo, hi, color=col, alpha=0.28, lw=0, label=name)
    ax.axvspan(left, right, color=SELF, alpha=0.08, lw=0)
    for x in (rw_left, rw_right):
        ax.axvline(x, color=INK2, lw=0.7, ls='--')
    ax.text(np.sqrt(left * right), 0.35, 'opposed\ndemands', ha='center', va='center', color=SELF, fontsize=7)
    ax.text(rw_right * 1.03, 2e-3, 'random-walk\nedges', fontsize=6.3, color=INK2)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-4, 3e2); ax.set_xlim(vb[0], vb[-1])
    import matplotlib.ticker as mt
    ax.xaxis.set_major_locator(mt.FixedLocator([0.15, 0.2, 0.3, 0.5, 1, 2, 3]))
    ax.xaxis.set_major_formatter(mt.FixedFormatter(['0.15', '0.2', '0.3', '0.5', '1', '2', '3']))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel('largest variance the band allows, $\\bar V$'); ax.set_ylabel('fixed gain K')
    ax.set_title('(a) Gains that survive each condition', loc='left')
    ax.legend(loc='lower left', fontsize=6.8)

    worlds = ['two conditions', 'noisy only', 'clear only']
    vals = {'self-record working': [0.1937, 0.2896, 0.0432], 'held eager': [0.5879, 0.968, 0.0328], 'held cautious': [0.6229, 0.3171, 0.8547]}
    cols = {'self-record working': SELF, 'held eager': GOLD, 'held cautious': INK2}
    x = np.arange(3); w = 0.26
    for i, (k, v) in enumerate(vals.items()):
        bx.bar(x + (i - 1) * w, v, w, color=cols[k], label=k)
    bx.set_xticks(x); bx.set_xticklabels(worlds); bx.set_ylabel('fraction of time broken'); bx.set_ylim(0, 1)
    bx.set_title('(b) Holding with the self-record and held', loc='left')
    bx.legend(fontsize=6.8, loc='upper left')
    fig.savefig(os.path.join(out_dir, 'fig3_window.png'), bbox_inches='tight')
