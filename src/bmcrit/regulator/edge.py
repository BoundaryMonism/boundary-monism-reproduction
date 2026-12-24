"""The lower edge read from the full chain's propagator, on the regulator (criterion paper, Appendix D.3).

For each label value a, one backward propagation of the chain killed on leaving A_a gives the survival
S_a(t, x) = P_x(no exit before t) at every state. The exit hazard given the region's state s is that of the restricted
ensemble pi(.|A_a) projected on s; the hazard from mu_a is its average over the surviving mass. The edge is the
earliest sampled span from which the mean relative deviation of the first from the second is at most eps at every
sampled span up to tau_hi, the larger of the two values' edges. Within slices of a frozen set F, each value of F's atoms
has its own hazard, and the deviations are averaged over the slices' surviving mass.

    python -m bmcrit.regulator.edge OUT.json            # about a minute
"""
import json, math, sys
import numpy as np, scipy.sparse as sp
from . import loop
from .. import kry
from ..paths import outputs

ATOMS = ['B', 'D', 'R', 'C', 'Sg', 'I', 'Y']        # the package's names; the paper writes W for D and Sigma for Sg
REGION = ('B', 'R', 'Y', 'Sg')
SLICES = ('D', 'C', 'I')
EPS = [0.01, 0.05, 0.1]


def _code(G, atoms):
    c = np.zeros(G.shape[1], np.int64)
    for a in atoms:
        k = ATOMS.index(a); c = c * (int(G[k].max()) + 1) + G[k]
    return c


def survival(Q, lab, ts):
    Qs = sp.csr_matrix(Q); S, dS = {}, {}
    for a in (0, 1):
        A = np.nonzero(lab == a)[0]; K = Qs[A][:, A].tocsr()
        v = np.array(kry.propagate(K, np.ones(len(A)), list(ts), m=40, tol=1e-12))
        S[a] = np.zeros((len(ts), len(lab))); dS[a] = np.zeros_like(S[a])
        S[a][:, A] = v; dS[a][:, A] = np.array([K @ x for x in v])
    return S, dS


def deviation(S, dS, pi, mask, region, frozen=None):
    """Mean relative deviation, at each span, of the region state's exit hazard from the (slice's) exit hazard."""
    fc = np.zeros(len(pi), np.int64) if frozen is None else frozen
    tot = mass = 0.0
    for f in np.unique(fc[mask]):
        m = mask & (fc == f); _, inv = np.unique(region[m], return_inverse=True)
        s = np.stack([np.bincount(inv, weights=pi[m] * row[m]) for row in S])
        d = np.stack([np.bincount(inv, weights=pi[m] * row[m]) for row in dS])
        w = np.maximum(s.sum(1), 1e-300); hbar = -d.sum(1) / w; h = -d / np.maximum(s, 1e-300)
        tot = tot + s.sum(1) * ((s / w[:, None]) * np.abs(h - hbar[:, None])).sum(1) / np.maximum(np.abs(hbar), 1e-300)
        mass = mass + s.sum(1)
    return tot / mass


def earliest(ts, ok, top):
    j = max(k for k in range(len(ts)) if ts[k] <= top * (1 + 1e-12))
    if not ok[j]: return None
    while j > 0 and ok[j - 1]: j -= 1
    return float(ts[j])


def run(n=400):
    """{'tau_hi', 'full', 'slices'}: the lower edge per tolerance, None where the band is empty."""
    Q, G, inf = loop.build(dict(loop.ARMS['design'])); lab = inf['lab']; pi, _ = loop.LA.stationary(Q, check=True)
    unit = json.load(open(outputs('criterion', 'regulator', 'units', 'loopv2_design_B+R+Y+Sg.json')))
    top = {r['eps']: r['tau_hi'] for r in unit['rows']['CR2']}
    ts = np.geomspace(0.01, 62.0, n); S, dS = survival(Q, lab, ts); reg = _code(G, REGION)
    out = dict(region='+'.join(REGION), frozen='+'.join(SLICES), n_spans=n, tau_hi={str(e): top[e] for e in EPS})
    for name, fc in (('full', None), ('slices', _code(G, SLICES))):
        dev = [deviation(S[a], dS[a], pi, lab == a, reg, fc) for a in (0, 1)]; out[name] = {}
        for e in EPS:
            t = [earliest(ts, x <= e, top[e]) for x in dev]
            out[name][str(e)] = None if None in t else max(t)
    return out


if __name__ == '__main__':
    r = run(); print(json.dumps(r, indent=1)); json.dump(r, open(sys.argv[1], 'w'), indent=1)
