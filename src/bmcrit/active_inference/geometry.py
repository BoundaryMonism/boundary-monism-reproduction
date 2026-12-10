"""The geometry worked case on the level-1 record of the Sandved-Smith et al. model.

Stimulus continuum s in [0, 1]: over a presentation of n steps the process emits o_k = 1
("deviant") i.i.d. with probability q(s) = (1 - lam) s + lam/2 (lam = true process noise,
mixed toward uniform as in part b). The level-1 record runs the released update with its
likelihood precision held at the set value gamma for the presentation:
    X1bar_k = softmax(log X1_k + gamma log A1[o_k, :]),  X1_{k+1} = B1 X1bar_k,  X1_1 = (.5, .5)
(released softmax with its 1e-5 floor). The record's response is the final belief
r = X1bar_n[deviant].

(i)  Posterior-belief distance (Rosetta): Fisher-Rao distance on the simplex between the
     level-1 beliefs for s0 and s0 + ds, d = 2 arccos(sum_j sqrt(b_j b'_j)).
     Primary: belief at the mean data (each step's log-likelihood replaced by its expectation
     under q(s)), the categorical analogue of the paper's Section 2.4 computation.
     Secondary: expected belief E[X1bar_n | s] over the observation noise.
(ii) Records' distance (paper, Section 2.4 and A.7): Fisher information J_R(s) of the
     distribution of the record's response r about s, computed exactly by enumerating all 2^n
     sequences and grouping sequences with equal r; local distance sqrt(J_R) ds, and the exact
     Fisher-Rao (Bhattacharyya-angle) distance between p(r|s0) and p(r|s0+ds).
     Variant (ii-b): the record carries Gaussian noise of sd sigma_r on its log-odds,
     downstream of the gain; J_R by quadrature.
     Variant (ii-c): matched discrimination by the record in (ii-b): for each gamma, the lam that
     makes J_R(gamma, lam) equal J_R(1, 0.5), and d_post at that lam.
(iii) Gaussian closed form: x ~ N(s, sigma^2) (J = 1/sigma^2); record = posterior mean with
     assigned evidence precision a = gamma/sigma^2 and prior precision pi0; posterior precision
     P = a + pi0; optional downstream noise sigma_r on the record.
     d_post = FR distance between N(mu(s0), 1/P) and N(mu(s1), 1/P) at mean data
            = 2 sqrt(2) asinh(dmu sqrt(P) / (2 sqrt 2)), dmu = a ds/(a + pi0);
     J_R = c^2/(c^2 sigma^2 + sigma_r^2), c = a/(a + pi0).
Usage: python -m bmcrit.active_inference.geometry <out.json>
"""
import hashlib, json, os, sys, itertools
import numpy as np
from scipy.optimize import brentq
from .model import A1, B1, LOGA1

HERE = os.path.dirname(os.path.abspath(__file__))
N_STEPS = 10
GAMMAS = sorted(set(np.round(np.logspace(-1, 1, 25), 6).tolist() + [0.5, 1.0, 2.0]))
S0S = [0.2, 0.5]
DS = 0.05
LAM = 0.5
SIGMA_R = 0.5


def released_softmax(x):
    e = np.exp(x) + 1e-5
    return e / e.sum(-1, keepdims=True)


SEQS = np.array(list(itertools.product([0, 1], repeat=N_STEPS)))   # (2^n, n)
KCOUNT = SEQS.sum(1)


def record_final(gamma, seqs=SEQS):
    X = np.tile([0.5, 0.5], (len(seqs), 1))
    for k in range(seqs.shape[1]):
        Xbar = released_softmax(np.log(X) + gamma * LOGA1[seqs[:, k], :])
        if k < seqs.shape[1] - 1:
            X = Xbar @ B1.T
    return Xbar[:, 1]


def q_of(s, lam):
    return (1 - lam) * s + lam / 2


def seq_probs(s, lam):
    q = q_of(s, lam)
    return q ** KCOUNT * (1 - q) ** (N_STEPS - KCOUNT)


def seq_score(s, lam):
    q = q_of(s, lam)
    return (KCOUNT - N_STEPS * q) / (q * (1 - q)) * (1 - lam)      # d/ds log P(seq|s)


def group(r, tol_digits):
    key = np.round(r, tol_digits)
    _, inv = np.unique(key, return_inverse=True)
    return inv


import mpmath
mpmath.mp.dps = 80
_MP_CACHE = {}


def group_exact(gamma):
    """Group sequences by the record's final belief computed in 80-digit
    arithmetic (released update and softmax floor), keys at 60 digits, so float64 rounding
    cannot merge distinct records."""
    if gamma in _MP_CACHE:
        return _MP_CACHE[gamma]
    g = mpmath.mpf(gamma)
    lA = [[mpmath.log(mpmath.mpf(A1[i, j])) for j in range(2)] for i in range(2)]
    b = [[mpmath.mpf(B1[i, j]) for j in range(2)] for i in range(2)]
    floor = mpmath.mpf('1e-5')
    keys = []
    for seq in SEQS:
        X = [mpmath.mpf('0.5'), mpmath.mpf('0.5')]
        for k, o in enumerate(seq):
            e = [mpmath.exp(mpmath.log(X[j]) + g * lA[o][j]) + floor for j in range(2)]
            z = e[0] + e[1]
            Xb = [e[0] / z, e[1] / z]
            if k < len(seq) - 1:
                X = [b[0][0] * Xb[0] + b[0][1] * Xb[1], b[1][0] * Xb[0] + b[1][1] * Xb[1]]
        keys.append(mpmath.nstr(Xb[1], 60))
    _, inv = np.unique(np.array(keys), return_inverse=True)
    _MP_CACHE[gamma] = inv
    return inv


def J_record(gamma, s, lam, tol_digits=12):
    inv = group_exact(gamma) if tol_digits == 'exact' else group(record_final(gamma), tol_digits)
    P = seq_probs(s, lam); dP = P * seq_score(s, lam)
    p = np.bincount(inv, P); dp = np.bincount(inv, dP)
    m = p > 0
    return float(np.sum(dp[m] ** 2 / p[m])), int(inv.max() + 1)


def J_data(s, lam):
    q = q_of(s, lam)
    return N_STEPS * (1 - lam) ** 2 / (q * (1 - q))


def fr_record_exact(gamma, s0, s1, lam, tol_digits='exact'):
    inv = group_exact(gamma) if tol_digits == 'exact' else group(record_final(gamma), tol_digits)
    p0 = np.bincount(inv, seq_probs(s0, lam)); p1 = np.bincount(inv, seq_probs(s1, lam))
    return float(2 * np.arccos(min(1.0, np.sum(np.sqrt(p0 * p1)))))


def fr_data_exact(s0, s1, lam):
    p0 = seq_probs(s0, lam); p1 = seq_probs(s1, lam)
    return float(2 * np.arccos(min(1.0, np.sum(np.sqrt(p0 * p1)))))


def belief_meandata(gamma, s, lam):
    q = q_of(s, lam)
    ell = (1 - q) * LOGA1[0, :] + q * LOGA1[1, :]
    X = np.array([0.5, 0.5])
    for k in range(N_STEPS):
        Xbar = released_softmax(np.log(X) + gamma * ell)
        X = Xbar @ B1.T
    return Xbar


def belief_expected(gamma, s, lam):
    r = record_final(gamma)
    P = seq_probs(s, lam)
    p1 = float(np.sum(P * r))
    return np.array([1 - p1, p1])


def fr_cat(b0, b1):
    return float(2 * np.arccos(min(1.0, np.sum(np.sqrt(b0 * b1)))))


def J_record_noisy(gamma, s, lam, sigma_r=SIGMA_R, ngrid=6001):
    r = record_final(gamma)
    L = np.log(r / (1 - r))
    P = seq_probs(s, lam); dP = P * seq_score(s, lam)
    lo, hi = L.min() - 8 * sigma_r, L.max() + 8 * sigma_r
    x = np.linspace(lo, hi, ngrid)
    K = np.exp(-0.5 * ((x[None, :] - L[:, None]) / sigma_r) ** 2) / (sigma_r * np.sqrt(2 * np.pi))
    p = P @ K; dp = dP @ K
    m = p > 1e-300
    return float(np.trapezoid(dp[m] ** 2 / p[m], x[m]))


# ---------------- Gaussian closed form ----------------
def gauss_closed(gamma, ds, sigma=1.0, pi0=0.5, sigma_r=0.0):
    a = gamma / sigma ** 2
    P = a + pi0
    c = a / (a + pi0)
    dmu = c * ds
    d_post = 2 * np.sqrt(2) * np.arcsinh(dmu * np.sqrt(P) / (2 * np.sqrt(2)))
    J = c ** 2 / (c ** 2 * sigma ** 2 + sigma_r ** 2)
    return dict(d_post=float(d_post), d_post_leading=float(a * ds / np.sqrt(a + pi0)),
                J_rec=float(J), d_rec=float(np.sqrt(J) * ds), J_data=1 / sigma ** 2)


def gauss_numeric(gamma, ds, sigma=1.0, pi0=0.5, sigma_r=0.0, s0=0.0):
    """Numerical check: J_R by quadrature of the record's response density; d_post by
    integrating the Fisher-Rao length of the straight path in (mu, sigma_p) is not a geodesic,
    so instead the FR distance is computed from the closed-form geodesic of the hyperbolic
    half-plane: cosh(d/sqrt2) = 1 + ((dmu^2/2) + (s1-s2)^2)/(2 s1 s2) with sigma rescaled."""
    a = gamma / sigma ** 2; P = a + pi0; c = a / (a + pi0)
    v = c ** 2 * sigma ** 2 + sigma_r ** 2
    x = np.linspace(-12 * np.sqrt(v), 12 * np.sqrt(v), 20001)
    f = lambda s: np.exp(-0.5 * (x - c * s) ** 2 / v) / np.sqrt(2 * np.pi * v)
    h = 1e-5
    df = (f(s0 + h) - f(s0 - h)) / (2 * h)
    J = np.trapezoid(df ** 2 / f(s0), x)
    sp = 1 / np.sqrt(P)
    # FR metric ds^2 = (dmu^2 + 2 dsig^2)/sig^2: map to half-plane (u = mu/sqrt2, sig): metric 2(du^2+dsig^2)/sig^2
    u = c * ds / np.sqrt(2)
    d = np.sqrt(2) * np.arccosh(1 + u ** 2 / (2 * sp ** 2))
    return dict(J_rec=float(J), d_post=float(d))


def main(out_path):
    res = dict(config=dict(n_steps=N_STEPS, gammas=GAMMAS, s0s=S0S, ds=DS, lam=LAM, sigma_r=SIGMA_R,
                           start_prior=[0.5, 0.5], B1=B1.tolist(), A1=A1.tolist()),
               categorical={}, gaussian={})
    for s0 in S0S:
        s1 = s0 + DS
        sm = s0 + DS / 2
        rows = []
        for g in GAMMAS:
            Jr, ndist = J_record(g, sm, LAM, tol_digits='exact')
            Jr12, nd12 = J_record(g, sm, LAM, tol_digits=12)
            Jr9, nd9 = J_record(g, sm, LAM, tol_digits=9)
            row = dict(gamma=g, J_rec=Jr, n_distinct=ndist,
                       J_rec_float64_12digits=Jr12, n_distinct_float64_12digits=nd12,
                       J_rec_tol9=Jr9, n_distinct_tol9=nd9,
                       J_data=J_data(sm, LAM),
                       d_rec_local=float(np.sqrt(Jr) * DS),
                       d_rec_exact=fr_record_exact(g, s0, s1, LAM),
                       d_data_exact=fr_data_exact(s0, s1, LAM),
                       d_post_meandata=fr_cat(belief_meandata(g, s0, LAM), belief_meandata(g, s1, LAM)),
                       d_post_expected=fr_cat(belief_expected(g, s0, LAM), belief_expected(g, s1, LAM)),
                       J_rec_noisy=J_record_noisy(g, sm, LAM))
            rows.append(row)
        # (ii-c) matched discrimination by the noisy record
        target = J_record_noisy(1.0, sm, 0.5)
        for row in rows:
            g = row['gamma']
            fz = lambda lam: J_record_noisy(g, sm, lam) - target
            lam_star = None
            try:
                if fz(0.0) >= 0 and fz(0.95) <= 0:
                    lam_star = brentq(fz, 0.0, 0.95, xtol=1e-6)
            except ValueError:
                lam_star = None
            row['lam_matched_noisy'] = lam_star
            row['d_post_meandata_at_matched'] = (None if lam_star is None else
                fr_cat(belief_meandata(g, s0, lam_star), belief_meandata(g, s1, lam_star)))
        res['categorical'][str(s0)] = rows
    for pi0 in (0.0, 0.5):
        for sr in (0.0, SIGMA_R):
            key = f'pi0={pi0},sigma_r={sr}'
            res['gaussian'][key] = []
            for g in GAMMAS:
                cl = gauss_closed(g, 0.1, pi0=pi0, sigma_r=sr)
                nu = gauss_numeric(g, 0.1, pi0=pi0, sigma_r=sr)
                res['gaussian'][key].append(dict(gamma=g, **cl, J_rec_numeric=nu['J_rec'],
                                                 d_post_numeric=nu['d_post']))
    res['sha256'] = {f: hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest()
                     for f in ('model.py', 'geometry.py')}
    if out_path: json.dump(res, open(out_path, 'w'), indent=1)
    return res


if __name__ == '__main__':
    main(sys.argv[1])
