"""The similarity design of the self-record paper (Appendix E.2), extending power.py.

1. Location and order terms. Cross trials show one pair at each of two locations in two successive intervals.
   The fitted model adds a location bias and an order bias to the condition preference; the truth carries
   biases of 0.2 on each. Output: mean and SD of the estimated ln k per observer.
2. Fallback design. When the two conditions cannot share a trial, each condition's block compares its pairs
   with a common reference pair set shown at baseline; ln k = ln k_2 - ln k_1, each k_c fitted with its own
   decision noise and preference. Same trial count as the linked design.
3. Trial cost of the two per-observer measurements the contrast needs:
   (a) the discrimination ratio between conditions: SD of ln threshold from a 2AFC method-of-constant-stimuli
       fit with n trials per condition, so tau = sqrt(2) * SD;
   (b) the precision check: SD of the log ratio of prior-induced criterion shifts between conditions, with
       n biased trials per condition and prior direction (75/25 prior, d' = 1.2), whose ratio estimates the
       ratio of assigned precisions at matched d'.
4. The precision ratio a 10% change in Fisher-Rao distance needs, for two means k posterior standard deviations
   apart (fisher_rao_ratio).
Run: python -m bmcrit.designs.similarity -> runs/designs/similarity.json
The stored result of the published run is outputs/self-record/designs/similarity.json."""
import json, os, itertools
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.stats import norm

from . import power as pw
from ..paths import run_dir

P, SHAPE = pw.P, pw.SHAPE


# ---------- 1. location and order terms on the linked design ----------
def etas_lo(th, w, x1, x2, loc, order):
    psi = np.concatenate([[0.0], th[:P - 2], [1.0]])
    s1, s2, g = np.exp(th[P - 2:P + 1])
    lnk, beta, bl, bo = th[P + 1:P + 5]
    dw = psi[w[:, 3]] - psi[w[:, 2]] - psi[w[:, 1]] + psi[w[:, 0]]
    d1 = psi[x1[:, 1]] - psi[x1[:, 0]]
    d2 = psi[x2[:, 1]] - psi[x2[:, 0]]
    # loc, order = +1 when the condition-2 pair is at the right location / in the second interval
    return s1 * dw, s2 * dw, g * (np.exp(lnk) * d2 - d1) + beta + bl * loc + bo * order


def nll_lo(th, w, x1, x2, loc, order, ys):
    out = 0.0
    for e, y in zip(etas_lo(th, w, x1, x2, loc, order), ys):
        out -= np.sum(norm.logcdf((2 * y - 1) * e))
    return out


def run_lo(R=5.0, n_obs=200, seed=11, b=(0.2, 0.2, 0.2), fit_terms=True):
    rng = np.random.default_rng(seed)
    th_true = np.concatenate([SHAPE[1:-1], np.log([R, R, R]), [0.0, *b]])
    est = []
    for _ in range(n_obs):
        w, x1, x2 = pw.make_design(1, 420, rng)
        loc = rng.choice([-1.0, 1.0], len(x1)); order = rng.choice([-1.0, 1.0], len(x1))
        ys = [(rng.random(len(e)) < norm.cdf(e)).astype(float) for e in etas_lo(th_true, w, x1, x2, loc, order)]
        th0 = th_true.copy()
        if fit_terms:
            th = minimize(nll_lo, th0, args=(w, x1, x2, loc, order, ys), method='L-BFGS-B').x
        else:  # omit the location and order terms from the fit
            bnd = [(None, None)] * (P + 3) + [(0, 0), (0, 0)]
            th0[-2:] = 0
            th = minimize(nll_lo, th0, args=(w, x1, x2, loc, order, ys), method='L-BFGS-B', bounds=bnd).x
        est.append(th[P + 1])
    est = np.array(est)
    return float(est.mean()), float(est.std(ddof=1))


# ---------- 2. fallback: common reference pair per condition ----------
def run_fallback(R=5.0, n_obs=200, seed=12):
    """Within-condition quadruples (210 per condition) plus 210 reference trials per condition comparing a
    condition pair with a baseline reference pair: 840 trials, as in the linked design."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_obs):
        lnks = []
        for c in range(2):
            w, xr, xc = pw.make_design(1, 210, rng)  # xr: reference pairs (baseline), xc: condition pairs
            th_true = np.concatenate([SHAPE[1:-1], np.log([R, R]), [0.0, 0.2]])

            def eta(th):
                psi = np.concatenate([[0.0], th[:P - 2], [1.0]])
                s, g = np.exp(th[P - 2:P])
                lnk, beta = th[P], th[P + 1]
                dw = psi[w[:, 3]] - psi[w[:, 2]] - psi[w[:, 1]] + psi[w[:, 0]]
                dr = psi[xr[:, 1]] - psi[xr[:, 0]]; dc = psi[xc[:, 1]] - psi[xc[:, 0]]
                return s * dw, g * (np.exp(lnk) * dc - dr) + beta
            ys = [(rng.random(len(e)) < norm.cdf(e)).astype(float) for e in eta(th_true)]
            f = lambda th: -sum(np.sum(norm.logcdf((2 * y - 1) * e)) for e, y in zip(eta(th), ys))
            lnks.append(minimize(f, th_true, method='L-BFGS-B').x[P])
        out.append(lnks[1] - lnks[0])
    out = np.array(out)
    return float(out.mean()), float(out.std(ddof=1))


# ---------- 3a. discrimination threshold from constant stimuli ----------
def sd_ln_threshold(n, sims=2000, seed=13):
    """2AFC, probit psychometric p = 0.5 + 0.5*Phi((ln x - ln t)/s) ... fit ln t and s by ML; 7 levels spaced
    over +-0.6 in ln units around the threshold, slope s = 0.3."""
    rng = np.random.default_rng(seed)
    lv = np.linspace(-0.6, 0.6, 7); s_true = 0.3
    per = n // len(lv)
    est = []
    for _ in range(sims):
        k = rng.binomial(per, 0.5 + 0.5 * norm.cdf(lv / s_true))
        def f(th):
            p = np.clip(0.5 + 0.5 * norm.cdf((lv - th[0]) / np.exp(th[1])), 1e-6, 1 - 1e-6)
            return -np.sum(k * np.log(p) + (per - k) * np.log(1 - p))
        est.append(minimize(f, [0.0, np.log(s_true)], method='Nelder-Mead').x[0])
    return float(np.std(est, ddof=1))


# ---------- 3b. precision check from prior-induced criterion shifts ----------
def sd_ln_shift_ratio(n, ratio=1.21, dprime=1.2, sims=4000, seed=14):
    """Two conditions at matched d'. Prior 75/25 cued on each trial; n biased trials per condition and prior
    direction. A Bayesian observer assigning precision pi_c to its evidence places its criterion at
    ln(3)/(d_b) in units of its believed noise, so the measured criterion shift scales as 1/pi_c at matched true
    d'. Condition 1 assigns the true precision, condition 2 'ratio' times it. Returns the mean and SD of
    ln(shift_1 / shift_2), whose truth is ln(ratio)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(sims):
        lr = []
        for c, pi in ((0, 1.0), (1, ratio)):
            shifts = []
            for prior in (+1, -1):
                crit = -prior * np.log(3) / (dprime * pi)  # criterion on the evidence axis, true SD 1
                stim = rng.choice([-1, 1], n, p=[0.5 - 0.25 * prior, 0.5 + 0.25 * prior])
                x = stim * dprime / 2 + rng.normal(0, 1, n)
                resp = x > crit
                H = (np.sum(resp & (stim == 1)) + 0.5) / (np.sum(stim == 1) + 1)
                F = (np.sum(resp & (stim == -1)) + 0.5) / (np.sum(stim == -1) + 1)
                shifts.append(-(norm.ppf(H) + norm.ppf(F)) / 2)
            lr.append(shifts[1] - shifts[0])  # bias index
        if lr[0] > 0 and lr[1] > 0:
            out.append(np.log(lr[0] / lr[1]))
    out = np.array(out)
    return float(out.mean()), float(out.std(ddof=1)), len(out) / sims


# ---------- 4. Fisher-Rao distance ----------
def fisher_rao_ratio(k, change=1.1):
    """Precision ratio r at which the Fisher-Rao distance between N(-m, s^2/r) and N(m, s^2/r), in the full Gaussian
    family, is 'change' times its value at r = 1, for means k standard deviations apart at r = 1. Tends to
    change^2 = 1.21 as k -> 0."""
    d = lambda r: np.sqrt(2) * np.arccosh(1 + k * k * r / 4)
    return float(brentq(lambda r: d(r) / d(1.0) - change, 1.0, 10.0))


def main():
    res = {}
    m, s = run_lo(fit_terms=True); res['linked_with_location_order_terms'] = {'mean_lnk': m, 'sd_lnk': s}
    print('linked, terms fitted', m, s)
    m, s = run_lo(fit_terms=False); res['linked_terms_omitted_true_bias_0.2'] = {'mean_lnk': m, 'sd_lnk': s}
    print('linked, terms omitted', m, s)
    m, s = run_fallback(); res['fallback_reference_pair'] = {'mean_lnk': m, 'sd_lnk': s}
    print('fallback', m, s)
    res['N_tost_90'] = {}
    for name in ('linked_with_location_order_terms', 'fallback_reference_pair'):
        for tau in (0.10, 0.15):
            tot = float(np.sqrt(res[name]['sd_lnk'] ** 2 + tau ** 2))
            res['N_tost_90'][f'{name},tau={tau:.2f}'] = {'sd_total': tot, 'N90': pw.n_for(tot, np.log(1.10), 0.9)}
    print(res['N_tost_90'])
    res['threshold_sd_ln'] = {str(n): sd_ln_threshold(n) for n in (140, 210, 280, 420)}
    print('threshold', res['threshold_sd_ln'])
    res['precision_check'] = {str(n): sd_ln_shift_ratio(n) for n in (100, 200, 400)}
    print('precision check', res['precision_check'])
    os.makedirs(run_dir('designs'), exist_ok=True)
    json.dump(res, open(os.path.join(run_dir('designs'), 'similarity.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
