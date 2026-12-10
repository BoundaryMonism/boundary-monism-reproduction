"""Equivalence bound and sample size for the lead prediction (similarity at
matched discrimination), by simulation of a linked difference-scaling design.

Why linked. MLDS fixes a scale only up to a shift and a multiplication by the
decision noise (Knoblauch & Maloney 2008, "standard scales"). Scales fitted
separately per condition therefore cannot show a uniform stretch of every
distance in one condition, which is what the posterior-precision reading of
confidence predicts; their noise-unit range drifts from session to session
(the fit of the example data: one observer's ln range has a test-retest SD of 0.33 across
three days, against a sampling SD near 0.15). The design here adds cross
trials that compare a difference shown in one condition with a difference
shown in the other, so both conditions' distances meet one decision noise.

Model per observer. Ten stimuli per condition with a shared shape (the
discrimination of corresponding pairs is matched, so under the records'
geometry the two conditions' scales coincide). Within-condition quadruples:
eta = s_c * (psi_d - psi_c - psi_b + psi_a), condition c = 1, 2, each with its
own noise-unit scale s_c. Cross trials: a pair (a, b) from condition 1 against
a pair (c, d) from condition 2, response "the condition-2 pair differs more":
eta = g * (k * (psi_d - psi_c) - (psi_b - psi_a)) + beta, where k is the
stretch of condition 2's distances against condition 1's and beta a constant
preference for the condition-2 pair (a location or cue bias). The outcome is
ln k. Fitted by maximum likelihood, every parameter free.

Truth for the power runs: the records' geometry, ln k = 0; shape from the
published kk data (MLDS package), range R in noise units, beta = 0.2.

Sample size: two one-sided tests on the mean of per-observer ln k, alpha 0.05
each side, true mean 0, per-observer SD sqrt(sd_est^2 + tau^2), where tau is
the SD of residual mismatch in discrimination between conditions (each
observer's matching error), a declared sensitivity parameter.

Run: python -m bmcrit.designs.power  ->  runs/designs/power.json
The stored result of the published run is outputs/self-record/designs/power.json. The fit of the example data
(mlds_fit.json) is stored with it.
"""
import json, os, itertools
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, t as tdist

from ..paths import outputs, run_dir

FIT = json.load(open(outputs("self-record", "designs", "mlds_fit.json")))

P = 10
# shape: published kk scale (11 levels) interpolated to 10 levels, normalized to [0, 1]
kk = np.array(FIT["kk_all"]["psi"])
SHAPE = np.interp(np.linspace(0, 1, P), np.linspace(0, 1, len(kk)), kk / kk[-1])

QUADS = np.array(list(itertools.combinations(range(P), 4)))          # 210, a<b<c<d
PAIRS = np.array(list(itertools.combinations(range(P), 2)))          # 45


def make_design(n_within_reps, n_cross, rng):
    w = np.repeat(QUADS, n_within_reps, axis=0)
    # cross trials: random pair from each condition, excluding pairs whose
    # distance ratio is extreme (they carry almost no information)
    cand = []
    for i, j in itertools.product(range(len(PAIRS)), repeat=2):
        d1 = SHAPE[PAIRS[i][1]] - SHAPE[PAIRS[i][0]]
        d2 = SHAPE[PAIRS[j][1]] - SHAPE[PAIRS[j][0]]
        if d1 > 0 and d2 > 0 and 0.5 <= d2 / d1 <= 2.0:
            cand.append((i, j))
    cand = np.array(cand)
    pick = cand[rng.integers(0, len(cand), n_cross)]
    return w, PAIRS[pick[:, 0]], PAIRS[pick[:, 1]]


def unpack(th):
    psi = np.concatenate([[0.0], th[:P - 2], [1.0]])
    s1, s2, g = np.exp(th[P - 2:P + 1])
    lnk, beta = th[P + 1], th[P + 2]
    return psi, s1, s2, g, lnk, beta


def etas(th, w, x1, x2):
    psi, s1, s2, g, lnk, beta = unpack(th)
    dw = psi[w[:, 3]] - psi[w[:, 2]] - psi[w[:, 1]] + psi[w[:, 0]]
    d1 = psi[x1[:, 1]] - psi[x1[:, 0]]
    d2 = psi[x2[:, 1]] - psi[x2[:, 0]]
    return s1 * dw, s2 * dw, g * (np.exp(lnk) * d2 - d1) + beta


def simulate(th, w, x1, x2, rng):
    e1, e2, ex = etas(th, w, x1, x2)
    return [(rng.random(len(e)) < norm.cdf(e)).astype(float) for e in (e1, e2, ex)]


def nll(th, w, x1, x2, y1, y2, yx):
    out = 0.0
    for e, y in zip(etas(th, w, x1, x2), (y1, y2, yx)):
        s = 2 * y - 1
        out -= np.sum(norm.logcdf(s * e))
    return out


def fit(th0, w, x1, x2, ys):
    res = minimize(nll, th0, args=(w, x1, x2) + tuple(ys), method="L-BFGS-B")
    return res.x


def sd_lnk(R, n_within_reps, n_cross, n_obs=200, seed=0, beta=0.2):
    rng = np.random.default_rng(seed)
    th_true = np.concatenate([SHAPE[1:-1], np.log([R, R, R]), [0.0, beta]])
    est = []
    for _ in range(n_obs):
        w, x1, x2 = make_design(n_within_reps, n_cross, rng)
        ys = simulate(th_true, w, x1, x2, rng)
        th = fit(th_true, w, x1, x2, ys)
        est.append(unpack(th)[4])
    est = np.array(est)
    return float(np.mean(est)), float(np.std(est, ddof=1))


def tost_power(N, sd, delta, alpha=0.05, sims=200000, seed=1):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, sd / np.sqrt(N), sims)
    s = sd * np.sqrt(rng.chisquare(N - 1, sims) / (N - 1))
    se = s / np.sqrt(N)
    tc = tdist.ppf(1 - alpha, N - 1)
    return float(np.mean(((m + delta) / se > tc) & ((m - delta) / se < -tc)))


def n_for(sd, delta, target=0.9):
    for N in range(4, 2000):
        if tost_power(N, sd, delta) >= target:
            return N
    return None


def main():
    out = {"shape": SHAPE.tolist(), "designs": []}
    designs = [  # (within repetitions per condition, cross trials)
        (1, 420),   # 210 + 210 + 420 = 840 trials
        (2, 840),   # 1680 trials
    ]
    for R in (5.0, 9.0):
        for reps, nx in designs:
            mean, sd = sd_lnk(R, reps, nx)
            row = {"R": R, "within_reps": reps, "cross": nx, "trials": 2 * 210 * reps + nx,
                   "mean_lnk": mean, "sd_est": sd, "N": {}}
            for tau in (0.0, 0.05, 0.10):
                tot = float(np.sqrt(sd ** 2 + tau ** 2))
                for dname, delta in (("1.05", np.log(1.05)), ("1.10", np.log(1.10)),
                                     ("1.15", np.log(1.15)), ("1.20", np.log(1.20))):
                    row["N"][f"tau={tau:.2f},bound={dname}"] = {
                        "sd_total": tot, "N90": n_for(tot, delta, 0.9), "N80": n_for(tot, delta, 0.8)}
            out["designs"].append(row)
            print(json.dumps({k: row[k] for k in ("R", "trials", "mean_lnk", "sd_est")}))
            for k, v in row["N"].items():
                if "1.10" in k or "1.20" in k:
                    print("   ", k, v)
    os.makedirs(run_dir("designs"), exist_ok=True)
    with open(os.path.join(run_dir("designs"), "power.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
