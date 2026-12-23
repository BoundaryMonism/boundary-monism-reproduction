"""Published learning rules ported into Sigma's place in the regulator's world.

Each port: Sigma is one atom with L levels of the rule's own state theta (levels placed so that the rule's own gain map
gives L log-spaced gains from K_lo to K_hi, the range shared by every port and by the regulator's design). At each refresh of
the reading atom Y (y -> y'), the rule's update is applied to the current level's theta with the readings available on
the chain (y and y'), the result is clipped to the support [theta(K_lo), theta(K_hi)] and mapped to the two levels
around it by stochastic rounding in theta, so the expected step in theta equals the rule's step. The kernel
KER[c, s, j, k, t] = P(level t | level s, y = gy[j], y' = gy[k], regime c) is what the chain uses; for every rule it is
the same in both regimes (Sigma does not read C).

Time scaling (declared): the source study applied each rule at its own sample rate (rate_r8); here a refresh is one sample, and the
per-sample learning rate is that study's times rate_r8 / ry, so each rule keeps that study's memory in world time units.
Noise correspondence (declared): the source study's maps are written in the continuous noise intensity rho; the regulator's gains are
sqrt(q / rho) with rho the variance of one draw of Y, so a rule's estimate of the per-draw variance of Y stands where that study
had rho (its per-trial variance rho * rate_r8 corresponds to the per-draw variance).
"""
import os, json, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RD = json.load(open(os.path.join(HERE, 'rules_design.json')))
PORTS = ['bog', 'sh', 'rb', 'aif', 'hgf']          # chain ports; 'pd' runs on the declared fallback (section 3.6)


def n_levels(name, rd=RD):
    return int(rd.get('levels_by_rule', {}).get(name, rd['levels']))


def gains(rd=RD, name=None):
    L = n_levels(name, rd) if name else rd['levels']
    return np.exp(np.linspace(math.log(rd['K_lo']), math.log(rd['K_hi']), L))


class Rule:
    """theta <-> ln K map, update f(theta, y, y'), clip support. Subclasses define lnK, theta_of_lnK, step."""
    name = None
    uses_prev = False

    def __init__(self, rd=RD, ry=None):
        self.rd = rd; self.ry = float(ry or rd['ry']); self.p = rd[self.name]
        self.Ks = gains(rd, self.name); self.theta = np.array([self.theta_of_lnK(math.log(k)) for k in self.Ks])
        self.lo, self.hi = float(min(self.theta)), float(max(self.theta))

    def clip(self, th): return np.clip(th, self.lo, self.hi)

    def K(self, th): return np.clip(np.exp(self.lnK(th)), self.rd['K_lo'], self.rd['K_hi'])


class Bogacz(Rule):
    """Bogacz (2017) eq. 17 in log precision l = -ln Sigma_u, in the form 'log' (
    section 3): l <- clip(l + (eta/2)(1 - e^l D^2/2)), D the difference of two readings. Here D = y' - y, Y's new and
    previous values. Gain map (the source study's construction): K = sqrt(qhat(l) e^l), ln qhat log-linear in l through (l_n, q_n) and
    (l_c, q_c), l_C = -ln rho_C; support [l_n, l_c] gives K in [0.01, 7.07]."""
    name = 'bog'; uses_prev = True

    def __init__(self, *a, **k):
        p = (k.get('rd') or RD)['bog']
        self.ln_, self.lc_ = -math.log(p['rho_n']), -math.log(p['rho_c'])
        self.slope = (math.log(p['q_c']) - math.log(p['q_n'])) / (self.lc_ - self.ln_)
        super().__init__(*a, **k)
        self.eta = self.p['eta_r8'] * self.p['rate_r8'] / self.ry

    def lnK(self, l): return 0.5 * (math.log(self.p['q_n']) + self.slope * (np.asarray(l) - self.ln_) + np.asarray(l))

    def theta_of_lnK(self, lk): return (2 * lk - math.log(self.p['q_n']) + self.slope * self.ln_) / (1 + self.slope)

    def step(self, th, y, y2):
        D = np.asarray(y2) - np.asarray(y)
        return self.clip(th + 0.5 * self.eta * (1 - np.exp(th) * D * D / 2))


class SageHusa(Rule):
    """Sage-Husa reading-noise estimate (arXiv 2605.18704 eqs. 12, 14, 16 as written for the port),
    the R-only variant (the primary variant): R <- (1 - d) R + d (nu^2 - P-), nu the innovation (the strain reading y': R's
    prediction of the strain is 0), P- the scalar filter's steady-state prior variance given (Qhat/ry, R) (the chain
    construction), d = (1 - b) * rate_r8 / ry. A raw update <= 0 goes to the support's lower end. Gain: the
    filter's Kalman-Bucy gain K = sqrt(Qhat / R) (noise correspondence). theta = R; levels log-spaced in R."""
    name = 'sh'

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.d = (1 - self.p['b_r8']) * self.p['rate_r8'] / self.ry; self.v = self.p['Qhat'] / self.ry

    def lnK(self, R): return 0.5 * (math.log(self.p['Qhat']) - np.log(np.asarray(R)))

    def theta_of_lnK(self, lk): return self.p['Qhat'] * math.exp(-2 * lk)

    def step(self, th, y, y2):
        th = np.asarray(th, float); v = self.v
        Pm = 0.5 * (v + np.sqrt(v * v + 4 * v * th))
        raw = (1 - self.d) * th + self.d * (np.asarray(y2) ** 2 - Pm)
        return self.clip(np.where(raw <= 0, self.lo, raw))


class RaoBallard(Rule):
    """Rao-Ballard network with learned input precision : Bogacz (2017) eq. 55 for a scalar
    error in log precision, lam <- lam + (alpha/2)(1 - e^lam e^2), e the sample's error (the reading y': the prediction
    of the strain is 0). Gain K = k1 e^lam (precision-weighted bottom-up error; noise correspondence). Level 2 (phi_2) is
    dropped: it enters R only through a leak, and R's rule is fixed in the regulator (declared reduction)."""
    name = 'rb'

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.alpha = self.p['alpha_r8'] * self.p['rate_r8'] / self.ry

    def lnK(self, l): return math.log(self.p['k1']) + np.asarray(l)

    def theta_of_lnK(self, lk): return lk - math.log(self.p['k1'])

    def step(self, th, y, y2):
        e = np.asarray(y2); return self.clip(th + 0.5 * self.alpha * (1 - np.exp(th) * e * e))


class AIF(Rule):
    """Active inference: Feldman & Friston (2010) eq. 19, the precision dynamics of generalized predictive coding,
    mu' = mu'', mu''' = -1/2 eps^T Omega_g Pi eps + 1/2 tr(Omega_g) - Pi^(g) mu^(g) - kappa mu'^(g), for one sensory
    log-precision g with Pi = e^g (eq. 17). Overdamped reduction (kappa large; kappa = N samples in their scheme): the
    momentum is at its quasi-steady value and one sample moves g by (1/kappa) times the force:
    g <- g + a (1/2 (1 - e^g eps^2) - Pi_g (g - eta_g)), eps = y'. a = 1/kappa per sample = RB's alpha (time-scaled);
    hyperprior mean eta_g = the support's midpoint, prior sd = half the support's width. Gain K = k1 e^g (the
    precision-weighted prediction error drives the state; same constant as RB)."""
    name = 'aif'

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.a = self.p['alpha_r8'] * self.p['rate_r8'] / self.ry
        self.eta_g = 0.5 * (self.lo + self.hi); hw = 0.5 * (self.hi - self.lo) * self.p['prior_sd_over_halfwidth']
        self.Pi_g = 1.0 / hw ** 2

    def lnK(self, g): return math.log(self.p['k1']) + np.asarray(g)

    def theta_of_lnK(self, lk): return lk - math.log(self.p['k1'])

    def step(self, th, y, y2):
        e = np.asarray(y2); th = np.asarray(th, float)
        return self.clip(th + self.a * (0.5 * (1 - np.exp(th) * e * e) - self.Pi_g * (th - self.eta_g)))


class HGF(Rule):
    """Two-level HGF with fixed believed input noise (Mathys et al. 2014 eqs. 9-14). Sigma = mu2. Level 1 at
    its steady state given mu2 (Pilot A's construction); the volatility parent's prior precision held at pi*(mu2), the
    fixed point of its expected update (Pilot B's declared reduction); the posterior precision of the trial is the
    published one and sets the step; a posterior <= 0 leaves mu2 unchanged. delta_u = y' (mu1 is the counter-push).
    t = 1/ry; believed per-draw variance rhohat (noise correspondence). Gain K = sqrt(exp(kappa mu2 + omega1)/rhohat)."""
    name = 'hgf'

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.t = 1.0 / self.ry

    def lnK(self, m): p = self.p; return 0.5 * (p['kappa'] * np.asarray(m) + p['omega1'] - math.log(p['rhohat']))

    def theta_of_lnK(self, lk): p = self.p; return (2 * lk + math.log(p['rhohat']) - p['omega1']) / p['kappa']

    def level1(self, m):
        p = self.p; v1 = self.t * np.exp(p['kappa'] * np.asarray(m, float) + p['omega1']); s = p['rhohat']
        Pm = 0.5 * (v1 + np.sqrt(v1 * v1 + 4 * v1 * s)); pih1 = 1 / Pm; g1 = v1 * pih1
        return v1, pih1, g1

    def pistar(self, m):
        _, _, g1 = self.level1(m); a = 0.5 * (self.p['kappa'] * g1) ** 2; b = self.t * math.exp(self.p['omega2'])
        return a / 2 + np.sqrt(a * a / 4 + a / b)

    def step(self, th, y, y2):
        p = self.p; kap = p['kappa']; th = np.asarray(th, float); u = np.asarray(y2, float)
        v1, pih1, g1 = self.level1(th); piu = 1 / p['rhohat']; pi1 = pih1 + piu
        dmu1 = (piu / pi1) * u; d1 = (1 / pi1 + dmu1 ** 2) * pih1 - 1
        pih2 = 1 / (1 / self.pistar(th) + self.t * math.exp(p['omega2']))
        pi2 = pih2 + 0.5 * (kap * g1) ** 2 + (kap * g1) ** 2 * d1 - 0.5 * kap ** 2 * g1 * d1
        new = np.where(pi2 > 0, th + 0.5 * kap * g1 * d1 / np.where(pi2 > 0, pi2, 1.0), th)
        return self.clip(new)


RULES = {'bog': Bogacz, 'sh': SageHusa, 'rb': RaoBallard, 'aif': AIF, 'hgf': HGF}


def make(name, rd=RD, ry=None): return RULES[name](rd=rd, ry=ry)


def round_to_levels(theta_lv, target):
    """stochastic rounding of target (array) onto the monotone level values theta_lv: returns (lo_idx, hi_idx, p_hi)
    with E[theta] = target for targets inside the levels' range (targets are clipped to it before)."""
    th = np.asarray(theta_lv, float); order = np.argsort(th); ths = th[order]
    t = np.clip(np.asarray(target, float), ths[0], ths[-1])
    j = np.clip(np.searchsorted(ths, t, side='right') - 1, 0, len(ths) - 2)
    p = (t - ths[j]) / (ths[j + 1] - ths[j]); p = np.clip(p, 0.0, 1.0)
    return order[j], order[j + 1], p


def kernel(rule, gy):
    """KER[c, s, j, k, t] for the rule (identical in both regimes)."""
    L = len(rule.theta); ny = len(gy); K = np.zeros((L, ny, ny, L))
    for s in range(L):
        for j in range(ny):
            tgt = rule.step(np.full(ny, rule.theta[s]), np.full(ny, gy[j]), gy)
            lo, hi, p = round_to_levels(rule.theta, tgt)
            for k in range(ny):
                K[s, j, k, lo[k]] += 1 - p[k]; K[s, j, k, hi[k]] += p[k]
    return np.stack([K, K])


def design_kernel(P, gy):
    """The regulator's own rule ('read') written as a kernel, for the equality test against model.build."""
    nS = len(P['Ks']); ny = len(gy); K = np.zeros((nS, ny, ny, nS))
    for s in range(nS):
        for j in range(ny):
            for k in range(ny):
                if abs(gy[k] - gy[j]) > P['c']: K[s, j, k, min(s + 1, nS - 1)] += 1
                else:
                    K[s, j, k, max(s - 1, 0)] += P['qd']; K[s, j, k, s] += 1 - P['qd']
    return np.stack([K, K])


def yblind_kernel(KER, pi, G, P, gy, ydist):
    """Baseline B surrogate: per regime and level, the rule's kernel averaged over (y, y') under the law in force pi
    (states with I = 1), so Sigma steps at refreshes with the rule's per-regime transition probabilities but reads
    neither Y's value nor its draw (rate-matched oracle of the rule)."""
    gd, gx, gyy = None, None, gy
    NX = int(G[0].max())
    from ..regulator import model as M
    _, gx, _ = M.grids(P)
    x = np.where(G[0] == NX, 0.0, gx[np.minimum(G[0], NX - 1)])
    pY = ydist(x, np.array(P['rn'])[G[3]], gy)
    L = KER.shape[1]; out = np.zeros_like(KER)
    for c in (0, 1):
        for s in range(L):
            m = (G[3] == c) & (G[5] == 1) & (G[4] == s)
            w = pi[m]
            if w.sum() <= 0:
                out[c, s, :, :, s] = 1.0; continue
            W = np.zeros((len(gy), len(gy)))
            np.add.at(W, G[6][m], w[:, None] * pY[m])
            W /= W.sum()
            row = np.einsum('jk,jkt->t', W, KER[c, s])
            out[c, s] = row[None, None, :]
    return out
