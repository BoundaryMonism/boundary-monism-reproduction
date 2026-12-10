"""Three-level deep parametric active inference model of Sandved-Smith et al. (2021),
Neurosci Conscious 2021(2):niab018, vectorized over independent replicas.

Equations and parameters follow the authors' released notebook (three-level cell, Fig. 11
parameters): level 1 perceptual state (standard/deviant), level 2 attentional state
(focused/distracted) whose state sets the level-1 likelihood precision gamma_A1, level 3
meta-awareness state setting the level-2 likelihood precision gamma_A2. Ascending evidence
from level 1 to 2 is the "attentional charge" (Bayesian model reduction over the two inverse
precisions), level 2 to 3 the "meta-awareness charge". Mental action u2 (stay/switch) is
chosen as the argmax of the prior policy probabilities from expected free energy.

Arms (how gamma_A1 / gamma_A2 are applied):
  'code'   : released code: gamma_A1 = 1/beta_A1m[x2], gamma_A2 = 1/beta_A2m[x3]
             (true attentional / meta-awareness state sets the precision).
  'belief' : the version the released code's comments record as earlier
             ("earlier it was betaA1**-1"): gamma_A1 = 1/betaA1 and gamma_A2 = 1/betaA2,
             the agent's prior expected inverse precisions (Bayesian model averages).
Precision-source overrides for level 1 (baselines):
  gamma_mode='working' : as the arm says
  gamma_mode='fixed'   : gamma_A1 held at gamma_fixed (x2 frozen at the matching state)
  gamma_mode='replay'  : gamma_A1[t] (and the candidate's state) taken from a recorded
                         trajectory passed in `replay` (blind surrogate)

Generative process (noisy, not scripted): stimulus s1[t] ~ Bernoulli(p_dev) i.i.d.;
observation o[t] drawn from A_proc(lam) = (1-lam) I + lam * U (U uniform 2x2), i.e.
P(o = s1) = 1 - lam/2. lam = 0 is the released code's noise-free observation;
lam = 0.5 makes the process's likelihood equal the agent's A1 (0.75/0.25).
The intervention changes only the process; the agent's generative model is never touched.
"""
import numpy as np

# ---------------- parameters (released notebook, three-level cell) ----------------
E2 = np.array([0.99, 0.50])
GAMMA_G2 = 2.0
C2 = np.array([2.0, -2.0])
B3 = np.array([[0.9, 0.1], [0.1, 0.9]])            # columns: from-state
B2a = np.array([[0.8, 0.0], [0.2, 1.0]])           # stay
B2b = np.array([[0.0, 1.0], [1.0, 0.0]])           # switch
B1 = np.array([[0.8, 0.2], [0.2, 0.8]])
A1 = np.array([[0.75, 0.25], [0.25, 0.75]])        # rows: outcome, cols: state
BETA_A1M = np.array([0.5, 2.0])                    # inverse precision: focused, distracted
A2 = np.array([[0.65, 0.35], [0.35, 0.65]])
BETA_A2M = np.array([0.5, 2.0])                    # inverse precision: high, low meta-awareness
A3 = np.array([[0.9, 0.1], [0.1, 0.9]])
GAMMA_A3 = 0.1                                     # fixed precision of level-3 direct evidence
LOGA1 = np.log(A1)
LOGA2 = np.log(A2)
LOGA3 = np.log(A3)
H2 = np.array([np.sum(A2[0] * LOGA2[0]), np.sum(A2[1] * LOGA2[1])])  # np.inner(A2,log A2) diag
GAINS = 1.0 / BETA_A1M                              # (2.0, 0.5)


def softmax_rows(X):
    """Released softmax applied to each row of X (N, k): (exp(X)+1e-5)/sum(exp(X)+1e-5)."""
    with np.errstate(divide='ignore', over='ignore'):
        E = np.exp(X) + 1e-5
    return E / E.sum(axis=1, keepdims=True)


def precision_weighted(logA, gamma):
    """softmax_dim2(log(A)*gamma) per replica: gamma (N,) -> (N, 2, 2), columns normalized."""
    E = np.exp(logA[None, :, :] * gamma[:, None, None]) + 1e-5
    return E / E.sum(axis=1, keepdims=True)


def safe_log(x):
    with np.errstate(divide='ignore'):
        return np.log(x)


def charge(onehot_obs, Abar, Xbar, logA, beta_m0):
    """Released 'attentional charge': sum_ij (o_i - Abar_ij) Xbar_j log A_ij, clipped."""
    diff = onehot_obs[:, :, None] - Abar                       # (N,i,j)
    c = np.einsum('nij,nj,ij->n', diff, Xbar, logA)
    return np.where(c > beta_m0, beta_m0 - 1e-5, c)


class Sim:
    """Vectorized simulation of N independent replicas for T steps."""

    def __init__(self, N, arm='code', lam=0.5, p_dev=0.05, gamma_mode='working',
                 gamma_fixed=None, replay=None, x3_mode='markov', x3_script=None,
                 obs_script=None, seed=0, legacy_rng=False, counterfactual=False):
        self.N, self.arm, self.lam, self.p_dev = N, arm, lam, p_dev
        self.gamma_mode, self.gamma_fixed, self.replay = gamma_mode, gamma_fixed, replay
        self.x3_mode, self.x3_script, self.obs_script = x3_mode, x3_script, obs_script
        self.legacy_rng = legacy_rng
        self.counterfactual = counterfactual
        if legacy_rng:
            assert N == 1
            np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        # beliefs (priors for the current step)
        self.X1 = np.tile([0.5, 0.5], (N, 1))
        self.X2 = np.tile([0.5, 0.5], (N, 1))
        self.X3 = np.tile([1.0, 0.0], (N, 1))
        self.x2 = np.zeros(N, dtype=int)
        self.x3 = np.zeros(N, dtype=int)
        if gamma_mode == 'fixed':
            self.x2[:] = 0 if gamma_fixed == GAINS[0] else 1
        if gamma_mode == 'replay' and 'x2' in replay:
            self.x2 = replay['x2'][:, 0].astype(int).copy()
        self.t = 0

    # ---- one step of the agent given an observation vector o (N,) ----
    def _infer(self, o, X1, X2, X3, x2, x3, gA1_override=None):
        N = self.N
        betaA2 = (BETA_A2M[None, :] * np.einsum('ij,nj->ni', A3, X3)).sum(1)
        if self.arm == 'code':
            gA2 = 1.0 / BETA_A2M[x3]
        else:
            gA2 = 1.0 / betaA2
        A2bar = precision_weighted(LOGA2, gA2)
        O2bar = np.eye(2)[x2]
        betaA1 = (BETA_A1M[None, :] * np.einsum('nij,nj->ni', A2bar, X2)).sum(1)
        if gA1_override is not None:
            gA1 = gA1_override
        elif self.arm == 'code':
            gA1 = 1.0 / BETA_A1M[x2]
        else:
            gA1 = 1.0 / betaA1
        A1bar = precision_weighted(LOGA1, gA1)
        O1bar = np.eye(2)[o]
        X1bar = softmax_rows(safe_log(X1) + gA1[:, None] * LOGA1[o, :])
        AtC = charge(O1bar, A1bar, X1bar, LOGA1, BETA_A1M[0])
        betaA1bar = betaA1 - AtC
        ev2 = np.log((BETA_A1M[None, :] - AtC[:, None]) / BETA_A1M[None, :]
                     * (betaA1 / betaA1bar)[:, None])
        X2bar = softmax_rows(safe_log(X2) + gA2[:, None] * LOGA2[x2, :] - ev2)
        MaC = charge(O2bar, A2bar, X2bar, LOGA2, BETA_A2M[0])
        betaA2bar = betaA2 - MaC
        ev3 = np.log((BETA_A2M[None, :] - MaC[:, None]) / BETA_A2M[None, :]
                     * (betaA2 / betaA2bar)[:, None])
        X3bar = softmax_rows(safe_log(X3) + GAMMA_A3 * LOGA3[x3, :] - ev3)
        # policy
        X2a = X2bar @ B2a.T
        X2b = X2bar @ B2b.T
        O2a = X2a @ A2.T
        O2b = X2b @ A2.T
        G = np.stack([(O2a * (np.log(O2a) - C2) - X2a * H2).sum(1),
                      (O2b * (np.log(O2b) - C2) - X2b * H2).sum(1)], axis=1)
        Pi2 = softmax_rows(np.log(E2)[None, :] - GAMMA_G2 * G)
        B2 = B2a[None] * Pi2[:, 0, None, None] + B2b[None] * Pi2[:, 1, None, None]
        u2 = np.argmax(Pi2, axis=1)
        X3n = X3bar @ B3.T
        X2n = np.einsum('nij,nj->ni', B2, X2bar)
        X1n = X1bar @ B1.T
        return dict(gA1=gA1, gA2=gA2, betaA1=betaA1, X1bar=X1bar, X2bar=X2bar, X3bar=X3bar,
                    Pi2=Pi2, G=G, u2=u2, X1n=X1n, X2n=X2n, X3n=X3n, AtC=AtC)

    def step(self):
        N, t = self.N, self.t
        # generative process: stimulus and noisy observation
        if self.obs_script is not None:
            s1 = np.full(N, int(self.obs_script[t]))
            o = s1.copy()
        else:
            s1 = (self.rng.random(N) < self.p_dev).astype(int)
            flip = self.rng.random(N) < self.lam / 2.0
            o = np.where(flip, 1 - s1, s1)
        override = None
        if self.gamma_mode == 'fixed':
            override = np.full(N, float(self.gamma_fixed))
        elif self.gamma_mode == 'replay':
            override = self.replay['gA1'][:, t]
        r = self._infer(o, self.X1, self.X2, self.X3, self.x2, self.x3, override)
        out = dict(s1=s1, o=o, x2=self.x2.copy(), x3=self.x3.copy(), gA1=r['gA1'],
                   gA2=r['gA2'], X1bar=r['X1bar'], X2prior=self.X2.copy(), u2=r['u2'],
                   X2bar=r['X2bar'], X3bar=r['X3bar'], Pi2=r['Pi2'], betaA1=r['betaA1'],
                   X2n=r['X2n'])
        if self.counterfactual:
            rc = self._infer(1 - o, self.X1, self.X2, self.X3, self.x2, self.x3, override)
            out['u2_cf'] = rc['u2']
            out['X2n_cf'] = rc['X2n']
        # transitions
        u2 = r['u2']
        if self.gamma_mode == 'fixed':
            x2n = self.x2.copy()
        elif self.gamma_mode == 'replay' and 'x2' in self.replay:
            x2n = self.replay['x2'][:, t + 1] if t + 1 < self.replay['x2'].shape[1] else self.x2
        else:
            p_focus = np.where(u2 == 0, B2a[0, self.x2], B2b[0, self.x2])
            if self.legacy_rng:
                u = np.array([np.random.random_sample()])
            else:
                u = self.rng.random(N)
            x2n = np.where(u < p_focus, 0, 1)
        if self.x3_mode == 'script':
            x3n = np.full(N, int(self.x3_script[min(t + 1, len(self.x3_script) - 1)]))
        elif self.x3_mode == 'fixed':
            x3n = self.x3.copy()
        else:
            p_high = B3[0, self.x3]
            if self.legacy_rng:
                u3 = np.array([np.random.random_sample()])
            else:
                u3 = self.rng.random(N)
            x3n = np.where(u3 < p_high, 0, 1)
        self.X1, self.X2, self.X3 = r['X1n'], r['X2n'], r['X3n']
        self.x2, self.x3 = x2n, x3n
        self.t += 1
        return out
