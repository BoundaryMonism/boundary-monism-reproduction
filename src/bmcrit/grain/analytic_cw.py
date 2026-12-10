"""Analytic baseline for the ferromagnetic grain. Independent of the criterion engine: it imports
none of the criterion's modules, and it propagates nothing with Pade or uniformization.

The grain: N Ising spins sigma_i = +-1, all-to-all, energy E = -(J / 2N) M^2 with M = sum_i sigma_i (pair coupling
J/N, Curie-Weiss normalization, ordering at beta J = 1), Glauber single-spin flips at rate 1 / (1 + exp(beta dE)).
Every rate depends on the state only through n = number of up spins and the flipped spin's sign, so the chain lumps
exactly onto n in {0, ..., N} (a birth-death chain; Bovier & den Hollander 2015, ch. 13, use the same reduction).
Everything below is computed on that (N + 1)-state chain by symmetric eigendecomposition (the birth-death chain is
reversible, so D^1/2 Q D^-1/2 is symmetric) or by the textbook birth-death sums.

  pi_n          prop. to C(N, n) exp(-beta E(n))
  barrier       beta dF_N = ln max_{n > N/2} pi_n - ln pi_{N/2}  (well to tie level, even N)
  mean field    N g(beta J), g = beta [f(0) - f(m*)], beta f(m) = -beta J m^2 / 2 - s(m), m* = tanh(beta J m*)
  t_L           1 / lambda_1 of the lumped chain (the odd, magnetization mode; it is also the full chain's slowest)
  t_2           1 / lambda_2 of the lumped chain (the next symmetric mode)
  killed        the lumped chain on {n > N/2} killed at n = N/2 (leaving A_+ = reaching the tie): lambda_1^a, lambda_2^a
  t_exit_mfpt   E_{mu_+}[T_{N/2}] by the birth-death sum
  leak(t)       P_{mu_+}(L_t != +), mu_+ = pi restricted to n > N/2 (the restricted ensemble); tie counts as leaving
  eps_pred      1 - exp(-t_set / t_exit), t_exit = 1 / lambda_1^a, t_set = t_mix of the lumped killed chain
                (= 1 / (lambda_2^a - lambda_1^a)); for N = 2, A_+ is one state and t_set is the fastest relaxation
                time 1/2. R14's leading-order reading of tau_hi >= t0.
Usage: python3 -I analytic_cw.py [table]"""
import math, sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln


def glauber(dE, beta):
    x = beta * dE
    return 1.0 / (1.0 + math.exp(x)) if x < 700 else 0.0


def lumped(N, J, T=1.0):
    """Birth-death rates b_n (n -> n+1) and d_n (n -> n-1) and the lumped stationary law."""
    beta = 1.0 / T
    E = lambda n: -(J / (2.0 * N)) * (2 * n - N) ** 2
    b = np.array([(N - n) * glauber(E(n + 1) - E(n), beta) if n < N else 0.0 for n in range(N + 1)])
    d = np.array([n * glauber(E(n - 1) - E(n), beta) if n > 0 else 0.0 for n in range(N + 1)])
    lw = np.array([gammaln(N + 1) - gammaln(n + 1) - gammaln(N - n + 1) - beta * E(n) for n in range(N + 1)])
    pi = np.exp(lw - lw.max()); pi /= pi.sum()
    return b, d, pi, lw


def generator(b, d, lo=0, hi=None):
    """Sub-generator on states lo..hi (exits beyond the range are killing)."""
    hi = len(b) - 1 if hi is None else hi
    n = hi - lo + 1; Q = np.zeros((n, n))
    for i in range(n):
        s = lo + i
        if i + 1 < n: Q[i, i + 1] = b[s]
        if i > 0: Q[i, i - 1] = d[s]
        Q[i, i] = -(b[s] + d[s])
    return Q


def sym_eig(Q, pi):
    """Eigen-decomposition of a reversible (sub-)generator via its pi-symmetrization: returns rates (ascending) and
    the pi-orthonormal right eigenvectors (columns)."""
    s = np.sqrt(pi)
    S = (s[:, None] * Q) / s[None, :]
    S = 0.5 * (S + S.T)
    w, V = np.linalg.eigh(S)
    o = np.argsort(-w)
    return -w[o], V[:, o] / s[:, None]


def g_mf(betaJ):
    """Mean-field (N -> infinity) magnetization m* and barrier per spin g = beta f(0) - beta f(m*), with
    beta f(m) = -beta J m^2 / 2 - s(m) and s the binary entropy in nats (so beta f(0) = -ln 2)."""
    if betaJ <= 1.0: return 0.0, 0.0
    m = brentq(lambda x: x - math.tanh(betaJ * x), 1e-12, 1.0)
    s = -((1 + m) / 2 * math.log((1 + m) / 2) + (1 - m) / 2 * math.log((1 - m) / 2))
    return m, -math.log(2) - (-betaJ * m * m / 2 - s)


def quantities(N, J, T=1.0):
    assert N % 2 == 0, 'even N only (the tie level n = N/2 is the barrier top)'
    beta = 1.0 / T
    b, d, pi, lw = lumped(N, J, T)
    h = N // 2
    out = dict(N=N, J=J, T=T, betaJ=beta * J)
    out['pi_tie'] = float(pi[h]); out['pi_plus'] = float(pi[h + 1:].sum())
    out['barrier'] = float(lw[h + 1:].max() - lw[h])                    # beta dF_N, well to tie
    out['barrier_mass'] = float(math.log(pi[h + 1:].sum() / pi[h]))     # ln pi(A_+) / pi(tie)
    m, g = g_mf(beta * J); out['m_star'] = m; out['g'] = g; out['Ng'] = N * g
    Q = generator(b, d)
    lam, V = sym_eig(Q, pi)
    out['t_L'] = float(1 / lam[1]); out['t_2'] = float(1 / lam[2]) if N >= 2 else float('nan')
    out['Dk_lump'] = float(math.log(lam[2] / lam[1]))                   # upper bound on the full chain's D_k
    # killed chain on A_+ = {h+1..N}
    Qa = generator(b, d, h + 1, N); pa = pi[h + 1:] / pi[h + 1:].sum()
    la_, Va = sym_eig(Qa, pa)
    out['lam1_a'] = float(la_[0]); out['t_exit'] = float(1 / la_[0])
    if len(la_) > 1:
        out['lam2_a'] = float(la_[1]); out['t_mix_lump'] = float(1 / (la_[1] - la_[0])); t_set = out['t_mix_lump']
    else:
        out['lam2_a'] = float('nan'); out['t_mix_lump'] = 0.0
        t_set = 1.0 / max(lam[1:])                                      # 5: fastest relaxation time
    out['t_set'] = float(t_set)
    out['eps_pred'] = float(1 - math.exp(-t_set / out['t_exit']))
    # MFPT from mu_+ to the tie level (birth-death sum)
    tail = np.array([pi[k:].sum() for k in range(N + 1)])
    Ek = np.zeros(N + 1)
    for n in range(h + 1, N + 1):
        Ek[n] = Ek[n - 1] + tail[n] / (pi[n] * d[n])
    out['t_exit_mfpt'] = float((pa * Ek[h + 1:]).sum())
    # leak curve from mu_+ (counts returns; tie counts as leaving)
    mu = np.zeros(N + 1); mu[h + 1:] = pi[h + 1:] / pi[h + 1:].sum()
    ind = np.zeros(N + 1); ind[h + 1:] = 1.0
    a = V.T @ mu                          # <mu/pi, phi_k>_pi
    bvec = V.T @ (pi * ind)               # <1_A, phi_k>_pi
    out['_leak'] = lambda t: float(1 - np.sum(a * bvec * np.exp(-lam * t)))
    out['tau_hi'] = {e: _first_crossing(out['_leak'], e) for e in (0.01, 0.02, 0.05, 0.1, 0.2)}
    # mean-field barrier loss of the 1 | N-1 cut: the N-1 block keeps pair coupling J/N
    m1, g1 = g_mf(beta * J * (N - 1) / N)
    out['cut1_barrier_loss_mf'] = N * g - (N - 1) * g1
    return out


def two_block(N, J, a, T=1.0):
    """The grain lumped onto (n1, n2) = up spins in block 1 (spins 1..a) and block 2 (the rest). Exact for Q (the
    rates depend on the state through n1, n2 and the flipped spin's block and sign), and exact for the cut law of the
    split a | N-a, under which each block's flips are averaged over the other block's pi-marginal (a function of the
    other block's count), so the blocks move independently. Labels: 'M' = sign(2(n1 + n2) - N), 'm1' = sign(2 n1 - a);
    a tie counts as leaving. leak(Qm, label)(t) = P_{mu_+}(L_t != +) with mu_+ = pi restricted to label +, by the
    pi'-symmetrized eigendecomposition of Qm (pi' its own stationary law; both laws are reversible)."""
    beta = 1.0 / T; b = N - a
    st = [(i, j) for i in range(a + 1) for j in range(b + 1)]; pos = {s: k for k, s in enumerate(st)}
    lw = np.array([gammaln(a + 1) - gammaln(i + 1) - gammaln(a - i + 1) + gammaln(b + 1) - gammaln(j + 1)
                   - gammaln(b - j + 1) + beta * J / (2.0 * N) * (2 * (i + j) - N) ** 2 for i, j in st])
    pi = np.exp(lw - lw.max()); pi /= pi.sum()
    n = len(st)

    def rate(i, j, blk, up):
        M = 2 * (i + j) - N
        sgn = 1 if up else -1
        cnt = (i if up else a - i) if blk == 1 else (j if up else b - j)
        return cnt * glauber((2.0 * J / N) * (sgn * M - 1), beta)
    Q = np.zeros((n, n))
    for (i, j), x in pos.items():
        if i > 0: Q[x, pos[(i - 1, j)]] += rate(i, j, 1, True)
        if i < a: Q[x, pos[(i + 1, j)]] += rate(i, j, 1, False)
        if j > 0: Q[x, pos[(i, j - 1)]] += rate(i, j, 2, True)
        if j < b: Q[x, pos[(i, j + 1)]] += rate(i, j, 2, False)
    np.fill_diagonal(Q, -Q.sum(1))
    p1 = np.array([sum(pi[pos[(i, j)]] for j in range(b + 1)) for i in range(a + 1)])
    p2 = np.array([sum(pi[pos[(i, j)]] for i in range(a + 1)) for j in range(b + 1)])
    Qc = np.zeros((n, n))
    for (i, j), x in pos.items():
        if i > 0: Qc[x, pos[(i - 1, j)]] += sum(p2[jj] * rate(i, jj, 1, True) for jj in range(b + 1))
        if i < a: Qc[x, pos[(i + 1, j)]] += sum(p2[jj] * rate(i, jj, 1, False) for jj in range(b + 1))
        if j > 0: Qc[x, pos[(i, j - 1)]] += sum(p1[ii] * rate(ii, j, 2, True) for ii in range(a + 1))
        if j < b: Qc[x, pos[(i, j + 1)]] += sum(p1[ii] * rate(ii, j, 2, False) for ii in range(a + 1))
    np.fill_diagonal(Qc, -Qc.sum(1))
    labs = {'M': np.array([np.sign(2 * (i + j) - N) for i, j in st]),
            'm1': np.array([np.sign(2 * i - a) for i, j in st])}

    def stationary(Qm):
        w, V = np.linalg.eig(Qm.T)
        v = np.abs(V[:, np.argmin(np.abs(w))].real); return v / v.sum()

    def leak(Qm, label):
        p = pi if Qm is Q else stationary(Qm)
        s = np.sqrt(p); S = (s[:, None] * Qm) / s[None, :]
        assert np.abs(S - S.T).max() < 1e-9 * max(1.0, np.abs(S).max()), 'not reversible'
        w, Vs = np.linalg.eigh(0.5 * (S + S.T)); V = Vs / s[:, None]
        ind = (labs[label] > 0).astype(float)
        mu = pi * ind / (pi * ind).sum()          # restricted ensemble of the true law, whatever Qm is
        ca = V.T @ mu; cb = V.T @ (p * ind)
        return lambda t: float(1 - np.sum(ca * cb * np.exp(w * t)))
    return dict(Q=Q, Qcut=Qc, pi=pi, states=st, labels=labs, leak=leak)


def _first_crossing(f, eps):
    hi = 1e-6
    while f(hi) < eps:
        hi *= 2
        if hi > 1e12: return math.inf
    return brentq(lambda t: f(t) - eps, hi / 2 if hi > 1e-6 else 0.0, hi, xtol=1e-14, rtol=1e-14)


def pair_closed_form(J, T=1.0):
    """N = 2 by hand : pair coupling K = J/2. From an aligned state a spin flips at
    u = 1/(1 + e^{2 beta K}), from an anti-aligned state at v = 1/(1 + e^{-2 beta K}); u + v = 1. Modes: M = s1 + s2 at
    rate 2u, s1 - s2 at 2v, s1 s2 (shifted) at 2. D_k = ln(2v / 2u) = beta J; t_L = 1/(2u); t0 = 1/2."""
    beta = 1.0 / T; K = J / 2.0
    u = 1 / (1 + math.exp(2 * beta * K)); v = 1 / (1 + math.exp(-2 * beta * K))
    Z = 2 * math.exp(beta * K) + 2 * math.exp(-beta * K)
    p2 = math.exp(beta * K) / Z
    leak = lambda t: 1 - (p2 + 0.5 * math.exp(-2 * u * t) + (0.5 - p2) * math.exp(-2 * t))
    return dict(u=u, v=v, D_k=math.log(v / u), t_L=1 / (2 * u), t0=0.5, pi_pp=p2, pi_tie=1 - 2 * p2,
                barrier=2 * beta * K, leak=leak,
                tau_hi={e: _first_crossing(leak, e) for e in (0.01, 0.02, 0.05, 0.1, 0.2)})


NS = [2, 4, 6, 8, 10]
JS = [0.1, 0.5, 1.0, 1.5, 2.0, 3.0]


def table():
    print('%3s %4s %7s %7s %6s %7s %9s %9s %8s %7s %9s %9s %10s' % (
        'N', 'J', 'barrier', 'N g', 'pi_tie', 'Dk_lump', 't_L', 't_exit', 't_set', 'eps_pr', 'tau_hi.01', 'tau_hi.2',
        'mfpt/t_ex'))
    for J in JS:
        for N in NS:
            q = quantities(N, J)
            print('%3d %4.1f %7.3f %7.3f %6.3f %7.3f %9.4g %9.4g %8.3g %7.3g %9.4g %9.4g %10.4f' % (
                N, J, q['barrier'], q['Ng'], q['pi_tie'], q['Dk_lump'], q['t_L'], q['t_exit'], q['t_set'],
                q['eps_pred'], q['tau_hi'][0.01], q['tau_hi'][0.2], q['t_exit_mfpt'] / q['t_exit']))


if __name__ == '__main__':
    table()
