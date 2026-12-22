"""The record's quality space when the model's boundary is one window of the record.

The history outside the joint record (R with the self-record Sigma) over a window of length W = c / K is set by
intervention: the disturbance d, the body's strain x and the regime C. With x set, the loop is cut and

    r_t = r_open + K * int_W x du + K sqrt(rho) dW''

so R's response is Gaussian with mean r_open + M, M = K int_W x, and variance sigma^2 = K^2 int_W rho. The record's
opening state is held fixed. The parameters are those of the minimal subject model in its continuous form: R's gains
7.07 and 0.01, the two regimes, and the self-record's three levels driven by the disagreement of a pair of readings.

In the output, keys ending in _ii hold the opening state fixed, which is the computation's result; keys ending in _i
average it over the world's stationary law, for comparison.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, expm
from scipy.special import erfc, exp1

gamma, T, kC = 50.0, 0.005, 5e-4
reg = {"noisy": dict(q=0.002, rho=20.0, a=0.001), "clear": dict(q=1.0, rho=0.02, a=0.5)}
gains = {"eager": 7.07, "cautious": 0.01}
cs = [0.5, 1.0, 2.0, float(np.log(20))]

def q1_sigma2(K, rho, T_=T):
    A = np.array([[-gamma, -gamma], [K, 0.0]])
    Q = np.diag([2 * T_ * gamma, K**2 * rho])
    return solve_continuous_lyapunov(A, -Q)[1, 1]

def closed3(K, p):
    return np.array([[-p["a"], 0, 0], [gamma, -gamma, -gamma], [0, K, 0.0]])

def sources(K, p):
    return {"d": np.diag([p["q"], 0, 0]), "jitter": np.diag([0, 2 * T * gamma, 0]),
            "sensor": np.diag([0, 0, K**2 * p["rho"]])}

def var_M(K, p, W):
    """Var of M = K int_{t-W}^t x du under the world's stationary closed-loop law, by source.
    Var = 2 K^2 int_0^W (W - tau) C_x(tau) dtau, C(tau) = e^{A tau} P (stationary autocovariance),
    done in A's eigenbasis: int_0^W (W - tau) e^{lam tau} dtau = (e^{lam W} - 1 - lam W) / lam^2."""
    A3 = closed3(K, p)
    lam, V = np.linalg.eig(A3)
    Vi = np.linalg.inv(V)
    f = (np.exp(lam * W) - 1 - lam * W) / lam**2
    Op = (V @ np.diag(f) @ Vi)
    res = {}
    for name, Q3 in sources(K, p).items():
        P3 = solve_continuous_lyapunov(A3, -Q3)
        res[name] = float(np.real(2 * K**2 * (Op @ P3)[1, 1]))
    res["total"] = sum(res.values())
    return res

def var_M_vanloan(K, p, W):
    A3 = closed3(K, p)
    A = np.zeros((4, 4)); A[:3, :3] = A3; A[3, 1] = K
    Qt = sum(sources(K, p).values())
    P3 = solve_continuous_lyapunov(A3, -Qt)
    P0 = np.zeros((4, 4)); P0[:3, :3] = P3
    Q = np.zeros((4, 4)); Q[:3, :3] = Qt
    n = 4
    M = np.zeros((2 * n, 2 * n)); M[:n, :n] = -A; M[:n, n:] = Q; M[n:, n:] = A.T
    E = expm(M * W)
    G = E[n:, n:].T @ E[:n, n:]
    eA = expm(A * W)
    return float((eA @ P0 @ eA.T + G)[3, 3])

def var_r_law(K, p):
    A3 = closed3(K, p)
    Qt = sum(sources(K, p).values())
    return float(solve_continuous_lyapunov(A3, -Qt)[2, 2])


def run():
    out = {}
    R = {}
    for g, K in gains.items():
        lam = np.linalg.eigvals(np.array([[-gamma, -gamma], [K, 0.0]]))
        slow = float(min(abs(lam.real)))
        R[g] = dict(K=K, closed_loop_slowest_rate=slow, K_over_slowest=K / slow,
                    restore_time_eps0p05=float(np.log(20) / slow), one_over_K=1 / K)
        for cname, p in reg.items():
            s2q1 = q1_sigma2(K, p["rho"])
            row = dict(sigma2_Q1=s2q1, sigma2_Q1_noJitter=q1_sigma2(K, p["rho"], 0.0),
                       Krho_over_2=K * p["rho"] / 2, var_r_law=var_r_law(K, p), by_c={})
            for c in cs:
                W = c / K
                s2 = K**2 * p["rho"] * W  # = c K rho, exact under do(x)
                vm = var_M(K, p, W)
                s2i = row["var_r_law"] + s2
                row["by_c"][f"{c:.3g}"] = dict(
                    W=W, sigma2_ii=s2, ratio_Q1_to_ii=s2q1 / s2,
                    I_per_r_unit_ii=1 / s2, I_const_strain_shift_ii=W**2 * K**2 / s2,
                    sd_M_total=np.sqrt(vm["total"]), sd_M_from_d=np.sqrt(vm["d"]),
                    varM_share_sensor_echo=vm["sensor"] / vm["total"],
                    varM_share_d=vm["d"] / vm["total"], varM_share_jitter=vm["jitter"] / vm["total"],
                    cells_total_ii=6 * np.sqrt(vm["total"] / s2), cells_from_d_ii=6 * np.sqrt(vm["d"] / s2),
                    sigma2_i=s2i, cells_total_i=6 * np.sqrt(vm["total"] / s2i),
                    cells_from_d_i=6 * np.sqrt(vm["d"] / s2i),
                    switch_in_window_prob=1 - np.exp(-kC * W))
            R[g][cname] = row
    out["R"] = R
    out["check_vanloan_eager_clear_c1"] = [var_M(7.07, reg["clear"], 1/7.07)["total"], var_M_vanloan(7.07, reg["clear"], 1/7.07)]

    # strip width at fixed mean: sigma^2 = K^2 int_W rho_C, between c K rho_c and c K rho_n
    out["strip_width"] = float(np.sqrt(2) * 0.5 * np.log(reg["noisy"]["rho"] / reg["clear"]["rho"]))

    # ---------------- Sigma over one window, opening level conditioned ----------------
    c0, qd, gs = 0.85, 0.175, 2.75
    pdis = lambda rho: erfc(c0 / (2 * np.sqrt(rho)))
    def gen(pd):
        up, dn = gs * pd, gs * (1 - pd) * qd
        return np.array([[-up, up, 0], [dn, -(up + dn), up], [0, dn, -dn]])
    Qs = {k: gen(pdis(v["rho"])) for k, v in reg.items()}
    def stat(Q):
        w, v = np.linalg.eig(Q.T); pi = np.real(v[:, np.argmin(abs(w))]); return pi / pi.sum()
    pis = {k: stat(Q) for k, Q in Qs.items()}
    fr = lambda p, q: float(2 * np.arccos(np.clip(np.sum(np.sqrt(np.clip(p, 0, None) * np.clip(q, 0, None))), -1, 1)))
    S = {"ambient_stationary": fr(pis["noisy"], pis["clear"])}
    for g, K in gains.items():
        open_levels = [0] if g == "eager" else [1, 2]
        for c in cs:
            W = c / K
            for s0 in open_levels:
                pn = expm(Qs["noisy"] * W)[s0]; pc = expm(Qs["clear"] * W)[s0]
                S[f"{g}/c={c:.3g}/open={s0}"] = dict(W=W, FR_noisy_vs_clear=fr(pn, pc),
                                                     p_noisy=pn.tolist(), p_clear=pc.tolist())
    out["Sigma"] = S

    # ---------------- exponential window as a mixture of hard windows ----------------
    # metric averaged over W ~ Exp(K): gbar(dx,dx) = int K e^{-KW} (int_0^W dx)^2 / (rho W) dW
    # on a grid: gbar_ij = du^2/rho * K * E1(K max(u_i,u_j)) -> positive definite (full rank)
    Ex = {}
    for g, K in gains.items():
        for n in (20, 80, 200):
            u = (np.arange(n) + 0.5) * (5 / K) / n
            du = u[1] - u[0]
            Mx = np.maximum.outer(u, u)
            Gb = du**2 * K * exp1(K * Mx)
            Gh = np.outer((u < 1 / K) * du, (u < 1 / K) * du)
            ev = np.linalg.eigvalsh(Gb)
            Ex[f"{g}/n={n}"] = dict(rank_mixture=int(np.sum(ev > 1e-12 * ev.max())),
                                    min_eig_over_max=float(ev.min() / ev.max()),
                                    rank_hard=int(np.linalg.matrix_rank(Gh)))
    out["exp_mixture"] = Ex

    # ---------------- share of the strain integral's variance that the world (d) supplies, vs window ----------------
    Sh = {}
    for g, K in gains.items():
        for cname, p in reg.items():
            Sh[f"{g}/{cname}"] = {f"{c:g}": vm["d"] / vm["total"] for c in (0.01, 0.1, 1, 10, 100)
                                  for vm in [var_M(K, p, c / K)]}

    out["d_share_vs_c"] = Sh
    return out
