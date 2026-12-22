"""The window conditioned on the joint record's whole opening state (R's value and the self-record's level): one window
per opening, of length c / K at the opening level's gain.

  opening_class                     probability that the self-record keeps its opening gain through the window, and the
                                    share of the window it spends at the eager gain
  clear_mean_exit_from_cautious     mean time to leave the cautious gain under clear readings, from levels 1 and 2
  clear_cautious_opening_run_eager  cells when a window of the cautious length runs at the eager gain
  jitter_share_of_Q1_sigma2         the body's jitter share of R's steady-state variance given the disturbance's history
  lag_excess_over_Krho2             that variance's excess over K rho / 2 from the body's lag
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, expm
from scipy.special import erfc

gamma, T = 50.0, 0.005
reg = {"noisy": dict(q=0.002, rho=20.0, a=0.001), "clear": dict(q=1.0, rho=0.02, a=0.5)}
gains = {"eager": 7.07, "cautious": 0.01}
cs = [0.5, 1.0, 2.0, float(np.log(20))]
c0, qd, gs = 0.85, 0.175, 2.75
pdis = lambda rho: erfc(c0 / (2 * np.sqrt(rho)))
def gen(pd):
    up, dn = gs * pd, gs * (1 - pd) * qd
    return np.array([[-up, up, 0], [dn, -(up + dn), up], [0, dn, -dn]])
Qs = {k: gen(pdis(v["rho"])) for k, v in reg.items()}

def closed3(K, p):
    return np.array([[-p["a"], 0, 0], [gamma, -gamma, -gamma], [0, K, 0.0]])
def var_M(K, p, W):
    A3 = closed3(K, p); lam, V = np.linalg.eig(A3); Vi = np.linalg.inv(V)
    f = (np.exp(lam * W) - 1 - lam * W) / lam**2; Op = V @ np.diag(f) @ Vi
    srcs = {"d": np.diag([p["q"], 0, 0]), "jitter": np.diag([0, 2 * T * gamma, 0]),
            "sensor": np.diag([0, 0, K**2 * p["rho"]])}
    res = {n: float(np.real(2 * K**2 * (Op @ solve_continuous_lyapunov(A3, -Q))[1, 1])) for n, Q in srcs.items()}
    res["total"] = sum(res.values()); return res


def run():
    out = {}
    # (a), (b)
    St = {}
    for cname, Q in Qs.items():
        for g, K in gains.items():
            opens = [0] if g == "eager" else [1, 2]
            for s0 in opens:
                for c in cs:
                    W = c / K
                    if g == "eager":
                        stay = float(np.exp(Q[0, 0] * W))          # leave level 0 at rate up
                    else:
                        Qa = Q.copy(); Qa[0, :] = 0                # level 0 absorbing
                        stay = float(1 - expm(Qa * W)[s0, 0])
                    # mean share of the window spent in the eager class
                    ts = np.linspace(0, W, 801)
                    pe = np.array([expm(Q * t)[s0, 0] for t in ts])
                    share_eager = float(np.trapezoid(pe, ts) / W)
                    St[f"{cname}/open={s0}/c={c:.3g}"] = dict(W=W, stay_in_opening_class=stay,
                                                             share_of_window_eager=share_eager)
    out["opening_class"] = St
    # mean exit time from the cautious class in the clear regime
    Qc = Qs["clear"]; Qsub = Qc[1:, 1:]
    out["clear_mean_exit_from_cautious"] = (np.linalg.solve(-Qsub, np.ones(2))).tolist()  # from level 1, 2
    # (c)
    Ce = {}
    for c in cs:
        W = c / gains["cautious"]
        K = gains["eager"]; p = reg["clear"]
        vm = var_M(K, p, W); s2 = K**2 * p["rho"] * W
        Ce[f"{c:.3g}"] = dict(W=W, cells_total=6 * np.sqrt(vm["total"] / s2), cells_from_d=6 * np.sqrt(vm["d"] / s2),
                              d_share=vm["d"] / vm["total"])
    out["clear_cautious_opening_run_eager"] = Ce
    # (d)
    def s2q1(K, rho, T_):
        A = np.array([[-gamma, -gamma], [K, 0.0]]); Q = np.diag([2 * T_ * gamma, K**2 * rho])
        return solve_continuous_lyapunov(A, -Q)[1, 1]
    out["jitter_share_of_Q1_sigma2"] = {f"{g}/{c}": 1 - s2q1(K, p["rho"], 0) / s2q1(K, p["rho"], T)
                                         for g, K in gains.items() for c, p in reg.items()}
    out["lag_excess_over_Krho2"] = {f"{g}/{c}": s2q1(K, p["rho"], 0) / (K * p["rho"] / 2) - 1
                                     for g, K in gains.items() for c, p in reg.items()}
    return out
