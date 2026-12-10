"""ctypes driver for wsim.c: direct simulation of the regulator's world with Sigma as a continuous published rule (mode
'rule'), as the port's levels (mode 'ker', the simulator check against the exact chain), or held (mode 'held').
Replicas are independent runs; statistics are per regime and per replica (batch means across replicas).

The C source (wsim.c, installed with the package) is compiled on first use into a user cache directory, so the package
itself can be installed read-only: BMCRIT_CACHE if set, else $XDG_CACHE_HOME/bmcrit, else ~/.cache/bmcrit, else a
per-user folder in the system temporary directory. The library's name carries the source's hash, so a changed source is
recompiled. CC selects the compiler (default cc). python -m bmcrit.ports.sim compiles it ahead of time."""
import os, sys, ctypes, hashlib, subprocess, math, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from ..regulator import model as M
from . import rules

SRC = os.path.join(HERE, 'wsim.c')
RULE_ID = {'bog': 1, 'sh': 2, 'rb': 3, 'aif': 4, 'hgf': 5, 'hgf_held': 6, 'pd': 7}
D = ctypes.c_double; I_ = ctypes.c_int; PD_ = ctypes.POINTER(ctypes.c_double)


class W(ctypes.Structure):
    _fields_ = [('NX', I_), ('nd', I_), ('ny', I_), ('two', I_), ('working', I_), ('wear', I_),
                ('hx', D), ('h', D), ('g', D), ('T', D), ('rb', D), ('kr', D), ('kc', D), ('delta', D), ('rho', D),
                ('arest', D), ('ry', D), ('kb', D), ('q', D * 2), ('a', D * 2),
                ('gx', PD_), ('gd', PD_), ('gy', PD_), ('pY', PD_),
                ('mode', I_), ('rule', I_), ('par', D * 16), ('lo', D), ('hi', D),
                ('L', I_), ('Ks', PD_), ('ker', PD_), ('lvl', PD_), ('Khold', D),
                ('Klo', D), ('Khi', D), ('lnK_lo', D), ('lnK_hi', D)]


def cache_dir():
    """The first writable candidate of BMCRIT_CACHE, $XDG_CACHE_HOME/bmcrit, ~/.cache/bmcrit, TMPDIR/bmcrit-<uid>."""
    import tempfile
    cands = [os.environ.get('BMCRIT_CACHE'),
             os.path.join(os.environ['XDG_CACHE_HOME'], 'bmcrit') if os.environ.get('XDG_CACHE_HOME') else None,
             os.path.join(os.path.expanduser('~'), '.cache', 'bmcrit'),
             os.path.join(tempfile.gettempdir(), 'bmcrit-%s' % (os.getuid() if hasattr(os, 'getuid') else 'user'))]
    for d in cands:
        if not d: continue
        try:
            os.makedirs(d, exist_ok=True)
            if os.access(d, os.W_OK): return d
        except OSError:
            continue
    raise OSError('no writable cache directory for the compiled simulator; set BMCRIT_CACHE')


def build(verbose=False):
    """Compile wsim.c into the cache directory if needed; returns (path of the library, source hash)."""
    h = hashlib.sha256(open(SRC, 'rb').read()).hexdigest()[:12]
    so = os.path.join(cache_dir(), 'libwsim_%s.so' % h)
    if not os.path.exists(so):                      # compiled once; atomic so that parallel arms never load a partial file
        tmp = so + '.%d.tmp' % os.getpid()
        cc = os.environ.get('CC', 'cc')
        subprocess.check_call([cc, '-O2', '-shared', '-fPIC', '-o', tmp, SRC, '-lm']); os.replace(tmp, so)
        if verbose: print('compiled', so)
    return so, h


def lib():
    so, h = build()
    L = ctypes.CDLL(so)
    L.run.argtypes = [ctypes.POINTER(W), ctypes.POINTER(I_), D, D, D, ctypes.c_uint64, PD_, PD_, PD_]; L.run.restype = I_
    return L, h


def _p(a): return a.ctypes.data_as(PD_)


def rule_params(name, rd=rules.RD, ry=None):
    """par vector and support for the C rule; for 'pd' the support is unused (gain clipped only)."""
    par = np.zeros(16); ry = float(ry or rd['ry'])
    if name == 'pd':
        p = rd['pd']; lam = p['lam_r8'] * p['rate_r8'] / ry
        par[0] = 1 - lam; par[1] = 1 - lam; par[2] = p['resample_ratio']; par[3] = p['n_particles']
        par[4] = 0.002 / ry; par[5] = 1.0                           # opening v0, s0 (the burn-in forgets them)
        return par, 0.0, 0.0
    R = rules.make('hgf' if name == 'hgf_held' else name, rd=rd, ry=ry)
    if name == 'bog': par[0] = R.eta; par[3] = math.log(R.p['q_n']); par[4] = R.slope; par[5] = R.ln_
    elif name == 'sh': par[0] = R.d; par[1] = R.p['Qhat']; par[2] = R.v
    elif name == 'rb': par[0] = R.alpha; par[1] = R.p['k1']
    elif name == 'aif': par[0] = R.a; par[1] = R.p['k1']; par[2] = R.Pi_g; par[3] = R.eta_g
    elif name in ('hgf', 'hgf_held'): par[1] = R.p['kappa']; par[2] = R.p['omega1']; par[3] = R.p['rhohat']; par[4] = R.p['omega2']
    return par, R.lo, R.hi


class Sim:
    def __init__(self, P, name, mode='rule', lam=1.0, world='two', working=False, KER=None, Khold=None, rd=rules.RD):
        self.lib, self.hash = lib(); gd, gx, gy = M.grids(P); NX = len(gx)
        self.keep = []
        self.gx = np.ascontiguousarray(gx, float); self.gd = np.ascontiguousarray(gd, float); self.gy = np.ascontiguousarray(gy, float)
        xs = np.concatenate([gx, [0.0]])
        pY = np.zeros((NX + 1, 2, len(gy)))
        for c in (0, 1): pY[:, c, :] = M.ydist(xs, np.full(NX + 1, P['rn'][c] * lam), gy)
        self.pY = np.ascontiguousarray(pY.ravel())
        Ks = np.ascontiguousarray(np.array(P['Ks'], float)); self.Ks = Ks; L = len(Ks)
        self.ker = np.ascontiguousarray((KER if KER is not None else np.zeros((2, L, len(gy), len(gy), L))).ravel(), float)
        w = W(); w.NX = NX; w.nd = len(gd); w.ny = len(gy); w.two = int(world == 'two'); w.working = int(working); w.wear = 1
        for f in ('hx', 'h', 'g', 'T', 'rb', 'kr', 'kc', 'delta', 'rho', 'arest', 'ry'): setattr(w, f, float(P[f]))
        w.kb = 0.0; w.q[0], w.q[1] = P['q']; w.a[0], w.a[1] = P['a']
        w.gx = _p(self.gx); w.gd = _p(self.gd); w.gy = _p(self.gy); w.pY = _p(self.pY)
        w.mode = {'rule': 0, 'ker': 1, 'held': 2}[mode]; w.rule = RULE_ID.get(name, 0) if mode == 'rule' else 0
        par, lo, hi = rule_params(name, rd=rd, ry=P['ry']) if mode == 'rule' else (np.zeros(16), 0.0, 0.0)
        for i in range(16): w.par[i] = par[i]
        w.lo = lo; w.hi = hi; w.L = L; w.Ks = _p(self.Ks); w.ker = _p(self.ker); w.lvl = _p(self.Ks)
        w.Khold = float(Khold or 1.0); w.Klo = float(rd['K_lo']); w.Khi = float(rd['K_hi'])
        w.lnK_lo = math.log(rd['K_lo']); w.lnK_hi = math.log(rd['K_hi'])
        self.w = w; self.P = P; self.name = name; self.mode = mode; self.L = L; self.ny = len(gy); self.NX = NX
        self.world = world; self.working = working
        self.th0 = 0.5 * (lo + hi) if mode == 'rule' else float(L // 2)

    def replicas(self, n, T_burn, T_rec, seed0, trans=False):
        L = self.L; outs = []; tr = np.zeros(L * self.ny * self.ny * L) if trans else None; diags = []
        for i in range(n):
            out = np.zeros(2 * (7 + L)); dg = np.zeros(4)
            c0 = (i % 2) if self.world == 'two' else (0 if self.world == 'noisy' else 1)
            st = (I_ * 6)(self.NX // 2, len(self.gd) // 2, len(self.gd) // 2, c0, 1, self.ny // 2)
            rc = self.lib.run(ctypes.byref(self.w), st, self.th0, T_burn, T_rec, ctypes.c_uint64(seed0 + i), _p(out),
                              _p(tr) if trans else None, _p(dg))
            if rc != 0: raise RuntimeError('non-finite gain in replica %d (seed %d) at t = %g' % (i, seed0 + i, dg[2]))
            outs.append(out.reshape(2, 7 + L)); diags.append(dg.tolist())
        return np.array(outs), (tr.reshape(L, self.ny, self.ny, L) if trans else None), diags


def summarize(outs, L):
    """per regime: ratio estimates with batch-means SEs across replicas. outs: (n, 2, 7+L)."""
    res = {}
    for c in (0, 1):
        o = outs[:, c, :]; Tc = o[:, 0]; ok = Tc > 0
        if ok.sum() < 2: continue
        o = o[ok]; Tc = Tc[ok]

        def ratio(num):
            r = num.sum() / Tc.sum(); n = len(Tc)
            se = math.sqrt(max(((num - r * Tc) ** 2).sum() / (n * (n - 1)), 0.0)) / Tc.mean()
            return float(r), float(se)
        pb, pbse = ratio(o[:, 1]); m, mse = ratio(o[:, 2]); m2, _ = ratio(o[:, 3]); EK, EKse = ratio(o[:, 4])
        sd = math.sqrt(max(m2 - m * m, 0.0))
        # SE of sd by jackknife over replicas
        jk = []
        for i in range(len(Tc)):
            k = np.ones(len(Tc), bool); k[i] = False; T_ = Tc[k].sum()
            mm = o[k, 2].sum() / T_; mm2 = o[k, 3].sum() / T_; jk.append(math.sqrt(max(mm2 - mm * mm, 0)))
        jk = np.array(jk); sdse = float(math.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean()) ** 2).sum()))
        hist = o[:, 7:].sum(0) / Tc.sum(); raw, raw_se = ratio(o[:, 6])
        res[str(c)] = dict(T=float(Tc.sum()), P_broken=pb, P_broken_se=pbse, mean_lnK=m, mean_lnK_se=mse, sd_lnK=sd,
                           sd_lnK_se=sdse, mean_K=EK, mean_K_se=EKse, mean_raw_lnK=raw, mean_raw_lnK_se=raw_se,
                           bins=hist.tolist())
    return res


def chain_stats(pi, G, Ks, lab):
    """the same per-regime quantities from an exact chain law"""
    lnK = np.log(np.asarray(Ks))[G[4]]; K = np.asarray(Ks)[G[4]]; res = {}
    for c in (0, 1):
        m = G[3] == c; w = pi[m] / pi[m].sum()
        if pi[m].sum() <= 0: continue
        mu = float(w @ lnK[m]); sd = math.sqrt(max(float(w @ lnK[m] ** 2) - mu * mu, 0))
        res[str(c)] = dict(P_broken=float(w @ lab[m]), mean_lnK=mu, sd_lnK=sd, mean_K=float(w @ K[m]),
                           bins=np.bincount(G[4][m], weights=w, minlength=len(Ks)).tolist())
    return res


if __name__ == '__main__':
    print(build(verbose=True)[0])
