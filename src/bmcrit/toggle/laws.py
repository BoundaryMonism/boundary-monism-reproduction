"""Sparse implementation of the criterion's laws and region statistics for the toggle chain (26,244 states,
where the dense N x N arrays of dcrit.replaced_law, tb.build_region and tb.cut_law do not fit in memory).
Each function implements the same definition as its dense counterpart, named in its docstring; they were checked
against the dense code on a small truncation of the same chain."""
import math, itertools
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.linalg as la
from scipy.sparse.csgraph import connected_components
from . import chain as CH
from .compat import dcrit as C, tb

DENSE_EIG_MAX = 1500


def stationary_any(Qs):
    """Stationary law of a sparse irreducible generator (dense GTH for small ones, as tb)."""
    n = Qs.shape[0]
    if n == 1: return np.ones(1)
    if n <= DENSE_EIG_MAX:
        return tb.gth(Qs.toarray())
    return CH.stationary(sp.csr_matrix(Qs))[0]


def offdiag(Q):
    Qc = sp.coo_matrix(Q)
    m = (Qc.row != Qc.col) & (Qc.data != 0)
    return Qc.row[m], Qc.col[m], Qc.data[m]


def gen(r, c, v, n):
    A = sp.csr_matrix((v, (r, c)), shape=(n, n))
    A.sum_duplicates()
    A = A - sp.diags(np.asarray(A.sum(1)).ravel())
    return A.tocsr()


class Region:
    """tb.build_region, sparse: S-half rates, parents, starts, replaced law Q_r^S (dcrit.replaced_law),
    its long-run law pi_r."""

    def __init__(self, cs, pi, lab, region):
        self.cs = cs; self.pi = pi; self.lab = lab; self.region = list(region)
        atoms = cs['atoms']; sizes = cs['sizes']; N = cs['N']; self.N = N
        self.Env = [a for a in atoms if a not in region]
        self.sizes = sizes; self.c = cs['c']; self.atoms = atoms

        def code(at):
            k = np.zeros(N, np.int64)
            for a in at: k = k * sizes[a] + cs['c'][a]
            return k
        self.code = code
        self.kS, self.kE = code(self.region), code(self.Env)
        self.uS = np.unique(self.kS); self.sidx = np.searchsorted(self.uS, self.kS); self.nS = len(self.uS)
        self.uE = np.unique(self.kE); self.eidx = np.searchsorted(self.uE, self.kE); self.nE = len(self.uE)
        assert self.nS * self.nE == N
        self.idx = np.full((self.nS, self.nE), -1); self.idx[self.sidx, self.eidx] = np.arange(N)
        r, c, v = offdiag(cs['Q'])
        ch = np.zeros(r.size, int) - 1
        for i, a in enumerate(atoms):
            d = cs['c'][a][r] != cs['c'][a][c]
            assert not (d & (ch >= 0)).any(), 'joint move'
            ch[d] = i
        self.isS = np.isin(np.array(atoms)[ch], self.region)
        self.r, self.cc, self.v = r, c, v
        self.piA = [pi[lab == a].sum() for a in (0, 1)]
        self.starts = [np.where(lab == a, pi, 0) / self.piA[a] for a in (0, 1)]
        self.labS = np.full(self.nS, -9); self.labS[self.sidx] = lab
        # check the label is a function of S
        chk = np.full(self.nS, -9); chk[self.sidx[::-1]] = lab[::-1]; assert (chk == self.labS).all()
        self.parents()
        if self.Env:
            self.Qr = self.replaced_law()
            self.pir = stationary_any(self.Qr)
        else:
            self.Qr = cs['Q']; self.pir = pi.copy()

    def parents(self):
        """9: E atoms on which some S-half rate rho_S(x, s') depends (tb: ptp over the atom's axis > 1e-12 rel)."""
        if not self.Env:
            self.par = []; return
        m = self.isS
        sr, sc_, er = self.sidx[self.r[m]], self.sidx[self.cc[m]], self.eidx[self.r[m]]
        pair = sr * self.nS + sc_
        up, pinv = np.unique(pair, return_inverse=True)
        T = np.zeros((len(up), self.nE)); np.add.at(T, (pinv, er), self.v[m])
        shp = [self.sizes[a] for a in self.Env]
        T = T.reshape([len(up)] + shp)
        scale = 1e-12 * max(1.0, abs(self.v).max())
        self.par = [a for i, a in enumerate(self.Env) if np.ptp(T, axis=1 + i).max() > scale]

    def replaced_law(self):
        """dcrit.replaced_law: S halves keep their rates; E halves averaged over S with c_S, the S-marginal of
        (mu_0 + mu_1)/2."""
        cw = (self.starts[0] + self.starts[1]) / 2
        cS = np.bincount(self.sidx, weights=cw, minlength=self.nS); cS /= cS.sum()
        m = self.isS
        rows = [self.r[m]]; cols = [self.cc[m]]; vals = [self.v[m]]
        me = ~m
        e1, e2 = self.eidx[self.r[me]], self.eidx[self.cc[me]]
        w = cS[self.sidx[self.r[me]]] * self.v[me]
        A = sp.coo_matrix((w, (e1, e2)), shape=(self.nE, self.nE)).tocsr(); A.sum_duplicates(); A = A.tocoo()
        self.avgE = A
        # place each averaged E move at every s
        S = np.arange(self.nS)
        rows.append(self.idx[S[:, None], A.row[None, :]].ravel()); cols.append(self.idx[S[:, None], A.col[None, :]].ravel())
        vals.append(np.broadcast_to(A.data[None, :], (self.nS, A.nnz)).ravel())
        return gen(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), self.N)

    # ------------------------------------------------------------------ drive chain and drive laws
    def drive(self):
        """dcrit.drive: the E moves of Q_r (identical at every s), E-state atom values, pi_E."""
        A = self.avgE
        QE = gen(A.row, A.col, A.data, self.nE)
        rep = self.idx[0]
        vals = {a: self.c[a][rep] for a in self.Env}
        piE = stationary_any(QE) if self.nE > 1 else np.ones(1)
        return dict(QE=QE, nE=self.nE, vals=vals, piE=piE)

    def flaw_blocks(self, F, Dr=None):
        """dcrit.FLaw: for each value f of F, w_f = long-run law of the slice chain (F's moves removed) from pi_E
        conditioned on the slice; block generator on S with rates averaged over w_f; starts mu_a marginalized to
        (s, f). Returns [(G_f, [m_0, m_1], [notA_0, notA_1])]."""
        Dr = Dr or self.drive()
        fcode = np.zeros(self.nE, np.int64)
        for a in F: fcode = fcode * self.sizes[a] + Dr['vals'][a]
        w = np.zeros(self.nE)
        QE = Dr['QE'].tocsr()
        for f in np.unique(fcode):
            sl = np.nonzero(fcode == f)[0]
            if len(sl) == 1:
                w[sl] = 1.0; continue
            M = QE[sl][:, sl].tolil(); M.setdiag(0); M = sp.csr_matrix(M)
            M = M - sp.diags(np.asarray(M.sum(1)).ravel())
            p0 = Dr['piE'][sl] / Dr['piE'][sl].sum()
            w[sl] = self.slice_limit(M.tocsr(), p0)
        m = self.isS
        rS, cS_, eR = self.sidx[self.r[m]], self.sidx[self.cc[m]], self.eidx[self.r[m]]
        fv = fcode[eR]
        out = []
        na = [(self.labS != a).astype(float) for a in (0, 1)]
        fx = fcode[self.eidx]
        for f in np.unique(fcode):
            k = fv == f
            G = gen(rS[k], cS_[k], w[eR[k]] * self.v[m][k], self.nS)
            sel = fx == f
            mus = [np.bincount(self.sidx[sel], weights=self.starts[a][sel], minlength=self.nS) for a in (0, 1)]
            out.append((G, mus, na))
        return out

    @staticmethod
    def slice_limit(M, p0):
        """dcrit.stat_limit (Cesaro limit of p0 exp(tM)), computed by classes: the closed communicating classes of M,
        each one's stationary law, weighted by the probability that p0 is absorbed into it. Same quantity as dcrit's
        eigendecomposition, without inverting an ill-conditioned eigenvector matrix ."""
        M = sp.csr_matrix(M); n = M.shape[0]
        if n == 1: return np.ones(1)
        off = M.copy().tolil(); off.setdiag(0); off = sp.csr_matrix(off); off.eliminate_zeros()
        ncomp, lab = connected_components(off, directed=True, connection='strong')
        A = (off > 0).astype(np.int8).tocoo()
        leaves = np.zeros(ncomp, bool); leaves[:] = True
        cross = lab[A.row] != lab[A.col]
        leaves[np.unique(lab[A.row[cross]])] = False
        closed = np.nonzero(leaves)[0]
        rec = np.isin(lab, closed); tr = np.nonzero(~rec)[0]
        absorb = np.zeros((n, len(closed)))
        for j, c in enumerate(closed): absorb[lab == c, j] = 1.0
        if len(tr):
            Mt = M[tr][:, tr].tocsc()
            for j, c in enumerate(closed):
                b = -np.asarray(M[tr][:, np.nonzero(lab == c)[0]].sum(1)).ravel()
                absorb[tr, j] = spl.spsolve(Mt, b) if len(tr) > 1 else b / Mt.toarray()[0, 0]
        weight = p0 @ absorb
        out = np.zeros(n)
        for j, c in enumerate(closed):
            idx = np.nonzero(lab == c)[0]
            if weight[j] <= 0: continue
            if len(idx) == 1: out[idx] += weight[j]; continue
            sub = M[idx][:, idx].tolil(); sub.setdiag(0); sub = sp.csr_matrix(sub)
            sub = sub - sp.diags(np.asarray(sub.sum(1)).ravel())
            pi = stationary_any(sub.tocsr()) if len(idx) > DENSE_EIG_MAX else tb.gth(sub.toarray())
            out[idx] += weight[j] * pi
        out = np.maximum(out, 0)
        return out / out.sum()

    def frozen_only_blocks(self, F):
        """dcrit.frozen_only: Q_r with every move that changes an atom of F removed (block-diagonal in F's
        value); starts mu_a restricted to each block. Returns [(G_f, [mu_0|f, mu_1|f], [notA|f])]."""
        Qr = self.Qr.tocsr()
        fx = np.zeros(self.N, np.int64)
        for a in F: fx = fx * self.sizes[a] + self.c[a]
        out = []
        for f in np.unique(fx):
            b = np.nonzero(fx == f)[0]
            G = Qr[b][:, b].tolil(); G.setdiag(0); G = sp.csr_matrix(G)
            G = G - sp.diags(np.asarray(G.sum(1)).ravel())
            out.append((G.tocsr(), [self.starts[a][b] for a in (0, 1)], [(self.lab[b] != a).astype(float) for a in (0, 1)]))
        return out

    def full_blocks(self, Qm):
        return [(sp.csr_matrix(Qm), list(self.starts), [(self.lab != a).astype(float) for a in (0, 1)])]

    # ------------------------------------------------------------------ cut laws
    def splits(self, parts):
        """Splits of S into S1 containing the core part and S2 non-empty, along the declared parts."""
        core = parts[0]
        others = [p for p in parts[1:] if set(p) <= set(self.region)]
        assert set(core) <= set(self.region)
        out = []
        for k in range(len(others)):
            for sub in itertools.combinations(others, k):
                S1 = list(core) + [a for p in sub for a in p]
                S2 = [a for p in others if p not in sub for a in p]
                out.append((S1, S2))
        return out

    def cut_law(self, S1, S2):
        """The cut law (as the subject model's cut law and the textbook engine's cut_law): S1's moves averaged over S2's pi-marginal, S2's moves over
        S1's pi-marginal, at fixed values of the remaining atoms; environment moves unchanged."""
        cs = self.cs; N = self.N; pi = self.pi
        i1, i2 = self.code(S1), self.code(S2); rest = self.Env
        ir = self.code(rest)
        u1, i1 = np.unique(i1, return_inverse=True); u2, i2 = np.unique(i2, return_inverse=True)
        ur, ir = np.unique(ir, return_inverse=True)
        n1, n2, nr = len(u1), len(u2), len(ur)
        idx = np.full((n1, n2, nr), -1); idx[i1, i2, ir] = np.arange(N)
        p1 = np.bincount(i1, weights=pi, minlength=n1); p2 = np.bincount(i2, weights=pi, minlength=n2)
        r, c, v = self.r, self.cc, self.v
        m1 = i1[r] != i1[c]; m2 = i2[r] != i2[c]; me = ~(m1 | m2)
        rows, cols, vals = [r[me]], [c[me]], [v[me]]
        for mk, ia, ib, pb, na_, nb in ((m1, i1, i2, p2, n1, n2), (m2, i2, i1, p1, n2, n1)):
            ka = ia[r[mk]] * nr + ir[r[mk]]; kc = ia[c[mk]] * nr + ir[c[mk]]
            A = sp.coo_matrix((pb[ib[r[mk]]] * v[mk], (ka, kc)), shape=(na_ * nr, na_ * nr)).tocsr()
            A.sum_duplicates(); A = A.tocoo()
            a_r, r_r = A.row // nr, A.row % nr; a_c, r_c = A.col // nr, A.col % nr
            B = np.arange(nb)
            if ia is i1:
                rr = idx[a_r[None, :], B[:, None], r_r[None, :]]; cc = idx[a_c[None, :], B[:, None], r_c[None, :]]
            else:
                rr = idx[B[:, None], a_r[None, :], r_r[None, :]]; cc = idx[B[:, None], a_c[None, :], r_c[None, :]]
            rows.append(rr.ravel()); cols.append(cc.ravel()); vals.append(np.broadcast_to(A.data[None, :], rr.shape).ravel())
        return gen(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), N)

    # ------------------------------------------------------------------ projected chain, QSD, window
    def projected(self):
        m = self.isS
        w = self.pi[self.r[m]] * self.v[m]
        piS = np.bincount(self.sidx, weights=self.pi, minlength=self.nS)
        A = sp.coo_matrix((w, (self.sidx[self.r[m]], self.sidx[self.cc[m]])), shape=(self.nS, self.nS)).tocsr()
        A.sum_duplicates()
        A = sp.diags(1 / piS) @ A
        return A.tocsr(), piS

    def qsd(self):
        """dcrit.qsd_check on the pi-projected chain (sparse eigensolver above DENSE_EIG_MAX states)."""
        Mo, piS = self.projected()
        res = []
        for a in (0, 1):
            A = np.nonzero(self.labS == a)[0]
            out_rate = np.asarray(Mo[A].sum(1)).ravel()
            MAA = Mo[A][:, A]
            K = (MAA - sp.diags(out_rate)).tocsc()
            Rf = (MAA - sp.diags(np.asarray(MAA.sum(1)).ravel())).tocsc()
            ev = small_decay(K, 2); er = small_decay(Rf, 2, singular=True)
            l1, l2 = ev[0], (ev[1] if len(ev) > 1 else math.inf)
            gap = er[1] if len(er) > 1 else math.inf
            res.append(dict(a=a, l1=l1, l2=l2, t_exit=1 / l1, t_mix=1 / (l2 - l1) if l2 < math.inf else 0.0,
                            gap_reflected=gap, eps_star=l1 / gap))
        Mg = (Mo - sp.diags(np.asarray(Mo.sum(1)).ravel())).tocsc()
        if self.nS <= DENSE_EIG_MAX:
            tmin = 1 / max(-la.eigvals(Mg.toarray()).real)
        else:
            w = spl.eigs(Mg, k=1, which='LM', return_eigenvectors=False)
            tmin = 1 / max(-w.real)
        return dict(t_mix=max(r['t_mix'] for r in res), eps_star=max(r['eps_star'] for r in res), t_min=float(tmin),
                    per_value=res)

    def window(self, k=40):
        """tb.window (label window: t_L the mode with the largest pi-weighted correlation with the label, t_f the
        next distinct faster relaxation time). Dense above nothing; above DENSE_EIG_MAX the k slowest modes from a
        sparse shift-invert eigensolver, with the chosen mode required to lie inside them."""
        Mo, piS = self.projected()
        Mg = (Mo - sp.diags(np.asarray(Mo.sum(1)).ravel()))
        nS = self.nS
        if nS <= DENSE_EIG_MAX:
            w, V = np.linalg.eig(Mg.toarray()); partial = False
        else:
            kk = min(k, nS - 2)
            w, V = spl.eigs(Mg.tocsc(), k=kk, sigma=-1e-9 * abs(Mg.diagonal()).max(), which='LM'); partial = True
        o = np.argsort(-w.real); w, V = w[o], V[:, o]
        pw = piS / piS.sum()
        l = np.bincount(self.sidx, weights=self.pi * (self.lab == 1), minlength=nS) / piS; l = l - pw @ l
        ln_ = math.sqrt(pw @ (l * l))
        sc = []
        for j in range(1, len(w)):
            f = V[:, j] - pw @ V[:, j]
            sc.append(float(abs(pw @ (np.conj(f) * l)) / max(math.sqrt(pw @ np.abs(f) ** 2) * ln_, 1e-300)))
        if not sc:
            return dict(t_L=float('nan'), t_f=float('nan'), D_k=float('nan'), score=float('nan'), partial=partial)
        t = 1 / np.maximum(-w.real[1:], 1e-300)
        j = int(np.argmax(sc)); tL = t[j]; fast = [x for x in t[j + 1:] if x < tL * (1 - 1e-3)]
        tf = fast[0] if fast else float('nan')
        out = dict(t_L=float(tL), t_f=float(tf), D_k=float(math.log(tL / tf)) if fast else float('nan'),
                   score=float(sc[j]), partial=partial, n_modes=len(w), j=j, scores_top=sorted(sc)[-3:])
        if partial:
            out['chosen_inside'] = bool(fast) and j + 2 < len(w)
        return out

    def pe(self, mu):
        return tb.pe(dict(N=self.N, par=self.par, sizes=self.sizes, c=self.c, lab=self.lab), mu)

    def tv(self, F):
        B = dict(pir=self.pir, lab=self.lab, N=self.N, par=self.par, sizes=self.sizes, c=self.c)
        return C.tv_gate(B, tuple(F))


def small_decay(K, n, singular=False):
    """The n smallest decay rates (-Re eigenvalue, sorted) of a sub-generator K."""
    m = K.shape[0]
    if m <= DENSE_EIG_MAX:
        return list(np.sort(-la.eigvals(K.toarray()).real))
    sig = -1e-9 * abs(K.diagonal()).max() if singular else 0.0
    w = spl.eigs(K, k=min(8, m - 2), sigma=sig, which='LM', return_eigenvectors=False)
    return list(np.sort(-w.real))


def full_killed(Q, lab, a):
    """Full chain killed on leaving A_a: the two smallest decay rates (dcrit.qsd_check full_t_mix)."""
    A = np.nonzero(lab == a)[0]
    K = sp.csr_matrix(Q)[A][:, A].tocsc()
    ev = small_decay(K, 2)
    return ev[0], ev[1]
