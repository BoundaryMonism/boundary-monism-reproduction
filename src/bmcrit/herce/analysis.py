"""Reanalysis of Herce Castanon et al. (2019)'s public data (OSF, doi 10.17605/OSF.IO/QYNJG): per-observer precision
ratio, prior use and confidence.

    python -m bmcrit.herce.analysis RAW_DIR OUT_DIR [stage]

stage in {all, fits, behavior, appe}; 'fits' runs the refit, bootstrap and permutation (slow); the others are fast and
read the fits' output if present. Outputs JSON stamped with code and input hashes. RAW_DIR holds the files named in
FILES (bmcrit.herce.fetch downloads them). prior_use() is the sensitivity-corrected ratio of prior-induced criterion
shifts, low contrast over integration noise, reported in the self-record paper."""
import sys, os, json, hashlib
import numpy as np
import scipy.io as sio
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import norm, spearmanr, pearsonr, t as tdist
from multiprocessing import Pool

RAW = OUT = None            # set by configure() or the command line
STAGE = 'all'
SEED = 20261208
B_BOOT, B_PERM = 300, 200
LN121 = np.log(1.21)
FILES = {'data': 'data_Exp_1236.mat', 'fits': 'model_noise_fits.mat', 'models': 'data_models.mat',
         'summary': 'SummaryBestNoiseFits.mat', 'bic': 'table_avg_bic_diffs.mat'}


def configure(raw, out=None):
    global RAW, OUT
    RAW, OUT = raw, out


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def stamp():
    return {'code_sha256': sha(os.path.abspath(__file__)), 'seed': SEED,
            'inputs': {k: sha(os.path.join(RAW, v)) for k, v in FILES.items()}}


def load(name, key=None):
    d = sio.loadmat(os.path.join(RAW, FILES[name]), squeeze_me=True, struct_as_record=False)
    return d if key is None else d[key]


# ---------------- authors' summary coding (GetSummaryBehaviourMeasures_Exp123.m) ----------------
def summary(x, sub, mask=None):
    """Returns dict cond -> measures for cond in lc (low contrast, zero var), base (high contrast, zero var),
    hv (high contrast, high var by median split), with the authors' definitions. mask: optional boolean over the
    subject's trials (for split halves); the median split is always computed on all the subject's trials."""
    ind = x.subject == sub
    pv = x.pvs[ind]
    cat = np.nanmean(pv, 1) > 0
    contrast = x.contrast[ind]
    cs = np.unique(contrast)
    lowc, highc = contrast == cs[0], contrast == cs[1]
    tstd = x.targetarraystd[ind]
    astd = np.nanstd(pv, 1, ddof=1)
    med = np.nanmedian(astd[tstd > 0])
    highstd = astd > med
    lowstd = tstd == 0
    biased = x.biasedtrial[ind] == 1
    neutral = x.biasedtrial[ind] == 0
    respcor = np.asarray(x.wasrespcor[ind], float)
    conf = np.asarray(x.confidencerep[ind], float)
    cue = x.whichcue[ind]
    m = np.ones(ind.sum(), bool) if mask is None else mask
    conds = {'lc': lowc & lowstd, 'base': highc & lowstd, 'hv': highc & highstd}
    out = {}
    for c, cm in conds.items():
        r = {}
        nm = cm & neutral & m
        r['acc'] = float(np.nanmean(respcor[nm]))
        r['conf'] = float(np.nanmean(conf[nm])) if np.any(~np.isnan(conf[nm])) else np.nan
        r['n_neutral'] = int(nm.sum())

        def crit_dp(sel):
            sp = np.nansum(cat[sel]) + 1
            sa = np.nansum(~cat[sel]) + 1
            h = np.nansum(respcor[sel] * cat[sel]) + 0.5
            f = np.nansum((1 - respcor[sel]) * ~cat[sel]) + 0.5
            zh, zf = norm.ppf(h / sp), norm.ppf(f / sa)
            return -0.5 * (zh + zf), zh - zf
        c_cw, _ = crit_dp(cm & biased & (cue == 1) & m)
        c_ccw, _ = crit_dp(cm & biased & (cue == -1) & m)
        r['bi'] = float(c_ccw - c_cw)
        r['dprime_neutral'] = float(crit_dp(nm)[1])
        r['n_biased'] = int((cm & biased & m).sum())
        out[c] = r
    return out


# ---------------- noise model refit (GetBehaviour_Models.m, GetChoicedNoiseContVar) ----------------
def fit_data(x, sub):
    ind = x.subject == sub
    neutral = x.biasedtrial[ind] == 0
    ch = x.whichchosen[ind]
    ok = neutral & ~np.isnan(ch)
    pv = x.pvs[ind][ok]
    contrast = x.contrast[ind][ok]
    v = x.realstdcats[ind][ok]
    return dict(mean=np.nanmean(pv, 1), s=np.where(ch[ok] == 1, 1.0, -1.0),
                lowc=contrast == np.unique(x.contrast[ind])[0], v=v,
                n_dropped=int((neutral & np.isnan(ch)).sum()))


def design(d, v=None):
    v = d['v'] if v is None else v
    E = np.zeros((len(v), 4))
    E[d['lowc'], 0] = 1; E[~d['lowc'], 1] = 1
    E[(v > 0) & (v < 0.2), 2] = 1; E[v > 0.2, 3] = 1
    return E


def nll(th, m, s, E):
    sig2 = np.exp(2 * th)
    tot2 = E @ sig2
    tot = np.sqrt(tot2)
    zz = s * m / tot
    lp = log_ndtr(zz)
    ratio = np.exp(norm.logpdf(zz) - lp)  # phi/Phi
    # d(-lp)/d tot = ratio * zz / tot ; d tot / d th_k = E_k * sig2_k / tot
    g_tot = ratio * zz / tot
    grad = (g_tot / tot) @ (E * sig2)
    return -lp.sum(), grad


def fit(m, s, E, starts):
    best = None
    for th0 in starts:
        r = minimize(nll, th0, args=(m, s, E), jac=True, method='L-BFGS-B', bounds=[(-9, 3)] * 4)
        if best is None or r.fun < best.fun:
            best = r
    return np.exp(best.x), best.fun


def rmatch(p):
    return (p[1] ** 2 + p[3] ** 2) / p[1] ** 2


def fit_subject(args):
    sub, x_path, auth = args
    x = sio.loadmat(x_path, squeeze_me=True, struct_as_record=False)['data']
    d = fit_data(x, sub)
    E = design(d)
    rng = np.random.default_rng([SEED, sub])
    starts = [np.log(np.clip(auth, 1e-3, None))] + [np.log(rng.uniform(0.02, 1.0, 4)) for _ in range(7)]
    p_full, f_full = fit(d['mean'], d['s'], E, starts)
    # authors' parameters evaluated under my likelihood, for comparison
    f_auth = nll(np.log(np.clip(auth, np.exp(-9), None)), d['mean'], d['s'], E)[0]
    warm = [np.log(np.clip(p_full, np.exp(-9), None)), np.log(rng.uniform(0.02, 1.0, 4))]
    # bootstrap stratified by fit condition (row pattern of E)
    keys = E @ np.array([1, 2, 4, 8])
    groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
    boot, hits = [], {'boot': 0, 'perm': 0}
    for _ in range(B_BOOT):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        p, _ = fit(d['mean'][idx], d['s'][idx], E[idx], warm)
        boot.append(rmatch(p)); hits['boot'] += int(np.any(p < np.exp(-9) * 1.01) or np.any(p > np.exp(3) * 0.99))
    # permutation: shuffle zero vs high variability labels among high-contrast trials
    pool = np.flatnonzero(~d['lowc'] & ((d['v'] == 0) | (d['v'] > 0.2)))
    perm = []
    for _ in range(B_PERM):
        v = d['v'].copy()
        v[pool] = rng.permutation(v[pool])
        p, _ = fit(d['mean'], d['s'], design(d, v), warm)
        perm.append(rmatch(p)); hits['perm'] += int(np.any(p < np.exp(-9) * 1.01) or np.any(p > np.exp(3) * 0.99))
    return dict(sub=int(sub), refit=p_full.tolist(), nll_refit=float(f_full), nll_authors=float(f_auth),
                n_trials=int(len(d['s'])), n_dropped=d['n_dropped'],
                boot_rmatch=np.array(boot).tolist(), perm_rmatch=np.array(perm).tolist(),
                bound_hits_boot=hits['boot'], bound_hits_perm=hits['perm'],
                refit_at_bound=bool(np.any(p_full < np.exp(-9) * 1.01)))


def stage_fits():
    auth = load('fits', 'bestsets')
    args = [(s, os.path.join(RAW, FILES['data']), auth[s - 1]) for s in range(1, 61)]
    with Pool(2) as pool:
        res = pool.map(fit_subject, args)
    json.dump({'stamp': stamp(), 'subjects': res}, open(os.path.join(OUT, 'fits.json'), 'w'))
    return res


def prior_use(SS, rng):
    """Ratio of prior-induced criterion shifts, low contrast over high variability, each corrected for sensitivity (bias
    index times neutral-trial d'), over the 40 observers of Experiments 1 and 2, with a 95% bootstrap interval over
    observers (10000 resamples). SS: source -> {subject: summary()}; rng: numpy Generator (its first draw makes the
    bootstrap indices)."""
    e12 = range(1, 41)
    c2 = {}
    boot_idx = rng.integers(0, 40, (10000, 40))
    for k, Sk in SS.items():
        num = np.array([Sk[s]['lc']['bi'] * Sk[s]['lc']['dprime_neutral'] for s in e12])
        den = np.array([Sk[s]['hv']['bi'] * Sk[s]['hv']['dprime_neutral'] for s in e12])
        Qg = num.mean() / den.mean()
        Qb = num[boot_idx].mean(1) / den[boot_idx].mean(1)
        per = num / den
        c2[k] = {'Q_group': float(Qg), 'ci95': [float(np.quantile(Qb, .025)), float(np.quantile(Qb, .975))],
                 'bd_lc_mean': float(num.mean()), 'bd_hv_mean': float(den.mean()),
                 'bd_lc_over_2ln3': float(num.mean() / (2 * np.log(3))),
                 'per_observer_median': float(np.median(per)), 'n_den_nonpositive': int(np.sum(den <= 0)),
                 'bi_lc_mean': float(np.mean([Sk[s]['lc']['bi'] for s in e12])),
                 'bi_hv_mean': float(np.mean([Sk[s]['hv']['bi'] for s in e12])),
                 'bi_base_mean': float(np.mean([Sk[s]['base']['bi'] for s in e12]))}
    return c2


def prior_use_from_files(raw):
    """prior_use() on the data in RAW with the analysis's seed, as stage_analysis() computes it (no other draw precedes
    it there), plus the group accuracies of Experiments 1 and 2."""
    configure(raw)
    rng = np.random.default_rng(SEED + 1)
    x = load('data', 'data'); mods = load('models')
    srcs = {'human': x, 'blind': mods['mdata_blate'], 'opt': mods['mdata_opt']}
    SS = {k: {s: summary(v, s) for s in range(1, 61)} for k, v in srcs.items()}
    out = prior_use(SS, rng)
    acc = {c: np.array([SS['human'][s][c]['acc'] for s in range(1, 41)]) for c in ('base', 'lc', 'hv')}
    out['accuracy_exp12'] = {c: float(v.mean()) for c, v in acc.items()}
    return out


# ---------------- analysis ----------------
def q(a):
    a = np.asarray(a, float)
    return {'median': float(np.median(a)), 'q10': float(np.quantile(a, .1)), 'q25': float(np.quantile(a, .25)),
            'q75': float(np.quantile(a, .75)), 'q90': float(np.quantile(a, .9)), 'min': float(a.min()),
            'max': float(a.max()), 'geo_mean': float(np.exp(np.mean(np.log(a)))), 'sd_ln': float(np.std(np.log(a), ddof=1))}


def paired_t(a, b):
    d = np.asarray(a) - np.asarray(b)
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def partial_spearman(x, y, z):
    rx, ry, rz = [np.argsort(np.argsort(v)).astype(float) for v in (x, y, z)]
    def resid(a, b):
        A = np.c_[np.ones_like(b), b]
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    return float(pearsonr(resid(rx, rz), resid(ry, rz))[0])


def stage_analysis():
    rng = np.random.default_rng(SEED + 1)
    out = {'stamp': stamp()}
    x = load('data', 'data')
    auth = load('fits', 'bestsets')[:60]
    sbf = load('summary', 'BestSetsDegs')
    cAIC = load('bic', 'combinedAIC')

    # C0b coding gate
    S = {s: summary(x, s) for s in range(1, 61)}
    e12, e2 = range(1, 41), range(21, 41)
    out['C0b'] = {
        't_conf_hv_gt_lc_exp2': paired_t([S[s]['hv']['conf'] for s in e2], [S[s]['lc']['conf'] for s in e2]),
        't_acc_hv_gt_lc_exp12': paired_t([S[s]['hv']['acc'] for s in e12], [S[s]['lc']['acc'] for s in e12]),
        'mean_bestsets_deg_1_40': (auth[:40] * 45).mean(0).tolist(),
        'SummaryBestNoiseFits_row1': np.atleast_2d(sbf)[0].tolist(),
        'reported': {'t_conf': 3.97, 't_acc': 0.28}}

    # C1 primary on authors' fits
    Rm = np.array([rmatch(p) for p in auth])
    Rraw = (auth[:, 0] / auth[:, 1]) ** 2
    out['C1'] = {'R_match': q(Rm), 'R_match_per_observer': Rm.tolist(),
                 'frac_R_match_gt_1.21': float(np.mean(Rm > 1.21)),
                 'n_sigma_hc_below_0.45deg': int(np.sum(auth[:, 1] < 0.01)),
                 'R_match_exp12': q(Rm[:40]), 'R_match_exp3': q(Rm[40:]),
                 'R_raw': q(Rraw), 'frac_R_raw_gt_1.21': float(np.mean(Rraw > 1.21))}
    # R_acc and group accuracies (manuscript formula)
    acc = {c: np.array([S[s][c]['acc'] for s in range(1, 61)]) for c in ('base', 'lc', 'hv')}
    zb, zh = norm.ppf(np.clip(acc['base'], .501, .999)), norm.ppf(np.clip(acc['hv'], .501, .999))
    Racc = (zb / zh) ** 2
    ga = {}
    for nm, sl in (('exp12', slice(0, 40)), ('exp123', slice(0, 60))):
        b, l, h = acc['base'][sl].mean(), acc['lc'][sl].mean(), acc['hv'][sl].mean()
        ga[nm] = {'base': float(b), 'lc': float(l), 'hv': float(h), 'drop_points_lc': float(b - l),
                  'drop_points_hv': float(b - h), 'drop_relative_hv': float((b - h) / b),
                  'R_acc_from_group_means': float((norm.ppf(b) / norm.ppf(h)) ** 2)}
    out['R_acc'] = {'per_observer': q(Racc), 'frac_gt_1.21': float(np.mean(Racc > 1.21)), 'group': ga,
                    'spearman_lnRacc_lnRmatch': float(spearmanr(np.log(Racc), np.log(Rm))[0])}
    dBIC = cAIC[1, :60] - cAIC[0, :60]
    out['dBIC_noiseblind_minus_omniscient'] = {'mean': float(dBIC.mean()), 'frac_favor_noiseblind': float(np.mean(dBIC < 0)),
                                               'frac_favor_by_more_than_2': float(np.mean(dBIC < -2)),
                                               'spearman_with_lnRmatch': float(spearmanr(dBIC, np.log(Rm))[0])}

    # C0 / C1c from fits stage
    fp = os.path.join(OUT, 'fits.json')
    if os.path.exists(fp):
        F = json.load(open(fp))['subjects']
        Rre = np.array([rmatch(np.array(f['refit'])) for f in F])
        lo5 = np.array([np.quantile(f['boot_rmatch'], .05) for f in F])
        hi95 = np.array([np.quantile(f['boot_rmatch'], .95) for f in F])
        fpr = np.array([np.mean(np.array(f['perm_rmatch']) > 1.21) for f in F])
        out['C0'] = {'spearman_lnR_refit_vs_authors': float(spearmanr(np.log(Rre), np.log(Rm))[0]),
                     'median_R_refit': float(np.median(Rre)),
                     'frac_refit_nll_le_authors': float(np.mean([f['nll_refit'] <= f['nll_authors'] + 1e-6 for f in F])),
                     'median_nll_gain_over_authors': float(np.median([f['nll_authors'] - f['nll_refit'] for f in F])),
                     'trials_dropped_total': int(sum(f['n_dropped'] for f in F)),
                     'n_refit_param_at_lower_bound': int(sum(f['refit_at_bound'] for f in F)),
                     'frac_boot_fits_at_bound': float(sum(f['bound_hits_boot'] for f in F) / (60 * B_BOOT)),
                     'frac_perm_fits_at_bound': float(sum(f['bound_hits_perm'] for f in F) / (60 * B_PERM))}
        out['C1c'] = {'frac_credibly_gt_1.21': float(np.mean(lo5 > 1.21)),
                      'perm_null_frac_gt_1.21': float(fpr.mean()),
                      'perm_median_R': float(np.median([np.median(f['perm_rmatch']) for f in F])),
                      'boot_lo5_per_observer': lo5.tolist(), 'boot_hi95_per_observer': hi95.tolist(),
                      'median_boot_sd_lnR': float(np.median([np.std(np.log(f['boot_rmatch'])) for f in F])),
                      'frac_interval_contains_1.21': float(np.mean((lo5 <= 1.21) & (hi95 >= 1.21)))}

    # C2 Q estimator, Exp 1-2
    mods = load('models')
    srcs = {'human': x, 'blind': mods['mdata_blate'], 'opt': mods['mdata_opt']}
    SS = {k: (S if k == 'human' else {s: summary(v, s) for s in range(1, 61)}) for k, v in srcs.items()}
    c2 = prior_use(SS, rng)
    c2['R_match_exp12_median'] = float(np.median(Rm[:40]))
    c2['lnQhuman_over_lnQblind'] = float(np.log(c2['human']['Q_group']) / np.log(c2['blind']['Q_group']))
    out['C2'] = c2

    # C3 confidence vs prior use, Exp 2
    def deltas(Sk, src, mask_fn=None):
        dc, db, da = [], [], []
        for s in e2:
            m = None if mask_fn is None else mask_fn(src, s)
            r = Sk[s] if m is None else summary(src, s, m)
            dc.append(r['hv']['conf'] - r['lc']['conf'])
            db.append(r['lc']['bi'] - r['hv']['bi'])
            da.append(r['hv']['acc'] - r['lc']['acc'])
        return np.array(dc), np.array(db), np.array(da)
    c3 = {}
    for k in ('human', 'blind', 'opt'):
        dc, db, da = deltas(SS[k], srcs[k])
        rho = float(spearmanr(dc, db)[0])
        perm = np.array([spearmanr(dc, rng.permutation(db))[0] for _ in range(10000)])
        pr = partial_spearman(dc, db, da)
        pperm = np.array([partial_spearman(dc, rng.permutation(db), da) for _ in range(10000)])
        c3[k] = {'rho': rho, 'p_one_sided': float((np.sum(perm >= rho) + 1) / 10001),
                 'partial_rho_ctrl_dacc': pr, 'p_partial_one_sided': float((np.sum(pperm >= pr) + 1) / 10001),
                 'mean_dconf': float(dc.mean()), 'mean_dbi': float(db.mean()), 'mean_dacc': float(da.mean()),
                 'rho_dconf_lnR': float(spearmanr(dc, np.log(Rm[20:40]))[0]),
                 'rho_dbi_lnR': float(spearmanr(db, np.log(Rm[20:40]))[0])}
    # split-half reliability, human
    def half(par):
        return lambda src, s: (np.arange((src.subject == s).sum()) % 2) == par
    h0, h1 = deltas(SS['human'], x, half(0)), deltas(SS['human'], x, half(1))
    rel = {}
    for i, nm in enumerate(('dconf', 'dbi')):
        r = pearsonr(h0[i], h1[i])[0]
        rel[nm] = {'r_half': float(r), 'spearman_brown': float(max(0.0, 2 * r / (1 + r)))}
    rel['ceiling'] = float(np.sqrt(rel['dconf']['spearman_brown'] * rel['dbi']['spearman_brown']))
    c3['reliability_human'] = rel
    out['C3'] = c3
    return out, Rm


def stage_appe(Rm, out):
    rng = np.random.default_rng(SEED + 2)
    sd_tot, N, d = 0.16337449013919264, 40, np.log(1.10)
    lnk = 0.5 * np.log(Rm)
    sims = 20000
    idx = rng.integers(0, len(Rm), (sims, N))
    obs = lnk[idx] + rng.normal(0, sd_tot, (sims, N))
    m, se = obs.mean(1), obs.std(1, ddof=1) / np.sqrt(N)
    tc = tdist.ppf(0.95, N - 1)
    tost = ((m + d) / se > tc) & ((m - d) / se < -tc)
    rise = (m - d) / se > tc
    pc = {}
    for n, s in ((100, 0.20563694101926233), (200, 0.14417020222064203), (400, 0.10264143827193772)):
        f = float(np.mean(norm.cdf((np.log(Rm) - LN121) / s - 1.645)))
        pc[str(n)] = {'sd_log_ratio': s, 'expected_frac_shown_gt_1.21': f, 'recruit_for_34': int(np.ceil(34 / f))}
    out['C4'] = {'lnk_pred_mean': float(lnk.mean()), 'lnk_pred_sd': float(lnk.std(ddof=1)),
                 'lnk_pred_median': float(np.median(lnk)),
                 'P_false_equivalence': float(tost.mean()), 'P_detect_rise_beyond_bound': float(rise.mean()),
                 'precision_check': pc}
    return out


if __name__ == '__main__':
    RAW, OUT = sys.argv[1], sys.argv[2]
    STAGE = sys.argv[3] if len(sys.argv) > 3 else 'all'
    os.makedirs(OUT, exist_ok=True)
    if STAGE in ('all', 'fits'):
        stage_fits()
    if STAGE in ('all', 'behavior', 'appe'):
        out, Rm = stage_analysis()
        out = stage_appe(Rm, out)
        json.dump(out, open(os.path.join(OUT, 'results.json'), 'w'), indent=1)
        print(json.dumps({k: v for k, v in out.items() if k not in ('stamp',)}, indent=1, default=str)[:20000])
