"""The designed cases' two propagators (criterion paper, Table D1): eigendecomposition against the dense Pade
exponential, on D_cl, D(Q_r) and every frozen or averaged law, at every span of Gamma_eps for each row and grid eps;
eta is the largest difference in units of ln(1+eps). About 3 minutes on one core.

    python -m bmcrit.dense.eta [OUT.json]     the stored result is outputs/criterion/designed/eta.json"""
import sys, os, json, math
import numpy as np, scipy.linalg as la

from . import rows as R
from . import criterion as C
from ..paths import run_dir


def run(log=print):
    out = []
    for src, case, region, truth in R.ROWS:
        C._CACHE.clear()
        B = C.build(src, case, region); B['FL'] = C.flaws(B); B['Pe_r'] = R.Pe(B, B['pir'])
        with C.numerics(USE_EXPM=True):
            pade = C.flaws(B)
        q = C.qsd_check(B); t0 = q['t_mix'] if q['t_mix'] > 0 else q['t_min']
        for eps in C.GRID:
            thi = C.evaluate(B, eps, t0)['tau_hi']
            if not (math.isfinite(thi) and thi >= t0): continue
            tol = math.log(1 + eps); worst = 0.0
            for t in C.span_grid(thi, t0, eps):
                for key, Q in (('cl', B['Q']), ('r', B['Qr'])):
                    E = la.expm(Q * t)
                    k = [float(B['starts'][a] @ E @ (B['lab'] == a)) for a in (0, 1)]
                    worst = max(worst, abs(C.Dval(B, key, t) + math.log(max(1 - min(k), 1e-300))))
                for F, law in B['FL'].items():
                    worst = max(worst, abs(law.D(t) - pade[F].D(t)))
            out.append(dict(case=case, region=region, eps=eps, eta=float(worst / tol)))
        log('  %s {%s}' % (case, region))
    return out


if __name__ == '__main__':
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(run_dir('designed'), 'eta.json')
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    json.dump(run(), open(p, 'w'), indent=1)
    print('wrote', p)
