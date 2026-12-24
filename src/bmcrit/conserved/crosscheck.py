"""The dense implementation against the package's engine at d = 1e-3 (criterion paper, Appendix F.4)."""
import types
import numpy as np, scipy.sparse as sp

from .. import engine, region, linalg as LA
from .criterion import evaluate, longrun
from . import models

EPS = [0.05, 0.2, 0.4]
CASES = [('interlock d=1e-3', lambda: models.interlock(1e-3), [['x'], ['x', 'y']]),
         ('follower d=1e-3', lambda: models.follower(1e-3), [['x'], ['x', 'h']]),
         ('guard_shielded d=1e-3', lambda: models.guard(1e-3, 0.05), [['x'], ['x', 'g']])]


def check(name, ch, regions, log=print):
    atoms = ch.names; lay = region.Layout(atoms, {a: a for a in atoms}, atoms[ch.core])
    C = types.SimpleNamespace(Region=lambda Q, G, lab, pi, parts: region.Region(Q, G, lab, pi, parts, lay),
                              span_grid=region.span_grid, key=region.key, NAME={a: a for a in atoms}, PART={a: a for a in atoms})
    Q = sp.csr_matrix(ch.Q); lab = ch.lab; pi = longrun(ch.Q, np.ones(ch.N) / ch.N)
    starts = LA.starts_of(pi, lab)
    thi, _ = region.tau_hi(Q, lab, starts, EPS, tmin=1e-3, tmax=1e7)
    Kcl = lambda U: LA.keeps_krylov(Q, lab, starts, U)
    out = []
    for parts in regions:
        res = engine.evaluate(C, LA, Q, ch.G, lab, pi, parts, EPS, thi, Kcl, log=lambda *a: None)
        mine = evaluate(ch, [atoms.index(p) for p in parts], EPS, pi=pi,
                        thi_cache={e: thi[str(e)] for e in EPS})
        for rb, rm in zip(res['rows']['CR2'], mine):
            out.append(dict(case=name, region='+'.join(parts), eps=rb['eps'], engine=rb.get('why'), dense=rm.get('why'),
                            engine_band=rb.get('band'), dense_band=rm.get('band'),
                            engine_dlaw=rb.get('dlaw'), dense_dlaw_max=rm.get('dlaw_max'),
                            engine_delta=rb.get('delta'), dense_delta_min=rm.get('delta_min')))
            log(out[-1])
    return out


def crosscheck(log=print):
    rows = []
    for name, mk, regions in CASES:
        rows += check(name, mk(), regions, log=log)
    return dict(rows=rows, agree=all(r['engine'] == r['dense'] for r in rows))
