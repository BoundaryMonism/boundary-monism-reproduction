"""Small recomputations of each model family against its stored outputs (each under a minute)."""
import json
import numpy as np
import pytest

from bmcrit import regress
from bmcrit.paths import outputs


def load(*p): return json.load(open(outputs(*p)))


def same(a, b):
    c = regress.compare({'a': a}, {'a': b}, keys=('a',)); assert c['pass'], c


def test_designed_slaved_unit():
    from bmcrit.dense import criterion as DC
    r = DC.run_designed(rows=[('T4g', 'M4_slaved', 'u1 u2 u3', 'held')])[0]
    same(r, [x for x in load('criterion', 'designed', 'rows.json') if x['case'] == 'M4_slaved'][0])


def test_holder_fixed_bowl():
    from bmcrit.dense import stable
    r = stable.regenerate(['fixed bowl'], log=lambda *a: None)['records']
    same(r, [x for x in load('criterion', 'holders', 'records.json') if x['case'] == 'fixed bowl'])


def test_grain_small_arm():
    from bmcrit.grain import grain as G
    from bmcrit.spins import engine as E
    r = E.jsonable(G.run_arm('G_N4_J3')); E._CURVES.clear()
    same(r['items'], load('criterion', 'grain', 'arm_G_N4_J3.json')['items'])


def test_disjointness_free_spins():
    from bmcrit.disjoint import run as D
    from bmcrit.spins import engine as E
    r = E.jsonable(D.run_arm('VD_2.2', D.ARMS['VD_2.2'], True, write=False)); E._CURVES.clear()
    st = load('criterion', 'disjointness', 'arm_VD_2.2.json')
    a, b = {k: r[k] for k in ('primary', 'sweep')}, {k: st[k] for k in ('primary', 'sweep')}
    if regress.stored_env(): same(a, b)
    else: assert regress.verdicts_equal(a, b)      # degenerate spectra: values depend on the LAPACK build


def test_toggle_region_statistics():
    from bmcrit.toggle import rerun
    from bmcrit.toggle.compat import curve_rule
    with curve_rule():
        r = json.loads(json.dumps(rerun.u_stats('R2', 'LU', 'U'), default=float))
    same(r, load('criterion', 'toggle', 'stats_R2_LU_U.json'))


def test_two_objects_evaluation():
    from bmcrit.two_objects import evaluate as V
    r = json.loads(json.dumps(V.run_case('F1_well'), default=float)); st = load('criterion', 'two-objects', 'eval_F1_well.json')
    same({k: r[k] for k in ('grid', 'intervals', 'static')}, {k: st[k] for k in ('grid', 'intervals', 'static')})


def test_toggle_curve_rule_is_scoped():
    """The toggle code's curve rule must not leak into the textbook engine."""
    from bmcrit.textbook import engine as T
    from bmcrit.toggle.compat import curve_rule
    before = T.Curve.__init__
    with curve_rule(): assert T.Curve.__init__ is not before
    assert T.Curve.__init__ is before


def test_figures_content(tmp_path):
    """Every figure redrawn plots the same content as the published one (pixels depend on the matplotlib build)."""
    pytest.importorskip('matplotlib')
    from bmcrit.figures.__main__ import draw
    ref = load('figures', 'content.json')
    for paper in ('criterion', 'self_record'):
        fp = {}
        draw(paper, str(tmp_path / paper), fp)
        assert {k: fp[k] for k in ref[paper]} == ref[paper]


def test_numerics_floor_and_curves():
    """Appendix D: floor sensitivity and closure-curve statistics from the stored outputs equal the stored tables."""
    from bmcrit import numerics as N, regress
    r = N.tables(); st = N.stored()
    for k in ('textbook', 'two objects', 'toggle', 'grain', 'regulator', 'holders'):
        assert r['floor'][k]['n_admitted'] == st['floor'][k]['n_admitted']
        assert len(r['floor'][k]['lost_ln10']) == len(st['floor'][k]['lost_ln10'])
    c = regress.compare({'a': r['monotone']}, {'a': {k: st['monotone'][k] for k in r['monotone']}}, keys=('a',))
    assert c['pass'], c


def test_designs():
    from bmcrit.designs import similarity as S
    st = load('self-record', 'designs', 'similarity.json')
    assert round(S.fisher_rao_ratio(2.0), 2) == 1.25 and round(S.fisher_rao_ratio(5.0), 2) == 1.35
    assert S.sd_ln_shift_ratio(100)[1] == st['precision_check']['100'][1]

