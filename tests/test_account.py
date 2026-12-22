"""Small recomputations of the computations behind the Account against their stored outputs."""
import json

from bmcrit import regress
from bmcrit.paths import outputs


def load(*p): return json.load(open(outputs(*p)))


def same(a, b):
    c = regress.compare({'a': json.loads(json.dumps(a, default=float))}, {'a': b}, keys=('a',)); assert c['pass'], c


def test_moment_held_arm():
    from bmcrit.moment import chain, run
    r = run.held_arm(chain.world_params('one', q=0.002, lam=20.0), 20.0, 7.07)
    same(r, load('account', 'moment', 'runs', 'one_lam20_q0.002.json')['result']['H7.07'])


def test_moment_criteria():
    from bmcrit.moment import analyze
    same(analyze.analyse_runs(outputs('account', 'moment', 'runs')), load('account', 'moment', 'analysis.json'))


def test_quality_window():
    from bmcrit.quality import window, opening
    same(window.run(), load('account', 'quality', 'window.json'))
    same(opening.run(), load('account', 'quality', 'opening.json'))
