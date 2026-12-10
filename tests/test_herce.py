"""The reanalysis of Herce Castanon et al.'s data. No network: runs on data already fetched (data/herce) or on the
local copy named by BMCRIT_HERCE_FALLBACK, and is skipped otherwise."""
import os, json
import pytest
from bmcrit.herce import fetch, analysis
from bmcrit.paths import outputs


def _data():
    for d in (fetch.default_dest(), os.environ.get('BMCRIT_HERCE_FALLBACK')):
        if d and fetch.verified(d): return d
    return None


@pytest.mark.skipif(_data() is None, reason='data not fetched: python -m bmcrit.herce.fetch')
def test_prior_use_ratio():
    r = analysis.prior_use_from_files(_data())
    st = json.load(open(outputs('self-record', 'herce', 'results.json')))['C2']
    for k in ('human', 'blind', 'opt'):
        assert abs(r[k]['Q_group'] - st[k]['Q_group']) <= 1e-12 * st[k]['Q_group']
        assert r[k]['ci95'] == pytest.approx(st[k]['ci95'], rel=1e-12)
    assert round(r['human']['Q_group'], 2) == 1.56
