"""Regression: the packaged engine reproduces the stored unit outputs to rounding.

Every stored unit output under outputs/*/*/units/ is a test case: the unit is recomputed from its chain and both
readings' rows are compared with the stored rows (verdicts equal; numeric values within 1e-9 relative, see
bmcrit.regress). Units whose stored run took more than BMCRIT_MAX_SEC seconds (default 60) are skipped unless
BMCRIT_FULL=1; the full set takes several hours on one core."""
import os, glob, json
import numpy as np
import pytest

from bmcrit import units, regress, engine
from bmcrit.paths import outputs

FILES = sorted(glob.glob(os.path.join(outputs(), '*', '*', 'units', '*.json')))
FULL = os.environ.get('BMCRIT_FULL') == '1'
MAX_SEC = float(os.environ.get('BMCRIT_MAX_SEC', '60'))
FAMS = units.FAMILIES


FILES = [f for f in FILES if os.path.basename(f).split('_')[0] in FAMS]


def unit_of(name):
    fam = next(f for f in FAMS if name.startswith(f + '_'))
    rest = name[len(fam) + 1:]; arm, reg = rest.rsplit('_', 1)
    return '%s:%s:%s' % (fam, arm, reg)


def test_stored_units_present():
    assert len(FILES) >= 200


@pytest.mark.parametrize('path', FILES, ids=[os.path.basename(f)[:-5] for f in FILES])
def test_unit_reproduces_stored(path):
    st = json.load(open(path))
    if not FULL and st['provenance'].get('sec', 0) > MAX_SEC:
        pytest.skip('stored run took %s s; set BMCRIT_FULL=1' % st['provenance'].get('sec'))
    r = units.run_unit(unit_of(os.path.basename(path)[:-5]), log=lambda *a: None)
    cmp = regress.compare(r, st)
    assert cmp['pass'], cmp


def test_per_value_reading_is_monotone():
    """The per-value reading's Delta_law and delta are never below the larger-leak reading's, and the two agree when
    both values' keeps are equal."""
    rng = np.random.default_rng(20261209)
    for _ in range(2000):
        kq = 1 - rng.uniform(1e-4, 0.3, (2, 5)); kx = 1 - rng.uniform(1e-4, 0.6, (2, 5))
        assert (engine.loss('CR2', kq, kx) >= engine.loss('CR', kq, kx) - 1e-12).all()
        ks = np.vstack([kq[0], kq[0]]); kxs = np.vstack([kx[0], kx[0]])
        assert np.allclose(engine.loss('CR2', ks, kxs), engine.loss('CR', ks, kxs))
