"""Regression: the packaged engine reproduces every stored unit output to rounding.

Every stored unit output under outputs/*/*/units/ is a test case: the unit is recomputed from its chain and compared
with the stored output (both readings' rows, or the per-value re-decisions for the minimal subject model and the two
objects; verdicts equal, numbers within 1e-9 relative, see bmcrit.regress). By default only the units in FAST run;
BMCRIT_FULL=1 runs all of them (about a day on one core; split across machines with BMCRIT_SHARD=i/n)."""
import os, glob, json
import numpy as np
import pytest

from bmcrit import units, regress, engine
from bmcrit.paths import outputs

FILES = sorted(glob.glob(os.path.join(outputs(), '*', '*', 'units', '*.json')))
FULL = os.environ.get('BMCRIT_FULL') == '1'
FAST = {'redund_int.dup_X+U1+U2', 'redund_leak.single_X+D', 'two_reg_rev_B+Sg+Sg2', 'loopv2_design_clear_B+Sg', 'bb_F1_well'}
SHARD = os.environ.get('BMCRIT_SHARD')


def unit_of(name):
    fam = next(f for f in units.FAMILIES if name.startswith(f + '_'))
    rest = name[len(fam) + 1:]; arm, reg = rest.rsplit('_', 1)
    return fam, arm, reg


def selected(files):
    out = [f for f in files if FULL or os.path.basename(f)[:-5] in FAST]
    if SHARD:
        i, n = map(int, SHARD.split('/')); out = out[i::n]
    return out


def test_stored_units_present():
    assert len(FILES) == 243


@pytest.mark.parametrize('path', selected(FILES), ids=lambda p: os.path.basename(p)[:-5])
def test_unit_reproduces_stored(path):
    st = json.load(open(path)); name = os.path.basename(path)[:-5]
    fam, arm, reg = unit_of(name)
    if fam == 'toy':
        r = units.run_toy(arm, reg, name=name); cmp = regress.compare(r, st, keys=('decisions',))
    elif fam == 'bb':
        r = units.run_bb(arm, reg, name=name); cmp = regress.compare(r, st, keys=('regions',))
    else:
        r = units.run_unit('%s:%s:%s' % (fam, arm, reg), log=lambda *a: None); cmp = regress.compare(r, st)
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
