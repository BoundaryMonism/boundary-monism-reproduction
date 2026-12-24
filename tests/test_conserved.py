"""Conserved labels (criterion paper, Appendix F): a fresh evaluation of one small case reproduces the stored one."""
import json
from bmcrit.conserved import run as R
from bmcrit.paths import outputs
from bmcrit import regress


def test_guard_neutral_fresh():
    out = {}
    R.run('guard_neutral', R.CASES['guard_neutral'], out)
    new = json.loads(json.dumps(out['guard_neutral'], default=float))
    st = json.load(open(outputs('criterion', 'conserved', 'results_interlock_follower_guard_neutral_guard_shielded.json')))
    cmp = regress.compare({'r': new}, {'r': st['guard_neutral']}, keys=('r',))
    if regress.strict(): assert cmp['pass'], cmp
    else: assert not cmp['mismatch'] and cmp['max_rel'] < 1e-6, cmp     # portable: verdicts equal on any machine
