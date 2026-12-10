"""The ports' C simulator compiles into a user cache directory, never into the installed package."""
import os, shutil
import pytest
from bmcrit.ports import sim


@pytest.mark.skipif(shutil.which(os.environ.get('CC', 'cc')) is None, reason='no C compiler')
def test_simulator_builds_in_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('BMCRIT_CACHE', str(tmp_path))
    so, h = sim.build()
    assert os.path.dirname(so) == str(tmp_path)
    assert not os.path.dirname(so).startswith(os.path.dirname(sim.__file__))
    lib, h2 = sim.lib(); assert h2 == h
    from bmcrit.regulator import loop
    from bmcrit.ports import rloop
    P = loop.P_of(dict(rloop.ARMS['sh'])); s = sim.Sim(P, 'sh', mode='rule')
    outs = s.replicas(1, 10.0, 50.0, 7)
    assert outs is not None
