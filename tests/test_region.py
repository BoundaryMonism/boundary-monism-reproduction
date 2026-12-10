"""The regulator, the two-setter regulator and the redundancy model share one region module; each declares its atoms
and parts as a Layout. The stored per-region outputs of all three are compared in test_regression.py."""


def test_region_layouts_share_one_module():
    from bmcrit import region
    from bmcrit.regulator import crit
    from bmcrit.two_setters import crit2
    from bmcrit.redundancy import crit_r
    for m in (crit, crit2, crit_r):
        assert isinstance(m.LAYOUT, region.Layout) and m.span_grid is region.span_grid and m.key is region.key
