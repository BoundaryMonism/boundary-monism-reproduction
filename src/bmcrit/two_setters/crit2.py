"""The regulator with two self-records's atom layout for the region module (region.py). Every atom is its own part; the label's core is part B."""
from .. import region as _R
from ..region import offdiag, assemble, span_grid, key, tau_hi, Layout   # noqa: F401  (the region module's helpers)

LAYOUT = _R.Layout(['X', 'D', 'R', 'C', 'S', 'I', 'Y', 'S2'], {'B': 'X', 'D': 'D', 'R': 'R', 'C': 'C', 'Sg': 'S', 'I': 'I', 'Y': 'Y', 'Sg2': 'S2'}, core='B')
ATOMS, PART, NAME = LAYOUT.atoms, LAYOUT.part, LAYOUT.name


def code(G, atoms): return _R.code(G, atoms, LAYOUT)


def Region(Q, G, lab, pi, parts): return _R.Region(Q, G, lab, pi, parts, LAYOUT)


def evaluate(*a, **k):
    k.setdefault('layout', LAYOUT); return _R.evaluate(*a, **k)
