"""The shared engines the toggle code uses: the textbook engine (tb: stationary solve, region quantities, window,
propagators, Curve), the dense criterion (dcrit: gate, candidate spans) and the Talbot contour inversion.

The toggle code reads closure curves in which one label value can never leave under a law (its leak exactly 0 at every
span); the closure exponent reads the leakier value, so the value that never leaves does not enter it. The textbook
engine's Curve needs both rows > 0. curve_rule() switches Curve to keep such curves while the toggle code runs and
restores it on exit, so the textbook engine's results in the same process are unchanged."""
import contextlib
import numpy as _np
from scipy.interpolate import CubicSpline as _CS
from ..textbook import engine as tb
from ..dense import criterion as dcrit
from . import talbot


def _curve_init(self, ts, L):
    self.ts = ts; self.L = L
    ok = (L > 1e-300).any(0)
    lt = _np.log(ts[ok]); self.lo = lt[0]
    self.sp = [_CS(lt, _np.log(_np.maximum(L[p, ok], 1e-300))) for p in range(L.shape[0])]


@contextlib.contextmanager
def curve_rule():
    old = tb.Curve.__init__
    tb.Curve.__init__ = _curve_init
    try:
        yield
    finally:
        tb.Curve.__init__ = old
