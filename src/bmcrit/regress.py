"""Comparing recomputed unit outputs with stored ones.

compare(new, stored) walks the rows of both readings and every numeric leaf below them. Non-numeric leaves (verdicts,
reasons, placements, fixed conditions) must be equal; numeric leaves must agree to REL relative difference, taken
relative to max(|stored|, FLOOR) with FLOOR = 1, the convention of the original runs' own regression: the values are
closure exponents and their differences in nats, decided against ln(1 + eps) >= 0.00995, and a value that is zero in
exact arithmetic (an own-return loss of 1e-10 where the environment does not react) is compared absolutely.

The weakest split's name is an argmin over splits. In a model symmetric under exchanging two copies (U1 and U2, or
Sigma and Sigma2) the mirrored splits tie exactly and rounding picks the name; mirrored names count as equal, and the
value (delta) is compared as a number.

One exception: the lower edge t0. It is the inverse of a gap between two eigenvalues of a dense eigenproblem, so its
relative error is the eigensolver's absolute error divided by the gap, and it moves between LAPACK builds by more than
1e-9 where the gap is small (the regulator's regions holding I or C, whose gap is 0.001, and those whose label mode is
degenerate, where the gap is zero to rounding). t0 is therefore compared to REL_T0 relative, and two values both above
BIG (a gap that is zero to rounding) count as equal. Every such t0 lies far above every band top, so no verdict
depends on it."""
import math

REL = 1e-9
FLOOR = 1.0
REL_T0 = 1e-6
SKIP = {'sec', 'unit_sec', 'cpu_sec', 'sec_prefill', 'sec_primary', 'sec_total', 'time', 'provenance'}   # run timings and stamps
BIG = 1e6


MIRROR = {'U1': 'U2', 'U2': 'U1', 'Sg': 'Sg2', 'Sg2': 'Sg'}


def _mirror(name):
    sides = [sorted(MIRROR.get(p, p) for p in side.split('+')) for side in name.split('|')]
    return '|'.join('+'.join(s) for s in sides)


def _canon(name):
    return '|'.join('+'.join(sorted(side.split('+'))) for side in name.split('|'))


def _walk(a, b, path, out):
    if isinstance(b, dict):
        if not isinstance(a, dict): out['mismatch'].append((path, 'type')); return
        for k in set(a) | set(b):
            if k in SKIP: continue
            if k not in a or k not in b: out['mismatch'].append((path + '/' + str(k), 'missing')); continue
            _walk(a[k], b[k], path + '/' + str(k), out)
    elif isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or len(a) != len(b): out['mismatch'].append((path, 'length')); return
        for i, (x, y) in enumerate(zip(a, b)): _walk(x, y, '%s[%d]' % (path, i), out)
    elif isinstance(b, bool) or b is None or isinstance(b, str):
        if a != b and not (path.endswith('/weakest_split') and isinstance(a, str) and _canon(_mirror(a)) == _canon(b)):
            out['mismatch'].append((path, a, b))
    elif isinstance(b, (int, float)):
        if isinstance(a, bool) or not isinstance(a, (int, float)): out['mismatch'].append((path, a, b)); return
        if math.isnan(b) and math.isnan(a): return
        t0 = path.endswith('/t0')
        if t0 and a > BIG and b > BIG: out['t0_degenerate'] = out.get('t0_degenerate', 0) + 1; return
        if math.isinf(b) or math.isinf(a):
            if a != b: out['mismatch'].append((path, a, b))
            return
        r = abs(a - b) / max(abs(b), FLOOR)
        if t0:
            out['t0_max_rel'] = max(out.get('t0_max_rel', 0.0), r)
            if r > REL_T0: out['mismatch'].append((path, a, b))
            return
        out['n'] += 1
        if r > out['max_rel']: out['max_rel'] = r; out['where'] = path


def compare(new, stored, keys=('rows',)):
    out = dict(n=0, max_rel=0.0, where=None, mismatch=[])
    for k in keys: _walk(new[k], stored[k], k, out)
    out['pass'] = bool(not out['mismatch'] and out['max_rel'] <= REL)
    out['mismatch'] = out['mismatch'][:8]
    return out


# The stored runs' numbers depend on the machine as well as on the library versions: OpenBLAS picks its kernels by CPU, so
# the same NumPy and SciPy releases on another processor move values from degenerate or nearly degenerate eigenproblems past
# REL, and on chains with exactly degenerate spectra (the free spins) can change which clause excludes a region that is not
# admitted. The default comparison is therefore the portable one: every verdict equal, values within 1e-6 except where a
# spectrum is degenerate. Setting BMCRIT_STRICT=1 asks for the 1e-9 comparison, which holds on the stored runs' machine type
# with the versions in requirements.txt.
STORED_ENV = {'numpy': '2.5.3', 'scipy': '1.18.1'}
VERDICT_KEYS = ('admitted', 'selected', 'overlaps')


def strict():
    """True when BMCRIT_STRICT=1 asks for the 1e-9 comparison of the stored runs' machine."""
    import os
    return os.environ.get('BMCRIT_STRICT') == '1'


def env_note():
    import numpy, scipy
    return 'NumPy %s and SciPy %s here, %s and %s in the stored runs; the default comparison allows another machine' % (
        numpy.__version__, scipy.__version__, STORED_ENV['numpy'], STORED_ENV['scipy'])


def verdicts_equal(new, stored):
    """True when every admission, selection and overlap below the two trees is equal (the verdict level)."""
    if isinstance(new, dict) and isinstance(stored, dict):
        for k in set(new) | set(stored):
            if k in VERDICT_KEYS:
                if new.get(k) != stored.get(k): return False
            elif k in new and k in stored and not verdicts_equal(new[k], stored[k]): return False
        return True
    if isinstance(new, list) and isinstance(stored, list):
        return len(new) == len(stored) and all(verdicts_equal(a, b) for a, b in zip(new, stored))
    return True
