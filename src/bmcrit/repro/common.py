"""Claims: one reported number, table entry or verdict, its place in the paper, the value reproduced here, the paper's
value, and how the reproduced value was obtained ('recomputed' from the chain, or 'stored' when read from the stored
run outputs)."""
import json, math, os, glob

from ..paths import outputs


class Claims:
    def __init__(self, slice_name):
        self.slice = slice_name; self.items = []

    def add(self, claim, where, got, paper, ok, how, known=None, skipped=None):
        """known: for a claim whose stored or recomputed value differs from the paper's printed value, the explanation.
        Such a claim prints as DIFF with the explanation and does not fail the run; it is listed in the summary.
        skipped: the reason a claim was not checked in this run (SKIP; it does not fail the run)."""
        it = dict(slice=self.slice, claim=claim, where=where, got=got, paper=paper, ok=bool(ok), how=how)
        if known and not ok: it['known'] = known
        if skipped: it.update(ok=False, skipped=skipped)
        self.items.append(it)

    def num(self, claim, where, got, paper, how, digits=None, tol=None, known=None):
        """got against a printed paper value: equal after rounding to the paper's printed digits (or within tol)."""
        if tol is None:
            d = digits if digits is not None else _decimals(paper)
            ok = got is not None and round(got, d) == round(float(paper), d)
        else:
            ok = got is not None and abs(got - float(paper)) <= tol
        self.add(claim, where, _fmt(got), paper, ok, how, known=known)


def _decimals(p):
    s = str(p)
    return len(s.split('.')[1]) if '.' in s else 0


def _fmt(x):
    if isinstance(x, float): return float('%.6g' % x)
    return x


def load_json(*parts):
    return json.load(open(outputs(*parts)))


def stored_units(*parts):
    """{unit name: stored unit output} for every unit file in outputs/<parts>/units/"""
    return {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(outputs(*parts), 'units', '*.json')))}


def selections(rows_by_region, eps_list, rule='CR2'):
    """Selection: admitted regions with no admitted proper sub-region, per tolerance."""
    sel = {}
    for e in eps_list:
        adm = [r for r, rows in rows_by_region.items() if any(x['eps'] == e and x.get('admitted') for x in rows)]
        sel[e] = sorted(r for r in adm if not any(set(q.split('+')) < set(r.split('+')) for q in adm))
    return sel


def region_name(parts, names=None):
    names = names or {}
    return '{' + ', '.join(names.get(p, p) for p in parts.split('+')) + '}'
