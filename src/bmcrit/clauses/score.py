"""Which rows change when a clause is removed, from the rows' evaluations (stored in outputs/criterion/clauses/, or
computed by this package)."""
from . import evaluate as CL, rows as RW
from ..repro.common import load_json

# the regulator's arm and the stored per-value units of the regions holding B
ARM = {'RG-design': 'design', 'RG-err': 'err_lo', 'RG-oracle': 'oracle'}


def stored(*name):
    return load_json('criterion', 'clauses', *name)


def cells_of(d):
    return {e: {tuple(k.split('+')): v for k, v in x.items()} for e, x in d.items()}


def _regulator_admitted(row):
    """Every admitted region among those holding B, per tolerance, from the regulator's stored units: the selections
    with the selection rule removed."""
    from ..repro.common import stored_units
    U = stored_units('criterion', 'regulator'); arm = ARM[row]; out = {'0.01': [], '0.05': [], '0.1': []}
    for name, d in U.items():
        for fam in ('loopv2', 'regfull'):
            head = '%s_%s_' % (fam, arm)
            if not name.startswith(head) or name[len(head):].split('+')[0] != 'B': continue
            reg = sorted(name[len(head):].split("+"))
            for x in d['rows']['CR2']:
                if x.get('admitted') and reg not in out[str(x['eps'])]: out[str(x['eps'])].append(reg)
    return {e: sorted(v) for e, v in out.items()}


def selections(row, cells=None, lazy=None):
    """{removal or 'full': {eps: selected regions}} of a row. cells: the evaluations of a small row; lazy: the
    selections of a toggle or regulator row. Both default to the stored ones."""
    if row in RW.TOGGLE or row in RW.REGULATOR:
        lazy = lazy or stored('cells', row + '.json')
        out = {r: {e: v['selected'] for e, v in x.items()} for r, x in lazy.items()}
        if row in RW.REGULATOR:
            out['SEL'] = _regulator_admitted(row)
            out['IN'] = out['full']                # every region that fails interaction holds the selected one
            out.update({r: {e: v['selected'] for e, v in x.items()} for r, x in stored('cells', row + '-BE.json').items()})
        return out
    cells = cells_of(cells or stored('cells', row + '.json'))
    return {r or 'full': {e: CL.select(x, (r,) if r else ()) for e, x in cells.items()} for r in [None] + CL.REMOVALS}


def union(sel):
    out = []
    for v in sel.values():
        for r in v:
            if r not in out: out.append(r)
    return sorted(out)


def summary(rows=None):
    """gate: rows whose full-criterion selections equal their reference; changed: per removal, the rows with any
    changed selection at some tolerance; reference: per removal, the rows whose union of selections changes."""
    ref = stored('reference.json'); rows = rows or RW.ROWS
    out = dict(gate={}, changed={r: [] for r in CL.REMOVALS}, reference={r: [] for r in CL.REMOVALS}, sel={})
    for row in rows:
        s = out['sel'][row] = selections(row)
        out['gate'][row] = union(s['full']) == sorted(sorted(r) for r in ref[row])
        for r in CL.REMOVALS:
            if any(s[r][e] != s['full'][e] for e in s['full']): out['changed'][r].append(row)
            if union(s[r]) != union(s['full']): out['reference'][r].append(row)
    return out


def hidden_pairs(a='PL', b='CT'):
    """Rows where some region fails exactly the clauses a and b at every tolerance, so that removing either alone leaves
    the selection and removing both changes it."""
    out = []
    for row in RW.ROWS:
        if row in RW.TOGGLE or row in RW.REGULATOR: continue
        cells = cells_of(stored('cells', row + '.json'))
        both = any(CL.select(x, (a, b)) != CL.select(x) for x in cells.values())
        alone = any(CL.select(x, (y,)) != CL.select(x) for x in cells.values() for y in (a, b))
        if both and not alone: out.append(row)
    return out
