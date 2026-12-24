"""Evaluate rows of the clause-removal runs afresh and write them to the run folder:
    python -m bmcrit.clauses.run [ROW ...]      (default: every row but the toggle's and the regulator's)"""
import sys, os, json

from . import rows as RW, two_objects, large
from ..paths import run_dir


def cells(row):
    return two_objects.cells(row) if row in RW.TWO_OBJECTS else RW.small(row)


def main(argv=None):
    names = list(sys.argv[1:] if argv is None else argv) or [r for r in RW.ROWS if r not in RW.TOGGLE + RW.REGULATOR]
    out = run_dir('clauses'); os.makedirs(out, exist_ok=True)
    for row in names:
        if row in RW.TOGGLE or row in RW.REGULATOR:
            res = large.lazy_row(row)
        else:
            res = {row: cells(row)}
        for stem, d in res.items():
            json.dump(d, open(os.path.join(out, stem + '.json'), 'w'), indent=1, default=float)
        print(row, 'done', flush=True)


if __name__ == '__main__':
    main()
