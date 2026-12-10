"""Draw every figure of a paper: python -m bmcrit.figures criterion|self_record [OUTDIR] (default runs/figures/PAPER)."""
import sys, os, importlib
from ..paths import run_dir


def draw(paper, out_dir=None):
    out_dir = out_dir or run_dir(os.path.join('figures', paper))
    pkg = importlib.import_module('bmcrit.figures.' + paper)
    done = []
    for n in pkg.FIGURES:
        importlib.import_module('bmcrit.figures.%s.%s' % (paper, n)).make(out_dir)
        done.append(os.path.join(out_dir, n + '.png'))
    return done


if __name__ == '__main__':
    for p in draw(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None): print(p)
