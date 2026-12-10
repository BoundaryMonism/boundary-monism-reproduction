"""Draw every figure of a paper: python -m bmcrit.figures criterion|self_record [OUTDIR] (default runs/figures/PAPER).

draw() also returns each figure's content fingerprint: a hash of what is plotted (axis limits, every line's and
marker's coordinates, every patch's corners, every arrow's end points and every text string, numbers to ten significant digits). The pixels
of a PNG depend on the renderer build (font metrics move the layout by a few pixels between matplotlib builds of
the same version); the fingerprint depends only on the data and the code that places it."""
import sys, os, json, hashlib, importlib, contextlib
from ..paths import run_dir


def _r(x):
    import numpy as np
    a = np.asarray(x, float).ravel()
    return ['%.10g' % v for v in a]


def content(fig):
    out = []
    for ax in fig.axes:
        out.append(['axes', _r(ax.get_xlim()), _r(ax.get_ylim()), ax.get_xscale(), ax.get_yscale()])
        for l in ax.get_lines(): out.append(['line', _r(l.get_xydata()), l.get_label() if not l.get_label().startswith('_') else ''])
        for c in ax.collections:
            off = c.get_offsets()
            out.append(['collection', _r(off) if len(off) else [], [_r(p.vertices) for p in c.get_paths()[:200]]])
        for p in ax.patches:
            if hasattr(p, '_posA_posB'):           # an arrow: its end points (its drawn path is clipped to text boxes)
                out.append(['arrow', _r(p._posA_posB) if p._posA_posB is not None else []])
            else:
                out.append(['patch', _r(p.get_patch_transform().transform(p.get_path().vertices))])
        for t in ax.texts: out.append(['text', t.get_text(), _r(t.get_position())])
        out.append(['labels', ax.get_title(), ax.get_xlabel(), ax.get_ylabel(),
                    [t.get_text() for t in ax.get_xticklabels()], [t.get_text() for t in ax.get_yticklabels()]])
    out.append(['figtexts', [t.get_text() for t in fig.texts]])
    return out


def fingerprint(fig):
    return hashlib.sha256(json.dumps(content(fig)).encode()).hexdigest()


@contextlib.contextmanager
def _capture(store):
    from matplotlib.figure import Figure
    orig = Figure.savefig

    def savefig(self, fname, *a, **k):
        r = orig(self, fname, *a, **k)
        store[os.path.basename(str(fname))] = fingerprint(self)
        return r
    Figure.savefig = savefig
    try: yield
    finally: Figure.savefig = orig


def draw(paper, out_dir=None, fingerprints=None):
    """draws every figure of the paper into out_dir; fills fingerprints (a dict) with each file's content hash"""
    out_dir = out_dir or run_dir(os.path.join('figures', paper))
    pkg = importlib.import_module('bmcrit.figures.' + paper)
    done = []; fp = {} if fingerprints is None else fingerprints
    with _capture(fp):
        for n in pkg.FIGURES:
            importlib.import_module('bmcrit.figures.%s.%s' % (paper, n)).make(out_dir)
            done.append(os.path.join(out_dir, n + '.png'))
    return done


if __name__ == '__main__':
    for p in draw(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None): print(p)
