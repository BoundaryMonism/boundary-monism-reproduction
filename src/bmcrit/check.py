"""Run the reproduction checks and print each claim with its place in the paper, the value reproduced here, the paper's
value, and PASS or FAIL.

    python -m bmcrit.check                 all four checks (about ten minutes on one core)
    python -m bmcrit.check textbook herce  a selection: textbook, regulator, two_setters, herce
    python -m bmcrit.check --json OUT.json also write the claims as JSON

Exit status 0 when every claim passes."""
import sys, json, time

from .repro import criterion, self_record

SLICES = {
    'textbook': ('Criterion paper, Table 4: textbook cases', criterion.textbook),
    'regulator': ('Criterion paper, Section 8.7 and Appendix E: the regulator among 64 regions', criterion.regulator),
    'two_setters': ('Self-record paper, Appendix B.7: two self-records on one gain', self_record.two_setters),
    'herce': ('Self-record paper, Section 4.1: reanalysis of Herce Castanon et al.', self_record.herce),
}


def show(items):
    for c in items:
        print('  %s  %s' % ('PASS' if c['ok'] else 'FAIL', c['claim']))
        print('        %-38s here: %-34s paper: %s' % ('[' + c['where'] + ']', _s(c['got']), _s(c['paper'])))
        print('        (%s)' % c['how'])


def _s(x): return x if isinstance(x, str) else json.dumps(x)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = None
    if '--json' in argv:
        i = argv.index('--json'); out = argv[i + 1]; del argv[i:i + 2]
    names = argv or list(SLICES)
    allc = []; t00 = time.time()
    for nm in names:
        title, fn = SLICES[nm]
        print('=' * 100); print(title); t = time.time()
        log = lambda *a: print(*a, flush=True)
        C = fn(log=log)
        show(C.items); allc += C.items
        print('  -- %d claims, %d pass, %.0f s' % (len(C.items), sum(c['ok'] for c in C.items), time.time() - t), flush=True)
    nf = sum(not c['ok'] for c in allc)
    print('=' * 100)
    print('%d claims checked, %d PASS, %d FAIL (%.0f s)' % (len(allc), len(allc) - nf, nf, time.time() - t00))
    if out: json.dump(allc, open(out, 'w'), indent=1, default=str)
    return 0 if nf == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
