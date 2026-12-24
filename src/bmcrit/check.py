"""Run the reproduction checks and print each claim with its place in the paper, the value reproduced here, the paper's
value, and PASS, DIFF (a known difference, explained), SKIP or FAIL.

    python -m bmcrit.check                  every check (about an hour on one core)
    python -m bmcrit.check --quick          every check with smaller recomputations (a few minutes); no network: the
                                            Herce Castanon reanalysis runs only on data already fetched (make fetch)
    python -m bmcrit.check textbook herce   a selection (names: SLICES)
    python -m bmcrit.check --json OUT.json  also write the claims as JSON

Exit status 0 when no claim fails. SKIP marks a claim not checked in this run (the reason is printed)."""
import sys, json, time, io, contextlib, inspect

from .repro import parameters, criterion, self_record, models, account, supplements, rows_conserved

SLICES = {
    'parameters': ('Both papers: every declared model and method parameter', parameters.parameters),
    'textbook': ('Criterion paper, Table 4: textbook cases', criterion.textbook),
    'regulator': ('Criterion paper, Section 8.7 and Appendix E: the regulator among 64 regions', criterion.regulator),
    'two_setters': ('Self-record paper, Appendix B.7: two self-records on one gain', self_record.two_setters),
    'herce': ('Self-record paper, Section 4.1: reanalysis of Herce Castanon et al.', self_record.herce),
    'holders': ('Criterion paper, Sections 3 to 7 and Table C1: the holder cases', models.holders),
    'designed': ('Criterion paper, Table 2 and Figure 3b: the designed cases', models.designed),
    'grain': ('Criterion paper, Section 8.3: the ferromagnetic grain', models.grain),
    'toggle': ('Criterion paper, Section 8.4: the genetic toggle switch', models.toggle),
    'two_objects': ('Criterion paper, Section 8.5: two objects in a bowl', models.two_objects),
    'disjointness': ('Criterion paper, Section 8.6: disjointness', models.disjointness),
    'subject_toy': ('The minimal subject model under the per-value reading', models.subject_toy),
    'figures': ('Both papers: every figure redrawn from the stored outputs', models.figures),
    'redundancy': ('Criterion paper, Section 8.7: two integral controllers on one plant', models.redundancy),
    'blankets': ('Criterion paper, Section 9 and Appendix E.5: Markov blankets on the regulator', models.blankets),
    'numerics': ('Criterion paper, Appendix D: numerics and declared constants', models.numerics),
    'regulator_conditions': ('Self-record paper, Section 3.1 and Appendix B: the regulator\'s loop conditions', self_record.regulator_conditions),
    'ports': ('Both papers: published learning rules in the regulator', self_record.ports),
    'active_inference': ('Self-record paper, Appendix F: deep parametric active inference', self_record.active_inference),
    'designs': ('Self-record paper, Appendix E: the proposed experiments\' designs', self_record.designs),
    'moment': ('Account, Section 11: the minimal model\'s moment and specious present', account.moment),
    'quality': ('Account, Section 9: the minimal model\'s quality space under a window boundary', account.quality),
    'clauses': ('Criterion paper, Section 10: one clause removed at a time', supplements.clauses),
    'settling': ('Criterion paper, Sections 8.7 and 10: the lower edge against measured settling', supplements.settling),
    'pcca': ('Criterion paper, Section 9: the two-group PCCA+ split', supplements.pcca),
    'port_clocks': ('Both papers: the published rules with their clocks sped up', supplements.port_clocks),
    'conserved': ('Criterion paper, Appendix F: exactly conserved labels', rows_conserved.conserved),
}


def show(items):
    for c in items:
        print('  %s  %s' % ('PASS' if c['ok'] else ('SKIP' if c.get('skipped') else ('DIFF' if c.get('known') else 'FAIL')), c['claim']))
        print('        %-38s here: %-34s paper: %s' % ('[' + c['where'] + ']', _s(c['got']), _s(c['paper'])))
        print('        (%s)' % c['how'] + ('; known difference: ' + c['known'] if c.get('known') else '') +
              ('; skipped: ' + c['skipped'] if c.get('skipped') else ''))


def _s(x): return x if isinstance(x, str) else json.dumps(x)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = None; quick = '--quick' in argv
    argv = [a for a in argv if a != '--quick']
    if '--json' in argv:
        i = argv.index('--json'); out = argv[i + 1]; del argv[i:i + 2]
    names = argv or list(SLICES)
    allc = []; t00 = time.time()
    for nm in names:
        title, fn = SLICES[nm]
        print('=' * 100); print(title); t = time.time()
        real = sys.stdout
        log = lambda *a: print(*a, file=real, flush=True)
        with contextlib.redirect_stdout(io.StringIO()):      # the models' own progress lines
            C = fn(log=log, quick=quick)
        for c in C.items: c.setdefault('check', nm)
        show(C.items); allc += C.items
        print('  -- %d claims, %d pass, %.0f s' % (len(C.items), sum(c['ok'] for c in C.items), time.time() - t), flush=True)
    ns = sum(bool(c.get('skipped')) for c in allc)
    nf = sum(not c['ok'] and not c.get('known') and not c.get('skipped') for c in allc)
    nd = sum(not c['ok'] and bool(c.get('known')) and not c.get('skipped') for c in allc)
    print('=' * 100)
    print('%d claims checked, %d PASS, %d DIFF (known differences, explained), %d FAIL%s (%.0f s)'
          % (len(allc) - ns, len(allc) - nf - nd - ns, nd, nf, ', %d SKIP' % ns if ns else '', time.time() - t00))
    for c in allc:
        if c.get('known') and not c['ok']: print('  DIFF  [%s] %s: here %s, paper %s' % (c['where'], c['claim'], _s(c['got']), _s(c['paper'])))
    if out: json.dump(allc, open(out, 'w'), indent=1, default=str)
    return 0 if nf == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
