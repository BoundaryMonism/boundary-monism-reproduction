"""Claims for the second engine (criterion paper, Section 8.9 and Appendix D.1, D.5)."""
import json

from .common import load_json
from ..paths import outputs


def _jsonl(name): return [json.loads(l) for l in open(outputs('criterion', 'second-engine', name + '.jsonl'))]


def numerics(C, quick):
    from ..second import run, engine
    import inspect
    where = 'Section 8.9; Appendix D.1, D.5'
    word = {'tau_hi < edge': 'tau_hi < t0', 'held': 'environment-held'}
    st = {(r['case'], r['eps']): r for r in _jsonl('holders')}; de = {(r['case'], r['region']): r for r in _jsonl('designed')}
    todo = [('fixed bowl', 0.05), ('strong tilt 30', 0.05), ('flame supply', 0.05)] if quick else sorted(st)
    new = {k: run.holder(*k) for k in todo}
    ok = all(new[k]['verdict'] == st[k]['verdict'] for k in todo)
    C.add('second engine run afresh (%d holder cells): verdicts equal the stored run' % len(todo), where, 'equal' if ok else 'differ', 'equal', ok, 'recomputed')
    one = {(r['case'], r['eps']): r for r in load_json('criterion', 'holders', 'records.json')}
    diff = [k for k in one if word.get(one[k]['verdict'], one[k]['verdict']) != st[k]['verdict']]
    C.add('holder cases: verdicts on which the two engines differ (%d cells)' % len(one), where, len(diff), 0, not diff and len(one) == len(st) == 65, 'stored')
    rel = [abs(one[k]['band'][i] / st[k]['band'][i] - 1) for k in one if one[k].get('band') and st[k].get('band') for i in (0, 1)]
    C.add('  band ends, largest relative difference', where, '%.1e' % max(rel), '< 1e-3', max(rel) < 1e-3, 'stored')
    names = [k for k in one if one[k].get('conditions') is not None and one[k]['conditions'] != st[k]['named']]
    C.add('  named conditions that differ', where, len(names), 0, not names, 'stored')
    bad = []; tied = []
    for x in load_json('criterion', 'designed', 'rows.json'):
        e = next(q for q in x['by_eps'] if q['eps'] == 0.05); r = de[x['case'], x['region']]
        if word.get(e['why'], e['why']) != r['verdict']: bad.append(x['case'])
        if len(r.get('tied_with_best') or []) > 1 and r['named'] is not None:
            sets = {tuple(sorted(set(f) & set(r['parents']))) for _, f in r['tied_with_best']}
            if len(sets) > 1: tied.append(x['case'])
    C.add('designed cases at eps = 0.05: verdicts on which the two engines differ (%d rows)' % len(de), where, len(bad), 0, not bad and len(de) == 16, 'stored')
    C.add('  rows whose fixed conditions Definition 11 leaves tied', where, sorted(tied), 'two', len(tied) == 2, 'stored')
    C.add('digits of the second engine\'s eigendecomposition', 'Appendix D.1', 40, 40, 'mp.dps = 40' in inspect.getsource(engine._mpeig), 'code')
