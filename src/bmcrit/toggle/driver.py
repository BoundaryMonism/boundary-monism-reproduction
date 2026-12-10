"""Driver for the toggle switch's run: dependency steps stats + cl -> law -> eval, a worker pool, each unit its own
process (python -m bmcrit.toggle.rerun UNIT --stage S), resumable (finished units are skipped; a crashed unit leaves
the others).

    python -m bmcrit.toggle.driver [--workers N] [--steps stats,cl,law,eval] [--stage grid|scan] [--regimes R1,R2]
                                   [--labels L1,LU,LO,L1m,LV,LOp] [--list]"""
import sys, os, json, argparse, subprocess, time, pickle
from concurrent.futures import ThreadPoolExecutor
from . import chain as CH
from . import units as RU0

OUT = RU0.OUT
ALL = ['L1', 'LU', 'LO', 'L1m', 'LV', 'LOp']


def fname(unit, ext):
    return os.path.join(OUT, unit.replace(':', '_').replace('|', '~') + ext)


def units(step, regimes, labels):
    out = []
    for R in regimes:
        if step == 'cl': out.append('cl:%s' % R); continue
        for lab in labels:
            for reg in CH.label_spec(lab)['regions']:
                rs = '+'.join(reg)
                if step == 'stats': out.append('stats:%s:%s:%s' % (R, lab, rs))
                elif step == 'eval': out.append('eval:%s:%s:%s' % (R, lab, rs))
                elif step == 'law':
                    st = json.load(open(fname('stats:%s:%s:%s' % (R, lab, rs), '.json')))
                    out += ['law:%s:%s:%s:%s' % (R, lab, rs, k) for k in st['law_keys']]
    return out


def done(u, stage):
    k = u.split(':')[0]
    if k == 'stats': return os.path.exists(fname(u, '.json'))
    if k == 'eval':
        fn = fname(u, '.json')
        return os.path.exists(fn) and (stage == 'grid' or 'intervals' in json.load(open(fn)))
    fn = fname(u, '.pkl')
    if not os.path.exists(fn): return False
    d = pickle.load(open(fn, 'rb'))
    return d.get('stage') in (stage, 'scan') or 'skipped' in d and stage == 'grid'


SIZE = {'U': 81, 'V': 81, 'OU': 2, 'OV': 2}


def law_size(u):
    """Sort key for a law unit (larger runs first): (largest block, stacked states, PA octaves below t0's range),
    from the region, the law key and the stats' t0 alone."""
    R, lab, reg, key = u.split(':')[1], u.split(':')[2], u.split(':')[3], ':'.join(u.split(':')[4:])
    reg = reg.split('+'); N = 26244
    nS = 1
    for a in reg: nS *= SIZE[a]
    if key == 'r' or key.startswith('cut='): stacked, block = N, N
    else:
        kind, arg = key.split('=', 1); nf = 1
        for a in [x for x in arg.split(',') if x]: nf *= SIZE[a]
        stacked, block = (nS * nf, nS) if kind == 'F' else (N, N // nf)
    t0 = json.load(open(fname('stats:%s:%s:%s' % (R, lab, '+'.join(reg)), '.json')))['t0']
    return (block, stacked, -t0)


def missing_laws(regimes, labels, stage):
    return [u for u in units('law', regimes, labels) if not done(u, stage)]


def run_one(u, stage, out):
    if done(u, stage): return u, 0, 0.0
    t = time.time()
    with open(os.path.join(out, 'logs', u.replace(':', '_').replace('|', '~') + '.log'), 'a') as lg:
        rc = subprocess.call([sys.executable, '-m', 'bmcrit.toggle.rerun', u, '--stage', stage, '--out', out],
                             stdout=lg, stderr=subprocess.STDOUT,
                             env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
    return u, rc, time.time() - t


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=os.cpu_count()); ap.add_argument('--out', default=OUT)
    ap.add_argument('--steps', default='stats,cl,law,eval'); ap.add_argument('--stage', default='grid')
    ap.add_argument('--regimes', default='R1,R2'); ap.add_argument('--labels', default=','.join(ALL))
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    for s in a.steps.split(','):
        us = units(s, a.regimes.split(','), a.labels.split(','))
        if a.list: print('\n'.join(us)); continue
        todo = [u for u in us if not done(u, a.stage)]
        if s == 'law':
            todo.sort(key=law_size, reverse=True)          # largest first 
        if s == 'eval':
            miss = missing_laws(a.regimes.split(','), a.labels.split(','), a.stage)
            if miss:
                print('eval refused: %d law units not done for stage %s:' % (len(miss), a.stage), flush=True)
                for u in miss: print('  missing', u, flush=True)
                sys.exit(2)
        print('step', s, 'stage', a.stage, len(us), 'units,', len(todo), 'to run', flush=True)
        with ThreadPoolExecutor(a.workers) as ex:
            for u, rc, sec in ex.map(lambda x: run_one(x, a.stage, OUT), todo):
                print(('FAIL rc=%d ' % rc if rc else 'ok ') + u, 'sec %.1f' % sec, flush=True)
