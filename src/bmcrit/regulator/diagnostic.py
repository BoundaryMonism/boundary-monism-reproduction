"""Appendix E.2's diagnostic of {B, R, Y}'s own-return failure in the regulator: the closure exponent of the replaced law,
of the replaced law with I's reaction restored (I's moves left as the chain has them), of the chain, and of the chain with
I's moves alone averaged over the region's balanced marginal.

    python -m bmcrit.regulator.diagnostic      writes outputs/criterion/regulator/diagnostic.json"""
import time
import numpy as np
from .. import units, linalg as LA
from ..paths import outputs
from ..region import assemble
from . import crit

I = crit.ATOMS.index('I')
SPAN_MAX = 60.0


def main():
    t0 = time.time()
    C, LA_, Q, G, lab, pi, thi, eps = units.stationary_for(units.setup('loopv2', 'design'))
    Rg = C.Region(Q, G, lab, pi, ['B', 'R', 'Y'])
    r, c, v = Rg.r, Rg.c, Rg.v
    im = G[I][r] != G[I][c]

    def part(m):
        """the replaced law built from the moves m alone"""
        X = C.Region(Q, G, lab, pi, ['B', 'R', 'Y']); X.r, X.c, X.v = r[m], c[m], v[m]
        return X.replaced()

    def plus(M, m):
        M = M.tocoo(); off = M.row != M.col
        return assemble(Q.shape[0], np.concatenate([M.row[off], r[m]]), np.concatenate([M.col[off], c[m]]),
                        np.concatenate([M.data[off], v[m]]))
    top = float(thi['0.01'])
    spans = sorted(set([float(x) for x in np.geomspace(0.1, SPAN_MAX, 40)] + [top, 5.2]))

    def D(M, ts):
        k = LA.keeps_krylov(M, lab, Rg.starts, ts)
        return [float(x) for x in -np.log(1 - k.min(0))]
    out = dict(region=['B', 'R', 'Y'], span_top=top, spans=spans,
               D_replaced_top=D(Rg.replaced(), [top])[0],
               D_replaced_I_restored_top=D(plus(part(~im), im), [top])[0],
               D_replaced_at_5p2=D(Rg.replaced(), [5.2])[0],
               D_replaced_I_restored_at_5p2=D(plus(part(~im), im), [5.2])[0])
    out['D_chain'] = D(Q, spans)
    out['D_chain_I_averaged'] = D(plus(part(im), ~im), spans)
    out['sec'] = round(time.time() - t0)
    units.jdump(out, outputs('criterion', 'regulator', 'diagnostic.json'))
    print(out['D_replaced_top'], out['D_replaced_I_restored_top'], out['D_replaced_at_5p2'], out['D_replaced_I_restored_at_5p2'],
          max(abs(a - b) for a, b in zip(out['D_chain'], out['D_chain_I_averaged'])), out['sec'])


if __name__ == '__main__':
    main()
