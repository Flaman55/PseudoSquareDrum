"""
test2_pseudosquares.py -- pseudosquares L_p (least non-square N = 1 mod 8 that is
a nonzero quadratic residue mod every odd prime <= p) computed with the
prototype on increasing windows [0,2^6), [2^6,2^7), ... and compared, window
by window, with the independent sieve (full set equality, square counts) and
with the values recalled by the orchestrator.

For every window up to two drum sizes are used:
  'prod'  the smallest drum (p_d <= min(p,31)) with M >= HI      -> j in {0,1,2,3}
  'multi' the largest drum with M <= HI/4 and at most 64 periods  -> general j
each with both join variants and randomly drawn splits / chunk widths / cells.

usage: python3 test2_pseudosquares.py [pmax=103] [seed=7]
"""
import random
import sys
import time

import drum
import harness as H
import reference as R

RECALLED = {3: 73, 5: 241, 7: 1009, 11: 2641, 13: 8089, 17: 18001, 19: 53881, 23: 87481,
            29: 117049, 31: 515761, 37: 1083289, 41: 3206641, 43: 3818929, 47: 9257329,
            53: 22000801, 59: 48473881, 61: 48473881, 67: 175244281, 71: 427733329,
            73: 427733329, 79: 898716289, 83: 2805544681, 89: 2805544681, 97: 2805544681,
            101: 10310263441}


def drum_choices(p, lo, hi):
    cands = [q for q in R.odd_primes(min(p, 31))]
    out = []
    prod = [q for q in cands if R.drum_modulus(q) >= hi]
    if prod:
        out.append(('prod', prod[0]))
    multi = [q for q in cands if R.drum_modulus(q) * 4 <= hi and (hi - lo) <= 64 * R.drum_modulus(q)]
    if multi:
        out.append(('multi', multi[-1]))
    if not out:
        out.append(('other', cands[-1]))
    return out


def main():
    pmax = int(sys.argv[1]) if len(sys.argv) > 1 else 103
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    rng = random.Random(seed)
    t0 = time.time()
    ok = True
    table = []
    nruns = 0
    for p in R.odd_primes(pmax):
        lo, hi = 0, 64
        tp = time.time()
        while True:
            rc = {}
            ref = R.S_sieve(p, lo, hi, ring_cnt=rc)
            ref_set = frozenset(ref)
            ref_non = [n for n in ref if not R.is_square(n)]
            ref_sq = R.count_squares(p, lo, hi)
            assert ref_sq == len(ref) - len(ref_non)
            for kind, p_d in drum_choices(p, lo, hi):
                M = R.drum_modulus(p_d)
                fun = [q for q in R.odd_primes(p) if q > p_d]
                for variant in ('u', 'cell'):
                    split = H.random_split(p_d, rng)
                    n_bp = min(len(fun), rng.choice([1, 4, 8, 8, 12]))
                    W = -(-2 * M // rng.choice([1, 2, 3, 5, 8, 13]))
                    d = drum.Drum(p_d, p, split, n_bp, W, (rng.choice([2, 6, 64]), rng.choice([2, 6, 64])),
                                  rng.choice([64, 128, 256]))
                    res = d.run(lo, hi, variant)
                    nruns += 1
                    good = (set(res.out) == ref_set and len(res.out) == len(ref) and res.squares == ref_sq
                            and res.nonsquares == ref_non and not any(res.viol.values())
                            and res.pairs == rc[p_d]
                            and sum(c[3] for c in res.chunks) == len(d.lists[0][0]) * len(d.lists[1][0])
                            and sum(s[3] for s in res.segs) == 2 * len(d.lists[2][0]) * len(d.lists[3][0])
                            and res.n_extracted == res.final_pop)
                    if not good:
                        ok = False
                        print('MISMATCH p=%d window=[%d,%d) %s p_d=%d variant=%s split=%s W=%d'
                              % (p, lo, hi, kind, p_d, variant, split, W))
            if ref_non:
                Lp = ref_non[0]
                break
            lo, hi = hi, hi * 2
        rec = RECALLED.get(p)
        status = 'no recalled value' if rec is None else ('= recalled' if rec == Lp else 'DIFFERS from recalled %d' % rec)
        if rec is not None and rec != Lp:
            ok = False
        table.append((p, Lp, lo, hi, ref_sq, status))
        print('p=%3d  L_p=%12d  found in [2^%d,2^%d)  squares in that window=%5d  %s   (%.1f s)'
              % (p, Lp, lo.bit_length() - 1 if lo else 0, hi.bit_length() - 1, ref_sq, status, time.time() - tp))
    print('%d prototype runs, every window: set equality + square count + non-square list + conservation' % nruns)
    print('TEST 2 %s  (%.1f s)' % ('PASSED' if ok else 'FAILED', time.time() - t0))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
