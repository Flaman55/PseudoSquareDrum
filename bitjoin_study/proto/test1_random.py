"""
test1_random.py -- the unmutated prototype against the independent reference on
many random and adversarial parameter sets, all three join variants
(u-major, cell-major, cell-major on truncated-key order).

Every case must satisfy ALL exact checks (i), (ii), (iv a/b/o/c/d), (v) and, in
addition, the exact ring-by-ring pass counts |S(q, LO, HI)| for every funnel
ring q (bit-parallel rings in u-major, sequential rings in both variants).

usage: python3 test1_random.py [seed] [n_random] [n_adv] [n_big] [n_bigN] [n_beyond]
"""
import sys
import time

import drum
import harness as H
import reference as R


def ring_by_ring(c, res, d, variant):
    rc = R.ring_counts(c.p, c.LO, c.HI)
    ok = True
    if variant == 'u':
        if d.bp:
            ok &= res.bp_tested[0] == rc[d.dprimes[-1]]
        for t, q in enumerate(d.bp):
            ok &= res.bp_passed[t] == rc[q]
    prev = d.bp[-1] if d.bp else d.dprimes[-1]
    for q in d.rest:
        ok &= res.rest_tested[q] == rc[prev] and res.rest_passed[q] == rc[q]
        prev = q
    return ok


def main():
    a = [int(x) for x in sys.argv[1:]]
    seed, nr, na, nb, nn, nx = (a + [1, 900, 450, 4, 30, 200][len(a):])[:6]
    t0 = time.time()
    cache = {}
    cases = (H.build_battery(seed, nr, na, cache, big=nb) + H.bigN_cases(seed + 1, nn, cache)
             + H.beyond_cases(seed + 2, nx, cache))
    groups = {}
    for c in cases:
        g = c.tag.split()[0]
        groups[g] = groups.get(g, 0) + 1
    print('cases: %d %s   (reference data built in %.1f s)' % (len(cases), groups, time.time() - t0))

    # what the battery exercises (independent of the prototype)
    prof = dict(HI_eq_M=0, HI_gt_M=0, window_wider_than_chunk=0, window_narrower_than_chunk=0,
                window_1=0, window_full_period=0, one_chunk=0, S_empty=0, S_has_nonsquare=0,
                LO_in_S=0, HIm1_in_S=0, HI_in_S=0, LOm1_in_S=0)
    for c in cases:
        prof['HI_eq_M'] += c.HI == c.M
        prof['HI_gt_M'] += c.HI > c.M
        prof['window_wider_than_chunk'] += c.HI - c.LO > c.W
        prof['window_narrower_than_chunk'] += c.HI - c.LO < c.W
        prof['window_1'] += c.HI - c.LO == 1
        prof['window_full_period'] += c.HI - c.LO >= c.M
        prof['one_chunk'] += c.W >= 2 * c.M
        prof['S_empty'] += not c.S
        prof['S_has_nonsquare'] += any(not R.is_square(n) for n in c.S)
        prof['LO_in_S'] += c.LO in c.S
        prof['HIm1_in_S'] += (c.HI - 1) in c.S
    lows = [c for c in cases if c.LO > 0]
    prof['LOm1_in_S'] = sum(1 for c in lows if R.S(c.p, c.LO - 1, c.LO))
    prof['HI_in_S'] = sum(1 for c in cases if R.S(c.p, c.HI, c.HI + 1))
    print('battery profile:', prof)

    total_fail = 0
    for variant in ('u', 'cell', 'cellk'):
        t1 = time.time()
        fails = 0
        cov = {}
        jhist = {}
        all4 = 0
        j0 = 0
        st = H.RingStats()
        tot = dict(pairs=0, out=0, squares=0, nonsq=0, u=0, v=0)
        for c in cases:
            d = H.make_drum(drum, c)
            res = d.run(c.LO, c.HI, variant, cov=True)
            f = H.evaluate(c, res, variant)
            f['x'] = not ring_by_ring(c, res, d, variant)
            f['dup'] = len(res.out) != len(set(res.out))          # a clean run reports nothing twice
            st.add(c, res, d, variant)
            bad = [k for k, v in f.items() if v]
            if bad:
                fails += 1
                print('FAIL %s %s  %s' % (variant, bad, c.describe()))
            for k, v in res.cov.items():
                cov[k] = cov.get(k, 0) + v
            rel = {}
            jb = -((c.HI - 1) // c.M)
            for j, n in res.jfound.items():
                rel[j - jb] = n
                jhist[j - jb] = jhist.get(j - jb, 0) + n
            all4 += c.HI <= c.M and all(rel.get(j, 0) > 0 for j in range(4))
            j0 += c.HI <= c.M and rel.get(0, 0) > 0
            tot['pairs'] += res.pairs
            tot['out'] += len(res.out)
            tot['squares'] += res.squares
            tot['nonsq'] += len(res.nonsquares)
            tot['u'] += sum(x[3] for x in res.chunks)
            tot['v'] += sum(x[2] for x in res.segs)
        zl, zh = st.worst()
        print('variant %-5s: %d cases, %d FAILED, %.1f s' % (variant, len(cases), fails, time.time() - t1))
        print('  totals: %s' % tot)
        print('  survivors by j - jmin: %s ; cases (HI<=M) with all of j=0..3 productive: %d ; with j=0 productive: %d'
              % (dict(sorted(jhist.items())), all4, j0))
        print('  coverage: %s' % dict(sorted(cov.items())))
        print('  ring statistics band (check iii, baseline): z_low_min=%+.2f  z_high_max=%+.2f' % (zl, zh))
        total_fail += fails
    print('TEST 1 %s  (%.1f s)' % ('PASSED' if not total_fail else 'FAILED', time.time() - t0))
    return 1 if total_fail else 0


if __name__ == '__main__':
    sys.exit(main())
