"""
harness.py -- test-case generation, independent reference data and the checks
(i)-(v).  Uses reference.py only; the prototype module is passed in, so the
same harness drives the unmutated prototype and every mutant.

Checks
  i    set(out) == S_ref(p, LO, HI) and the reported non-squares == the
       non-squares of S_ref                              (brute force / sieve)
  ii   #perfect squares found (with multiplicity) == #odd n coprime to all odd
       primes <= p with n^2 in [LO,HI)                   (independent count)
  iii  per-ring pass counts vs expectation (z-test, aggregated over a battery)
  iv   exact conservation:
         a  sum over chunks of #u == |A||B|, and sum of all u == |B|*sum(A) + |A|*sum(B)
         b  #v gathered per (chunk, j) == independent count of v in the range
         o  sum over (chunk, j) of "owned" v == 2|C||D| and their sum of values
            == 2(|D|*sum(C) + |C|*sum(D))                 (needs no reference;
            a v of chunk [U0,U1), range j is owned iff v >= HI + j*M - U1)
         c  #drum matches == #allowed classes with representative in the window
         d  (cell-major) sum over cells of the u-range length == prediction of
            the two-pointer pass
  v    cheap internal asserts a production build can afford:
         w  u-major survivor outside [LO,HI)       s  set bit on a dead slot
         r  survivor fails an exact re-test of a bit-parallel ring
         o  block not strictly increasing after the sort
         m  popcount of the window masks != sum of window sizes
         x  number of extracted candidates != popcount of the AND results
         p  popcount of the q rows of a ring != n_live*(q-1)/2
  dup  some N reported more than once (informative)
"""
import math
import random
from bisect import bisect_left

import reference as R

P_LIMIT = 113
ALLP = R.odd_primes(P_LIMIT)


class Case:
    __slots__ = ('p_d', 'p', 'split', 'n_bp', 'W', 'kbits', 'cell', 'LO', 'HI', 'tag',
                 'M', 'S', 'nonsq', 'sq', 'sq_upto', 'drum', 'nu', 'nv', 'vs', 'usum', 'vsum', 'ready')

    def __init__(self, p_d, p, split, n_bp, W, kbits, cell, LO, HI, tag=''):
        self.p_d, self.p, self.split, self.n_bp = p_d, p, split, n_bp
        self.W, self.kbits, self.cell, self.LO, self.HI, self.tag = W, kbits, cell, LO, HI, tag
        self.ready = False

    def prepare(self, lists_cache=None):
        if self.ready:
            return self
        key = (self.p_d, tuple(sorted(self.split.items())))
        if lists_cache is not None and key in lists_cache:
            M, lists, vs = lists_cache[key]
        else:
            M, lists = R.ref_lists(self.p_d, self.split)
            vs = sorted(c + d for c in lists[2] for d in lists[3])
            if lists_cache is not None:
                lists_cache[key] = (M, lists, vs)
        self.M = M
        self.nu = len(lists[0]) * len(lists[1])
        self.nv = len(vs)
        self.vs = vs
        A, B, C, D = lists
        self.usum = len(B) * sum(A) + len(A) * sum(B)          # sum of all u = a + b
        self.vsum = len(D) * sum(C) + len(C) * sum(D)          # sum of all v = c + d
        if self.HI - self.LO <= 4000:        # definition-level brute force
            self.S = frozenset(R.S_naive(self.p, self.LO, self.HI))
            self.drum = R.S_sieve(self.p_d, self.LO, self.HI, count_only=True)
        else:                                # segmented sieve, drum count from the same pass
            rc = {}
            self.S = frozenset(R.S_sieve(self.p, self.LO, self.HI, ring_cnt=rc))
            self.drum = rc[self.p_d]
        self.nonsq = sorted(n for n in self.S if not R.is_square(n))
        self.sq = R.count_squares(self.p, self.LO, self.HI)
        # sq_upto[q] = number of perfect squares of the window coprime to all odd primes <= q
        prof = R.squares_profile(self.p, self.LO, self.HI)
        tot = sum(prof.values())
        self.sq_upto = {}
        for q in R.odd_primes(self.p):
            tot -= prof[q]
            self.sq_upto[q] = tot
        assert tot == self.sq == prof[0]
        self.ready = True
        return self

    def describe(self):
        return ('p_d=%d p=%d n_bp=%d W=%d kbits=%s cell=%d LO=%d HI=%d split=%s %s'
                % (self.p_d, self.p, self.n_bp, self.W, self.kbits, self.cell, self.LO, self.HI,
                   self.split, self.tag))


def make_drum(mod, case):
    return mod.Drum(case.p_d, case.p, case.split, case.n_bp, case.W, case.kbits, case.cell)


CHECKS = ('i', 'ii', 'iva', 'ivb', 'ivo', 'ivc', 'ivd', 'vw', 'vs', 'vr', 'vo', 'vm', 'vx', 'vp', 'dup')


def evaluate(case, res, variant):
    """Compare one run with the independent reference.  Returns {check: bool flagged}."""
    f = dict.fromkeys(CHECKS, False)
    f['i'] = set(res.out) != case.S or sorted(set(res.nonsquares)) != case.nonsq
    f['dup'] = len(res.out) != len(set(res.out))
    f['ii'] = res.squares != case.sq
    f['iva'] = sum(c[3] for c in res.chunks) != case.nu or res.u_sum != case.usum
    # iv-b : per (chunk, j) the number of gathered v, range recomputed here from
    # (LO, HI, M, j) and the chunk bounds the prototype reports
    M, LO, HI, vs = case.M, case.LO, case.HI, case.vs
    got = {}
    for k, j, n, owned in res.segs:
        got[(k, j)] = got.get((k, j), 0) + n
    exp = {}
    for k, U0, U1, n_u in res.chunks:
        for j in range(-(HI // M) - 2, (4 * M - LO) // M + 2):
            a = max(0, LO + j * M - U1 + 1)
            b = min(2 * M, HI + j * M - U0)
            if a < b:
                c = bisect_left(vs, b) - bisect_left(vs, a)
                if c:
                    exp[(k, j)] = c
    f['ivb'] = {k: v for k, v in got.items() if v} != exp
    f['ivo'] = sum(s[3] for s in res.segs) != 2 * case.nv or res.v_owned_sum != 2 * case.vsum
    if variant != 'cellk':               # 'cellk' has no exact drum-match count
        f['ivc'] = res.pairs != case.drum
    if variant == 'cell':
        f['ivd'] = res.cell_inc != res.cell_inc_exp
    elif variant == 'u':
        f['vm'] = res.mask_pop != res.pairs
    f['vx'] = res.n_extracted != res.final_pop
    f['vw'] = res.viol['window'] > 0
    f['vs'] = res.viol['slot'] > 0
    f['vr'] = res.viol['recheck'] > 0
    f['vo'] = res.viol['sorted'] > 0
    f['vp'] = res.viol['rowpop'] > 0
    return f


class RingStats:
    """Check (iii): per-ring pass counts against a statistical expectation,
    aggregated over a battery.  For a ring q with T candidates tested and P
    passed, rho = (q-1)/(2q):

        low  model  P ~ T*rho                     (squares hidden: compensated by
                                                   a deficit of non-squares)
        high model  P ~ Sq_q + (T - Sq_<q)*rho    (squares fully visible; Sq_<q =
                      squares coprime to all earlier primes, Sq_q = also to q)

    Measured truth lies BETWEEN the two (the squares emerge gradually as rings
    are added), so the check is a band:  z_low >= -Z  and  z_high <= +Z,
    with z = sum(P - model) / sqrt(sum T*rho*(1-rho)).
    Cell-major bit-parallel rings see whole cells (also pairs outside the
    window), so only the low side is used for them."""

    def __init__(self):
        self.low = {}
        self.high = {}
        self.var = {}
        self.var_high = {}
        self.tested = {}

    def add(self, case, res, drum, variant):
        if case.p_d < 13:
            return        # tiny drums (< 180 classes) are not a statistical regime
        seq = [(q, res.bp_tested[t], res.bp_passed[t], variant == 'u') for t, q in enumerate(drum.bp)]
        seq += [(q, res.rest_tested[q], res.rest_passed[q], True) for q in drum.rest]
        prevq = drum.dprimes[-1] if drum.dprimes else None
        for q, tested, passed, use_high in seq:
            rho = (q - 1) / (2 * q)
            v = tested * rho * (1 - rho)
            self.low[q] = self.low.get(q, 0.0) + passed - tested * rho
            self.var[q] = self.var.get(q, 0.0) + v
            self.tested[q] = self.tested.get(q, 0) + tested
            if use_high:
                s_in = min(case.sq_upto[prevq], tested) if prevq else 0
                s_out = min(case.sq_upto[q], s_in)
                self.high[q] = self.high.get(q, 0.0) + passed - (s_out + (tested - s_in) * rho)
                self.var_high[q] = self.var_high.get(q, 0.0) + v
            prevq = q

    def zscores(self):
        zl = {q: self.low[q] / math.sqrt(self.var[q]) for q in self.low if self.var[q] > 0}
        zh = {q: self.high[q] / math.sqrt(self.var_high[q]) for q in self.high if self.var_high[q] > 0}
        return zl, zh

    def worst(self):
        zl, zh = self.zscores()
        return min(zl.values(), default=0.0), max(zh.values(), default=0.0)

    def flagged(self, zthr):
        lo, hi = self.worst()
        return lo < -zthr or hi > zthr


# ------------------------------------------------------------------ generators
def next_primes_after(p_d, n):
    return [q for q in ALLP if q > p_d][:n]


def random_split(p_d, rng):
    rings = [8] + R.odd_primes(p_d)
    while True:
        split = {r: rng.randrange(4) for r in rings}
        if len(rings) < 4 or rng.random() < 0.08 or len(set(split.values())) == 4:
            return split


def random_config(rng, p_d_choices=(3, 5, 7, 11, 13, 13, 17, 17, 17, 19, 19, 19, 23)):
    p_d = rng.choice(p_d_choices)
    split = random_split(p_d, rng)
    nf = rng.choice([1, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20])
    fun = next_primes_after(p_d, nf)
    p = fun[-1] if fun else p_d
    n_bp = rng.choice([1, len(fun), rng.randint(1, max(1, len(fun))), rng.randint(1, max(1, len(fun)))])
    n_bp = min(n_bp, len(fun), 8)
    kbits = (rng.choice([1, 2, 3, 4, 6, 8, 12, 64]), rng.choice([1, 2, 3, 4, 6, 8, 12, 64]))
    cell = rng.choice([64, 128, 256])
    return p_d, p, split, n_bp, kbits, cell


def random_W(rng, M):
    t = rng.random()
    if t < 0.08:
        return 2 * M                       # one chunk
    if t < 0.14:
        return M                           # a boundary exactly at M
    if t < 0.18:
        return 2 * M + rng.randrange(1, 50)
    nc = rng.choice([2, 3, 4, 5, 7, 10, 16, 25, 40])
    W = -(-2 * M // nc) + rng.randrange(0, 3)
    return max(1, W)


def random_window(rng, M, W):
    t = rng.randrange(9)
    if t == 0:
        return 0, M                                        # whole period
    if t == 1:
        return 0, rng.randrange(1, M + 1)                  # from 0 (j = 0 can occur)
    if t == 2:
        n = min(M, rng.randrange(1, 65))                   # tiny
        lo = rng.randrange(0, M - n + 1)
        return lo, lo + n
    if t == 3:
        hi = M - rng.randrange(0, 3)                       # HI at / just below M
        return rng.randrange(0, hi), hi
    if t == 4:
        lo = rng.randrange(0, M)
        return lo, rng.randrange(lo + 1, M + 1)
    if t == 5:
        n = max(1, min(M, W + rng.randrange(-2, 3)))       # width ~ chunk width
        lo = rng.randrange(0, M - n + 1)
        return lo, lo + n
    if t == 6:
        n = max(1, min(M, int(W * rng.choice([0.01, 0.1, 0.5, 2, 5, 20]))))
        lo = rng.randrange(0, M - n + 1)
        return lo, lo + n
    if t == 7:
        lo = rng.randrange(0, min(M, 30))                  # LO tiny
        return lo, rng.randrange(lo + 1, M + 1)
    hi = rng.randrange(M - M // 50, M + 1)                 # close to M
    lo = rng.randrange(max(0, hi - M // 3), hi)
    return lo, hi


def random_case(rng, tag='R', **kw):
    p_d, p, split, n_bp, kbits, cell = random_config(rng, **kw)
    M = R.drum_modulus(p_d)
    W = random_W(rng, M)
    LO, HI = random_window(rng, M, W)
    return Case(p_d, p, split, n_bp, W, kbits, cell, LO, HI, tag)


def adversarial_case(rng, lists_cache, tag='A'):
    """Window ends and chunk boundaries placed exactly ON an element of S (or on
    a drum-allowed class), so that every <=/< and boundary decision is exercised."""
    while True:
        p_d, p, split, n_bp, kbits, cell = random_config(rng, p_d_choices=(7, 11, 13, 13, 17, 17, 19))
        M = R.drum_modulus(p_d)
        pool = R.S(p, 0, M) if rng.random() < 0.75 else R.S(p_d, 0, min(M, 400000))
        if pool:
            break
    Ns = rng.choice(pool)
    key = (p_d, tuple(sorted(split.items())))
    if key not in lists_cache:
        Mr, lists = R.ref_lists(p_d, split)
        lists_cache[key] = (Mr, lists, sorted(c + d for c in lists[2] for d in lists[3]))
    lists = lists_cache[key][1]
    a, b, c, d = R.decompose(Ns, p_d, split, lists)
    u = a + b
    kind = rng.randrange(6)
    span = rng.choice([1, 2, 9, 100, M // 50 + 1, M // 5 + 1, M])
    if kind == 0:                         # first element exactly at LO
        LO, HI = Ns, min(M, Ns + span)
    elif kind == 1:                       # last element exactly at HI-1
        LO, HI = max(0, Ns + 1 - span), Ns + 1
    elif kind == 2:                       # element exactly at HI: must be excluded
        LO, HI = max(0, Ns - span), Ns
    elif kind == 3:                       # element exactly at LO-1: must be excluded
        LO, HI = Ns + 1, min(M, Ns + 1 + span)
    elif kind == 4:                       # single-point window
        LO, HI = Ns, Ns + 1
    else:
        LO, HI = max(0, Ns - span), min(M, Ns + span)
    if LO >= HI:
        LO, HI = Ns, Ns + 1
    align = rng.randrange(4)
    if align == 0:
        W = random_W(rng, M)
    elif align == 1:                      # u* is the FIRST u of a chunk (u* = U0)
        divs = [t for t in (1, 2, 3, 4, 5, 6, 8, 10, 12) if u % t == 0 and u // t > 0]
        W = u // rng.choice(divs) if divs and u > 0 else random_W(rng, M)
    elif align == 2:                      # u* is the LAST u of a chunk (u* = U1 - 1)
        divs = [t for t in (1, 2, 3, 4, 5, 6, 8, 10, 12) if (u + 1) % t == 0]
        W = (u + 1) // rng.choice(divs)
    else:                                 # chunk width = window width +- 1
        W = max(1, HI - LO + rng.randrange(-1, 2))
    if 2 * M // W > 60:                   # keep the number of chunks moderate
        W = random_W(rng, M)
    return Case(p_d, p, split, n_bp, W, kbits, cell, LO, HI, '%s k%d a%d' % (tag, kind, align))


def build_battery(seed, n_random, n_adv, lists_cache=None, big=0):
    rng = random.Random(seed)
    if lists_cache is None:
        lists_cache = {}
    cases = [random_case(rng) for _ in range(n_random)]
    cases += [adversarial_case(rng, lists_cache) for _ in range(n_adv)]
    for _ in range(big):                  # a few large-volume cases (ring statistics, wide words)
        p_d = 23
        split = random_split(p_d, rng)
        fun = next_primes_after(p_d, rng.choice([6, 10, 16]))
        M = R.drum_modulus(p_d)
        W = -(-2 * M // rng.choice([3, 5, 8]))
        cases.append(Case(p_d, fun[-1], split, min(len(fun), rng.choice([4, 8])), W,
                          (rng.choice([3, 8, 64]), rng.choice([3, 8, 64])), rng.choice([64, 128, 256]),
                          0, M, 'BIG'))
    for c in cases:
        c.prepare(lists_cache)
    return cases


def bigN_cases(seed, n, lists_cache=None):
    """Windows far ABOVE M and above 2^53 (so the window spans several periods of
    M and j is negative), centred on an odd square n0^2 and containing at least
    one NON-square element of S that a double-precision sqrt maps to an integer."""
    rng = random.Random(seed)
    if lists_cache is None:
        lists_cache = {}
    cases = []
    while len(cases) < n:
        p_d = rng.choice([5, 7, 7, 11])
        split = random_split(p_d, rng)
        fun = next_primes_after(p_d, rng.choice([1, 2, 3]))
        p = fun[-1]
        n0 = rng.randrange(1 << 28, 1 << 33) | 1
        half = rng.choice([500, 1500, 3000])
        LO, HI = n0 * n0 - half, n0 * n0 + half
        traps = [N for N in R.S(p, LO, HI)
                 if not R.is_square(N) and math.sqrt(N) == math.floor(math.sqrt(N))]
        if not traps:
            continue
        M = R.drum_modulus(p_d)
        c = Case(p_d, p, split, rng.randint(1, len(fun)), random_W(rng, M),
                 (rng.choice([1, 2, 4, 64]), rng.choice([1, 2, 4, 64])), rng.choice([64, 128, 256]),
                 LO, HI, 'N>2^53')
        cases.append(c.prepare(lists_cache))
    return cases


def beyond_cases(seed, n, lists_cache=None):
    """Windows that cross M or span several periods of M (general j range)."""
    rng = random.Random(seed)
    if lists_cache is None:
        lists_cache = {}
    cases = []
    for _ in range(n):
        p_d, p, split, n_bp, kbits, cell = random_config(rng, p_d_choices=(5, 7, 11, 13, 13, 17, 17))
        M = R.drum_modulus(p_d)
        W = random_W(rng, M)
        LO = rng.choice([rng.randrange(0, M), rng.randrange(0, 4 * M), M - 1, M, M + 1, 2 * M - rng.randrange(0, 3)])
        HI = LO + rng.choice([1, 2, rng.randrange(1, M), rng.randrange(1, 3 * M), M, M + 1, 2 * M])
        cases.append(Case(p_d, p, split, n_bp, W, kbits, cell, LO, HI, 'X').prepare(lists_cache))
    return cases


def run_battery(mod, cases, variant, zthr=5.0, groups=None):
    """Run every case; return (counts, n_exc, stats) with
    counts[check][group] = number of cases in which the check flagged."""
    st = RingStats()
    counts = {chk: {} for chk in CHECKS}
    n_exc = 0
    st.exc_types = {}
    for c in cases:
        g = c.tag.split()[0] if groups is None else groups(c)
        try:
            d = make_drum(mod, c)
            res = d.run(c.LO, c.HI, variant)
        except Exception as e:
            n_exc += 1
            st.exc_types[type(e).__name__] = st.exc_types.get(type(e).__name__, 0) + 1
            continue
        f = evaluate(c, res, variant)
        st.add(c, res, d, variant)
        for chk, v in f.items():
            if v:
                counts[chk][g] = counts[chk].get(g, 0) + 1
    return counts, n_exc, st
