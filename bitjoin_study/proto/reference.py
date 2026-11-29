"""
reference.py -- independent reference for the scaled pseudosquare problem.

Shares NO code with drum.py (own prime generation, own quadratic-residue test,
own list construction).  Two implementations of the target set

    S(p, LO, HI) = { N in [LO,HI) : N = 1 mod 8 and N is a nonzero quadratic
                     residue mod every odd prime q <= p }

  S_naive : the definition, one N at a time (set-of-squares membership)
  S_sieve : segmented bit sieve over k (N = 8k+1), periodic byte patterns

plus independent counts used by the conservation checks.
"""
import math
import re


def odd_primes(p):
    return [n for n in range(3, p + 1, 2)
            if all(n % d for d in range(3, math.isqrt(n) + 1, 2))]


def qr_set(q):
    return frozenset(x * x % q for x in range(1, q))


def S_naive(p, lo, hi):
    tests = [(q, qr_set(q)) for q in odd_primes(p)]
    out = []
    n = lo + ((1 - lo) % 8)
    while n < hi:
        if all((n % q) in s for q, s in tests):
            out.append(n)
        n += 8
    return out


_PAT = {}


def _pattern(q):
    """q bytes = 8q bits; bit k (LSB-first inside each byte) is set iff 8k+1 is a
    nonzero square mod q.  The pattern has period q in k, hence q bytes."""
    pat = _PAT.get(q)
    if pat is None:
        s = qr_set(q)
        pat = bytes(sum((((64 * b + 8 * i + 1) % q) in s) << i for i in range(8))
                    for b in range(q))
        _PAT[q] = pat
    return pat


_NZ = re.compile(rb'[^\x00]')
_BIG = {}


def _segment(q, B, nb):
    """Bit pattern of prime q for the nb bytes starting at byte B, as an int."""
    key = (q, nb)
    big = _BIG.get(key)
    if big is None:
        if len(_BIG) > 400:
            _BIG.clear()
        big = _BIG[key] = memoryview(_pattern(q) * (nb // q + 2))
    off = B % q
    return int.from_bytes(big[off:off + nb], 'little')


def S_sieve(p, lo, hi, count_only=False, seg_bytes=1 << 15, ring_cnt=None):
    """Elements of S(p, lo, hi) (or their number).  If ring_cnt is a dict it
    receives {q: |S(q, lo, hi)|} for every odd prime q <= p."""
    qs = odd_primes(p)
    k0 = max(0, -((1 - lo) // 8))          # least k with 8k+1 >= lo
    k1 = -((1 - hi) // 8)                  # least k with 8k+1 >= hi
    out = []
    cnt = 0
    if ring_cnt is not None:
        for q in qs:
            ring_cnt.setdefault(q, 0)
    if k1 <= k0:
        return 0 if count_only else out
    B = k0 >> 3
    Bend = (k1 + 7) >> 3
    while B < Bend:
        nb = min(seg_bytes, Bend - B)
        acc = (1 << (8 * nb)) - 1
        if 8 * B < k0:
            acc &= ~((1 << (k0 - 8 * B)) - 1)
        if 8 * (B + nb) > k1:
            acc &= (1 << (k1 - 8 * B)) - 1
        for q in qs:
            acc &= _segment(q, B, nb)
            if not acc:
                break
            if ring_cnt is not None:
                ring_cnt[q] += acc.bit_count()
        if acc:
            if count_only:
                cnt += acc.bit_count()
            else:
                data = acc.to_bytes(nb, 'little')
                for m in _NZ.finditer(data):
                    pos = m.start()
                    byte = data[pos]
                    for i in range(8):
                        if byte >> i & 1:
                            out.append(8 * (8 * (B + pos) + i) + 1)
        B += nb
    return cnt if count_only else out


def ring_counts(p, lo, hi, seg_bytes=1 << 15):
    """{q: |S(q, lo, hi)|} for every odd prime q <= p.
    (Exact per-ring pass counts for the small-scale ring-by-ring comparison.)"""
    cnt = {}
    S_sieve(p, lo, hi, count_only=True, seg_bytes=seg_bytes, ring_cnt=cnt)
    return cnt


def S(p, lo, hi):
    """Dispatch: definition-level loop for small windows, sieve otherwise."""
    if hi - lo <= 4000:
        return S_naive(p, lo, hi)
    return S_sieve(p, lo, hi)


def is_square(n):
    r = math.isqrt(n)
    return r * r == n


def count_squares(p, lo, hi):
    """Number of odd n >= 1, coprime to every odd prime <= p, with lo <= n^2 < hi.
    (These are exactly the perfect squares in S(p, lo, hi).)"""
    if hi <= 0:
        return 0
    qs = odd_primes(p)
    n0 = math.isqrt(lo - 1) + 1 if lo > 0 else 0
    n1 = math.isqrt(hi - 1)
    c = 0
    for n in range(n0 | 1, n1 + 1, 2):
        if all(n % q for q in qs):
            c += 1
    return c


def squares_profile(p, lo, hi):
    """{q: number of odd n with lo <= n^2 < hi whose least odd prime factor is q}
    for the odd primes q <= p, and under key 0 the n coprime to all of them."""
    qs = odd_primes(p)
    prof = dict.fromkeys([0] + qs, 0)
    if hi <= 0:
        return prof
    n0 = math.isqrt(lo - 1) + 1 if lo > 0 else 0
    n1 = math.isqrt(hi - 1)
    for n in range(n0 | 1, n1 + 1, 2):
        for q in qs:
            if n % q == 0:
                prof[q] += 1
                break
        else:
            prof[0] += 1
    return prof


def pseudosquare_bruteforce(p, limit):
    """Least non-square in S(p, 0, limit) or None (scans doubling windows)."""
    lo, step = 0, 1 << 16
    while lo < limit:
        hi = min(limit, lo + step)
        for n in S_sieve(p, lo, hi):
            if not is_square(n):
                return n
        lo, step = hi, step * 2
    return None


# ---------------------------------------------------------------- drum lists
def drum_modulus(p_d):
    m = 8
    for q in odd_primes(p_d):
        m *= q
    return m


def ref_lists(p_d, split):
    """The four CRT-lift lists, built WITHOUT idempotents or modular inverses:
    list X = { x in [0,M) : x = 0 mod every ring not in X, x allowed mod every
    ring in X }.  Elements are multiples of step = M / m_X; the admissible
    multipliers t in [0, m_X) are grown ring by ring."""
    rings = [8] + odd_primes(p_d)
    M = drum_modulus(p_d)
    allowed = {8: frozenset([1])}
    for q in rings[1:]:
        allowed[q] = qr_set(q)
    lists = []
    for X in range(4):
        mine = [r for r in rings if split[r] == X]
        mX = 1
        for r in mine:
            mX *= r
        step = M // mX
        ts = [0]
        m = 1
        for r in mine:
            ok = allowed[r]
            ts = [t + m * k for t in ts for k in range(r) if (step * (t + m * k)) % r in ok]
            m *= r
        lists.append(sorted(step * t for t in ts))
    return M, lists


def decompose(N, p_d, split, lists):
    """(a, b, c, d) with a+b+c+d = N mod M, found by residue matching (no CRT formula)."""
    rings = [8] + odd_primes(p_d)
    parts = []
    for X in range(4):
        mine = [r for r in rings if split[r] == X]
        hit = [x for x in lists[X] if all(x % r == N % r for r in mine)]
        assert len(hit) == 1, (N, X, hit)
        parts.append(hit[0])
    return parts
