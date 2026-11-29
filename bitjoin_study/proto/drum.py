"""
drum.py -- exact, scaled-down prototype of the 4-list "drum" (meet in the middle)
enumeration with a bit-parallel funnel.  Standard library only; Python ints are
the bit rows.  Two join variants:

  'u'    u-major : per u one exact v-window per j, first/last-word masks, AND of
                   the rows selected by u's residues, extraction of set bits.
  'cell' cell-major: cells of CELL consecutive v slots, per cell one contiguous
                   range of sorted u, NO per-u masking, exact window check on
                   the survivors.
  'cellk' cell-major on blocks that are sorted on the TRUNCATED key only (no
                   tie fix-up): the u range of a cell is taken conservatively
                   from the keys, the exact window check does the rest.

Structure mirrored from the production design
  * drum rings Z/8 and Z/q (odd q <= p_d); lists A,B,C,D = CRT lifts in [0,M)
  * u = a+b, v = c+d as integers in [0,2M);  N = u + v - j*M
  * chunks of the u range; per chunk: for each a one run of sorted B; stable
    sort on a TRUNCATED key (= radix sort on the top bits) + tie fix-up
  * per chunk and per j the needed v range; for each c one run of sorted D;
    the j-segments are stored one after the other (each cell-aligned) in ONE
    persistent v buffer and ONE set of bit rows is built per chunk
  * rows: for ring q and shift s, bit i = [ s + v_i is a nonzero square mod q ];
    built column-wise from ROTATIONS of the Legendre word, indexed by the
    unreduced carried residue of v
  * row index for (u, j):  (u mod q) + (-j*M mod q), unreduced, into a table of
    EXT*q rows per ring (flat array, like a C layout)
  * survivors: exact N, remaining rings on N mod q, square test at the very end

Buffers (v values, rows) are persistent across chunks and only overwritten up
to the current length, so stale data beyond the end of a block exists exactly
as it would in C.

Windows may lie anywhere (j is taken from the range that can reach the
window); for 0 <= LO < HI <= M this is j in {0,1,2,3} as in production.
"""
import math
from bisect import bisect_left, bisect_right  # noqa: F401  (bisect_right is used by mutants)

ALL64 = (1 << 64) - 1
FIELD = 16                 # bits per carried residue field (sums are NOT reduced)
FMASK = (1 << FIELD) - 1
EXT = 3                    # rows per ring = EXT*q : index = (ra+rb) + jshift <= 3q-3


def odd_primes_upto(n):
    out = []
    comp = bytearray(n + 1)
    for i in range(3, n + 1, 2):
        if not comp[i]:
            out.append(i)
            for m in range(i * i, n + 1, 2 * i):
                comp[m] = 1
    return out


def legendre_word(q):
    """q-bit word; bit x is set iff x is a NONZERO square mod q."""
    L = 0
    for x in range(1, q):
        L |= 1 << (x * x % q)
    return L


def rot_word(L, r, q):
    """Rotate the q-bit pattern L so that bit s of the result is bit (s+r) mod q of L."""
    return ((L >> r) | (L << (q - r))) & ((1 << q) - 1)


def align_up(x, a):
    return -(-x // a) * a


class Result:
    def __init__(self, nbp, rest):
        self.out = []              # every survivor of all rings (with multiplicity)
        self.squares = 0           # perfect squares among out (prototype's own test)
        self.nonsquares = []       # the pseudosquare candidates
        self.chunks = []           # (k, U0, U1, n_u)
        self.segs = []             # (k, j, n_v, n_owned)
        self.u_sum = 0             # checksum: sum of all gathered u
        self.v_owned_sum = 0       # checksum: sum of all owned v
        self.pairs = 0             # exact number of drum matches (sum of window sizes)
        self.bp_tested = [0] * nbp
        self.bp_passed = [0] * nbp
        self.rest_tested = {q: 0 for q in rest}
        self.rest_passed = {q: 0 for q in rest}
        self.cell_inc = 0          # cell-major: sum over cells of the u-range length
        self.cell_inc_exp = 0      # the same number predicted by the two-pointer pass
        self.mask_pop = 0          # u-major: popcount of the window masks (must equal pairs)
        self.final_pop = 0         # popcount of the AND results handed to the extraction
        self.n_extracted = 0       # candidates actually extracted (must equal final_pop)
        self.viol = {'window': 0, 'slot': 0, 'recheck': 0, 'sorted': 0, 'rowpop': 0}
        self.jfound = {}           # j -> number of survivors (coverage only)
        self.cov = None            # coverage counters (dict when run(cov=True))


class Drum:
    def __init__(self, p_d, p, split, n_bp, W, kbits=(8, 8), cell_bits=128):
        self.dprimes = odd_primes_upto(p_d)
        self.rings = [8] + self.dprimes
        M = 8
        for q in self.dprimes:
            M *= q
        self.M = M
        allp = odd_primes_upto(p)
        self.fprimes = [q for q in allp if q > p_d]
        self.bp = self.fprimes[:n_bp]          # bit-parallel funnel rings
        self.rest = self.fprimes[n_bp:]        # sequential rings on exact N
        self.W = W
        self.kbits = kbits
        self.cell_bits = cell_bits
        self.lw = {q: legendre_word(q) for q in allp}

        # ---- the four lists: CRT lifts of the allowed residues, with carried residues
        allowed = {8: [1]}
        for q in self.dprimes:
            allowed[q] = [x for x in range(q) if self.lw[q] >> x & 1]
        self.lists = []
        for X in range(4):
            vals = [0]
            for r in self.rings:
                if split[r] != X:
                    continue
                Mr = M // r
                e = Mr * pow(Mr, -1, r) % M          # CRT idempotent of ring r
                vals = [(x + a * e) % M for x in vals for a in allowed[r]]
            vals.sort()
            self.lists.append((vals, [self.pack(x) for x in vals]))

        # ---- flat row table (C-like layout) and rotated Legendre columns
        self.off = []
        o = 0
        for q in self.bp:
            self.off.append(o)
            o += EXT * q
        self.rows = [0] * (o + 4 * max(self.bp, default=1))   # tail = zeroed slack
        self.rotb = []
        self.zero_col = []
        for q in self.bp:
            L = self.lw[q]
            cols = []
            for r in range(2 * q + 2):        # unreduced v residue rc+rd <= 2q-2 (+slack)
                w = rot_word(L, r % q, q)
                cols.append(bytes(48 + (w >> s & 1) for s in range(q)))
            self.rotb.append(cols)
            self.zero_col.append(b'0' * q)
        self.vbuf = []                         # persistent v buffer (stale beyond the block)
        self.kbuf = []                         # truncated sort keys of the v buffer

    def pack(self, x):
        p = 0
        for t, q in enumerate(self.bp):
            p |= (x % q) << (FIELD * t)
        return p

    # ------------------------------------------------------------------ gather
    def gather_u(self, U0, U1):
        """All u = a + b in [U0, U1): for each a one contiguous run of sorted B."""
        (Av, Ap), (Bv, Bp) = self.lists[0], self.lists[1]
        vals = []
        packs = []
        for ia in range(len(Av)):
            a = Av[ia]
            lo = bisect_left(Bv, U0 - a)
            hi = bisect_left(Bv, U1 - a)
            if lo < hi:
                ap = Ap[ia]
                vals += [a + b for b in Bv[lo:hi]]
                packs += [ap + bp for bp in Bp[lo:hi]]
        return vals, packs

    def gather_v(self, V0, V1):
        """All v = c + d in [V0, V1): for each c one contiguous run of sorted D."""
        (Cv, Cp), (Dv, Dp) = self.lists[2], self.lists[3]
        vals = []
        packs = []
        for ic in range(len(Cv)):
            c = Cv[ic]
            lo = bisect_left(Dv, V0 - c)
            hi = bisect_left(Dv, V1 - c)
            if lo < hi:
                cp = Cp[ic]
                vals += [c + d for d in Dv[lo:hi]]
                packs += [cp + dp for dp in Dp[lo:hi]]
        return vals, packs

    # -------------------------------------------------------------------- sort
    def sort_block(self, vals, packs, base, width, kbits, res, fix=True):
        """Stable sort on the top `kbits` bits of (x - base)  (what an LSD radix
        sort on a truncated key produces), then (fix=True) a fix-up pass that
        orders every run of equal truncated keys on the full value.
        Returns (vals, packs, keys, shift)."""
        n = len(vals)
        shift = max(0, (width - 1).bit_length() - kbits)
        keys = [(x - base) >> shift for x in vals]
        order = sorted(range(n), key=keys.__getitem__)
        vals = [vals[i] for i in order]
        packs = [packs[i] for i in order]
        keys = [keys[i] for i in order]
        if not fix:
            return vals, packs, keys, shift
        i = 0
        while i < n:
            e = i + 1
            kk = keys[i]
            while e < n and keys[e] == kk:
                e += 1
            if e - i > 1:
                seg = sorted(zip(vals[i:e], packs[i:e]))
                if res.cov is not None and [s[0] for s in seg] != vals[i:e]:
                    name = 'tie_run_unsorted_len2' if e - i == 2 else 'tie_run_unsorted_len3+'
                    res.cov[name] = res.cov.get(name, 0) + 1
                vals[i:e] = [s[0] for s in seg]
                packs[i:e] = [s[1] for s in seg]
            i = e
        # cheap production assert: the block is strictly increasing
        for i in range(1, n):
            if vals[i - 1] >= vals[i]:
                res.viol['sorted'] += 1
                break
        return vals, packs, keys, shift

    # -------------------------------------------------------------------- rows
    def build_rows(self, seglist, nslots, extent, res):
        """seglist = [(s0, n, packs)], ascending s0.  Live slot i gets the Legendre
        word rotated by its (unreduced) residue as its COLUMN; padding slots get a
        zero column.  Row s = bit s of every column.  Whole rows are overwritten
        up to nslots; anything beyond stays stale.
        Cheap production assert: every column holds exactly (q-1)/2 ones, so the
        q rows of a ring, over the extent the joins may read, hold n_live*(q-1)/2."""
        keep = ~((1 << nslots) - 1)
        rows = self.rows
        n_live = sum(n for s0, n, packs in seglist)
        emask = (1 << extent) - 1
        for t, q in enumerate(self.bp):
            fs = FIELD * t
            rotb = self.rotb[t]
            zc = self.zero_col[t]
            parts = []
            pos = 0
            for s0, n, packs in seglist:
                if s0 > pos:
                    parts.append(zc * (s0 - pos))
                parts.extend([rotb[(p >> fs) & FMASK] for p in packs])
                pos = s0 + n
            if nslots > pos:
                parts.append(zc * (nslots - pos))
            S = b''.join(parts)
            base = self.off[t]
            top = (nslots - 1) * q
            pop = 0
            for s in range(q):
                row = int(S[top + s::-q], 2) | (rows[base + s] & keep)
                pop += (row & emask).bit_count()
                for c in range(EXT):
                    rows[base + c * q + s] = row
            if pop != n_live * ((q - 1) // 2):
                res.viol['rowpop'] += 1

    # --------------------------------------------------------------- candidate
    def candidate(self, u, i, j, s0, s1, LO, HI, res, exact_mask):
        res.n_extracted += 1
        if not (s0 <= i < s1):
            res.viol['slot'] += 1            # a set bit outside the live slots of this segment
        N = u + self.vbuf[i] - j * self.M
        if not (LO <= N < HI):
            if exact_mask:
                res.viol['window'] += 1      # u-major masks are exact: must never happen
            else:
                return                       # cell-major: the exact window check
        lw = self.lw
        for q in self.bp:                    # production assert: re-verify the AND exactly
            if not lw[q] >> (N % q) & 1:
                res.viol['recheck'] += 1
                break
        for q in self.rest:
            res.rest_tested[q] += 1
            if not lw[q] >> (N % q) & 1:
                return
            res.rest_passed[q] += 1
        res.out.append(N)
        res.jfound[j] = res.jfound.get(j, 0) + 1

    # ----------------------------------------------------------------- u-major
    def join_u(self, j, jsh, s0, s1, LO, HI, uv, up, res, cov):
        vv = self.vbuf
        rows = self.rows
        jM = j * self.M
        idx = [(self.off[t] + jsh[t], FIELD * t) for t in range(len(self.bp))]
        tested = res.bp_tested
        passed = res.bp_passed
        lo = hi = s1
        for iu in range(len(uv)):
            u = uv[iu]
            x0 = LO + jM - u                 # v in [x0, x1)
            x1 = HI + jM - u
            while hi > s0 and vv[hi - 1] >= x1:
                hi -= 1
            while lo > s0 and vv[lo - 1] >= x0:
                lo -= 1
            if hi == s0:
                break                        # every later u has an empty window too
            if lo >= hi:
                continue
            res.pairs += hi - lo
            w0 = lo >> 6
            w1 = (hi - 1) >> 6
            first = (ALL64 << (lo & 63)) & ALL64
            last = ALL64 >> (63 - ((hi - 1) & 63))
            acc = (1 << (64 * (w1 - w0 + 1))) - 1
            acc &= ~(ALL64 ^ first)
            acc &= ~((ALL64 ^ last) << (64 * (w1 - w0)))
            res.mask_pop += acc.bit_count()
            if cov is not None:
                cov['win_words_%d' % min(w1 - w0 + 1, 4)] = cov.get('win_words_%d' % min(w1 - w0 + 1, 4), 0) + 1
                if hi & 63 == 0:
                    cov['hi_on_word_boundary'] = cov.get('hi_on_word_boundary', 0) + 1
                if lo & 63 == 0:
                    cov['lo_on_word_boundary'] = cov.get('lo_on_word_boundary', 0) + 1
            p = up[iu]
            sh = w0 << 6
            t = 0
            for o, fs in idx:
                tested[t] += acc.bit_count()
                acc &= rows[o + ((p >> fs) & FMASK)] >> sh
                passed[t] += acc.bit_count()
                t += 1
            res.final_pop += acc.bit_count()
            w = w0
            while acc:
                word = acc & ALL64
                while word:
                    low = word & -word
                    word ^= low
                    self.candidate(u, (w << 6) + low.bit_length() - 1, j, s0, s1, LO, HI, res, True)
                acc >>= 64
                w += 1

    # -------------------------------------------------------------- cell-major
    def join_cell(self, j, jsh, s0, s1, LO, HI, uv, up, res, cov):
        CELL = self.cell_bits
        CM = (1 << CELL) - 1
        vv = self.vbuf
        rows = self.rows
        jM = j * self.M
        nu = len(uv)
        idx = [(self.off[t] + jsh[t], FIELD * t) for t in range(len(self.bp))]
        tested = res.bp_tested
        passed = res.bp_passed
        # pass 1 (pointer arithmetic only): exact drum-match count and the number
        # of (u, cell) incidences the cell loop must visit
        lo = hi = s1
        for iu in range(nu):
            u = uv[iu]
            x0 = LO + jM - u
            x1 = HI + jM - u
            while hi > s0 and vv[hi - 1] >= x1:
                hi -= 1
            while lo > s0 and vv[lo - 1] >= x0:
                lo -= 1
            if hi == s0:
                break
            res.pairs += hi - lo
            if lo < s1:
                res.cell_inc_exp += (hi - 1 - s0) // CELL - (lo - s0) // CELL + 1
        # pass 2: cells ascending in v  =>  both u bounds descend
        ulo = uhi = nu
        c0 = s0
        while c0 < s1:
            c1 = min(c0 + CELL, s1)
            vmin = vv[c0]
            vmax = vv[c1 - 1]
            b0 = LO + jM - vmax              # u in [b0, b1) can match some v of the cell
            b1 = HI + jM - vmin
            while uhi > 0 and uv[uhi - 1] >= b1:
                uhi -= 1
            while ulo > 0 and uv[ulo - 1] >= b0:
                ulo -= 1
            res.cell_inc += uhi - ulo
            live = c1 - c0
            for iu in range(ulo, uhi):
                u = uv[iu]
                p = up[iu]
                acc = CM if idx else (1 << live) - 1   # no per-u mask: rows carry zero padding
                n_in = live
                t = 0
                for o, fs in idx:
                    tested[t] += n_in
                    acc &= rows[o + ((p >> fs) & FMASK)] >> c0
                    n_in = acc.bit_count()
                    passed[t] += n_in
                    t += 1
                res.final_pop += acc.bit_count()
                w = c0 >> 6
                while acc:
                    word = acc & ALL64
                    while word:
                        low = word & -word
                        word ^= low
                        self.candidate(u, (w << 6) + low.bit_length() - 1, j, s0, s1, LO, HI, res, False)
                    acc >>= 64
                    w += 1
            c0 += CELL

    # ------------------------------------------- cell-major on truncated keys
    def join_cellk(self, j, jsh, s0, s1, LO, HI, uv, up, uk, ubase, ush, vbase, vsh, res):
        """Blocks are ordered on the truncated key only.  For a cell, the keys of
        its first and last slot bound every v of the cell; the u range is every u
        whose KEY can reach the window.  Supersets only -- the exact window check
        on the survivors makes the result exact.  (No exact drum-match count.)"""
        CELL = self.cell_bits
        CM = (1 << CELL) - 1
        kb = self.kbuf
        rows = self.rows
        jM = j * self.M
        nu = len(uv)
        idx = [(self.off[t] + jsh[t], FIELD * t) for t in range(len(self.bp))]
        tested = res.bp_tested
        passed = res.bp_passed
        ulo = uhi = nu
        c0 = s0
        while c0 < s1:
            c1 = min(c0 + CELL, s1)
            vmin = vbase + (kb[c0] << vsh)                       # <= every v of the cell
            vmax = vbase + ((kb[c1 - 1] + 1) << vsh) - 1         # >= every v of the cell
            k0 = (LO + jM - vmax - ubase) >> ush                 # key of the least useful u
            k1 = (HI + jM - vmin - 1 - ubase) >> ush             # key of the greatest useful u
            while uhi > 0 and uk[uhi - 1] > k1:
                uhi -= 1
            while ulo > 0 and uk[ulo - 1] >= k0:
                ulo -= 1
            live = c1 - c0
            for iu in range(ulo, uhi):
                u = uv[iu]
                p = up[iu]
                acc = CM if idx else (1 << live) - 1
                n_in = live
                t = 0
                for o, fs in idx:
                    tested[t] += n_in
                    acc &= rows[o + ((p >> fs) & FMASK)] >> c0
                    n_in = acc.bit_count()
                    passed[t] += n_in
                    t += 1
                res.final_pop += acc.bit_count()
                w = c0 >> 6
                while acc:
                    word = acc & ALL64
                    while word:
                        low = word & -word
                        word ^= low
                        self.candidate(u, (w << 6) + low.bit_length() - 1, j, s0, s1, LO, HI, res, False)
                    acc >>= 64
                    w += 1
            c0 += CELL

    # --------------------------------------------------------------------- run
    def run(self, LO, HI, variant='u', cov=False):
        assert 0 <= LO < HI
        M = self.M
        W = self.W
        AL = self.cell_bits
        UEND = VEND = 2 * M
        res = Result(len(self.bp), self.rest)
        if cov:
            res.cov = {}
        covd = res.cov
        jmin = -((HI - 1) // M)
        jmax = (UEND + VEND - 2 - LO) // M
        J = list(range(jmin, jmax + 1))      # {0,1,2,3} when 0 <= LO < HI <= M
        join = self.join_u if variant == 'u' else self.join_cell
        fix = variant != 'cellk'
        nchunks = -(-UEND // W)
        for k in range(nchunks):
            U0 = k * W
            U1 = min(U0 + W, UEND)
            uv, up = self.gather_u(U0, U1)
            res.chunks.append((k, U0, U1, len(uv)))
            res.u_sum += sum(uv)
            uv, up, uk, ush = self.sort_block(uv, up, U0, U1 - U0, self.kbits[0], res, fix)
            if covd is not None and uv:
                if uv[0] == U0:
                    covd['u_equals_chunk_start'] = covd.get('u_equals_chunk_start', 0) + 1
                if uv[-1] == U1 - 1:
                    covd['u_equals_chunk_last'] = covd.get('u_equals_chunk_last', 0) + 1
            segs = []
            seglist = []
            end = 0
            for j in J:
                V0 = LO + j * M - (U1 - 1)   # least v any u of the chunk can use
                V1 = HI + j * M - U0         # one past the greatest
                if V0 < 0:
                    V0 = 0
                if V1 > VEND:
                    V1 = VEND
                if V0 >= V1:
                    continue
                sv, sp = self.gather_v(V0, V1)
                own = HI + j * M - U1        # v >= own are not shared with the next chunk
                ownv = [x for x in sv if x >= own]
                owned = len(ownv)
                res.v_owned_sum += sum(ownv)
                sv, sp, sk, vsh = self.sort_block(sv, sp, V0, V1 - V0, self.kbits[1], res, fix)
                if covd is not None and sv:
                    if sv[0] == V0:
                        covd['v_equals_range_start'] = covd.get('v_equals_range_start', 0) + 1
                    if sv[-1] == V1 - 1:
                        covd['v_equals_range_last'] = covd.get('v_equals_range_last', 0) + 1
                s0 = align_up(end, AL)
                n = len(sv)
                need = align_up(s0 + n, AL) + AL
                if len(self.vbuf) < need:
                    self.vbuf.extend([0] * (need - len(self.vbuf)))
                    self.kbuf.extend([0] * (need - len(self.kbuf)))
                self.vbuf[s0:s0 + n] = sv
                self.kbuf[s0:s0 + n] = sk
                segs.append((j, s0, s0 + n, V0, vsh))
                seglist.append((s0, n, sp))
                end = s0 + n
                res.segs.append((k, j, n, owned))
            nslots = align_up(end, AL)
            if not uv or not end:
                continue
            self.build_rows(seglist, nslots, align_up(end, self.cell_bits), res)
            if covd is not None:
                covd['chunks_with_%d_segments' % len(segs)] = covd.get('chunks_with_%d_segments' % len(segs), 0) + 1
            for si, (j, s0, s1, vbase, vsh) in enumerate(segs):
                jr = j
                jsh = [(-jr * M) % q for q in self.bp]
                if fix:
                    join(j, jsh, s0, s1, LO, HI, uv, up, res, covd)
                else:
                    self.join_cellk(j, jsh, s0, s1, LO, HI, uv, up, uk, U0, ush, vbase, vsh, res)
        # ---- the very end: exact integer square test
        for N in res.out:
            if N < 0:                        # only reachable if a window check is broken
                res.nonsquares.append(N)
                continue
            r = math.isqrt(N)
            if r * r == N:
                res.squares += 1
            else:
                res.nonsquares.append(N)
        res.nonsquares.sort()
        return res
