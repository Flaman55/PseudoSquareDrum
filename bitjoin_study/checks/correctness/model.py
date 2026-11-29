#!/usr/bin/env python3
# Independent small-scale model of the proposed cell-major bit-parallel join + mutation testing of the check suite.
# Truth comes from a plain sieve over N (no drum, no lists). Reviewer's own code; nothing reused.
import sys, time
import numpy as np
from math import isqrt, prod

def primes_upto(n):
    s = bytearray([1])*(n+1); s[0:2] = b'\0\0'
    for i in range(2, isqrt(n)+1):
        if s[i]: s[i*i::i] = bytearray(len(s[i*i::i]))
    return [i for i in range(n+1) if s[i]]
_QR = {}
def QR(q, zero_ok=False):
    k = (q, zero_ok)
    if k not in _QR:
        t = np.zeros(q, dtype=bool)
        for x in range(1, q): t[(x*x) % q] = True
        if zero_ok: t[0] = True
        _QR[k] = t
    return _QR[k]
def is_square(N):
    r = np.floor(np.sqrt(np.maximum(N, 0).astype(np.float64))).astype(np.int64)
    return (N > 0) & ((r*r == N) | ((r+1)*(r+1) == N) | ((r-1)*(r-1) == N))

def build_rows(q, res, Lq, mut):
    """rows[s, i] = Lq[(s + res_i) mod q], built by bit-plane barrel rotation (as in the design)."""
    n = len(res); planes = max(1, (q-1).bit_length())
    if 'unreduced_ok' in mut: planes = (2*q-2).bit_length()
    if 'planes_short' in mut: planes = min(planes, 7)
    rows = np.repeat(Lq[:, None], n, axis=1)
    for b in range(planes):
        sh = 1 << b; mask = ((res >> b) & 1).astype(bool)
        if 'rot_reverse' in mut: rolled = np.roll(rows, sh % q, axis=0)
        elif 'rot_noncyclic' in mut:
            rolled = np.zeros_like(rows)
            if sh < q: rolled[:q-sh] = rows[sh:]
        else: rolled = np.roll(rows, -(sh % q), axis=0)          # rolled[s] = rows[(s+sh) mod q]
        rows = np.where(mask[None, :], rolled, rows)
    return rows

class Model:
    def __init__(s, groups, bit_rings, tail_rings, lo_frac, hi_frac, t, CELL, nch, seed=7):
        s.groups = groups; s.mods = [m for g in groups for m in g]
        s.M = M = prod(s.mods); s.bit_rings = bit_rings; s.tail_rings = tail_rings
        s.LO = int(lo_frac*M); s.HI = int(hi_frac*M); s.t = t; s.CELL = CELL; s.nch = nch; s.seed = seed
        allr = bit_rings + tail_rings
        s.qe = [p for p in primes_upto(1000) if p > max(allr)][0]           # "next prime": the extra ring
        s.lists = []
        for g in groups:
            vals = [0]
            for m in g:
                E = (M//m) * pow(M//m, -1, m) % M
                allowed = [1] if m == 8 else [r for r in range(1, m) if QR(m)[r]]
                vals = sorted({(x + r*E) % M for x in vals for r in allowed})
            s.lists.append(np.array(vals, dtype=np.int64))
        A, B, C, D = s.lists
        s.U = (A[:, None] + B[None, :]).ravel(); s.V = (C[:, None] + D[None, :]).ravel()
        s.Ukeysum = ((A >> t)[:, None] + (B >> t)[None, :]).ravel()
        s.Ures = {}; s.Vres = {}; s.Vres_unred = {}
        for q in bit_rings:
            s.Ures[q] = ((A % q)[:, None] + (B % q)[None, :]).ravel() % q
            s.Vres_unred[q] = ((C % q)[:, None] + (D % q)[None, :]).ravel()
            s.Vres[q] = s.Vres_unred[q] % q

    def truth(s):                                      # independent simple sieve over N
        M, LO, HI = s.M, s.LO, s.HI
        small = [m for m in s.mods if m in (8, 3, 5, 7, 11, 13)]; Wm = prod(small)
        res = np.arange(Wm, dtype=np.int64); ok = np.ones(Wm, dtype=bool)
        for m in small: ok &= (res % 8 == 1) if m == 8 else QR(m)[res % m]
        ks = np.arange(LO//Wm, HI//Wm + 2, dtype=np.int64) * Wm; out = []
        for r in res[ok]:
            N = ks + r; N = N[(N >= LO) & (N < HI)]
            for m in s.mods:
                if m not in small: N = N[QR(m)[N % m]]
            out.append(N)
        drum = np.sort(np.concatenate(out)); surv = drum
        for q in s.bit_rings: surv = surv[QR(q)[surv % q]]
        fin = surv
        for q in s.tail_rings: fin = fin[QR(q)[fin % q]]
        sqm = is_square(fin)
        n = np.arange(isqrt(LO-1)+1, isqrt(HI-1)+1, dtype=np.int64); okn = (n % 2 == 1)   # closed-form style count
        for p in s.mods + s.bit_rings + s.tail_rings:
            if p != 8: okn &= (n % p != 0)
        assert int(okn.sum()) == int(sqm.sum())
        return dict(nmatch=len(drum), surv=surv, sq=int(okn.sum()), sols=fin[~sqm])

    def run(s, mut=()):
        mut = set(mut); M, LO, HI, t, CELL, nch = s.M, s.LO, s.HI, s.t, s.CELL, s.nch
        rng = np.random.default_rng(s.seed)
        L = {q: QR(q, 'zero_ok' in mut) for q in s.bit_rings}
        Ukey = s.Ukeysum if 'keysum' in mut else (s.U >> t)
        Vres = s.Vres_unred if ('unreduced' in mut or 'unreduced_ok' in mut) else s.Vres
        o = dict(usum=0, vgath=0, matches=0, byj=[0]*4, surv=[])
        bounds = [(2*M*i)//nch for i in range(nch+1)]
        for ci in range(nch):
            U0, U1 = bounds[ci], bounds[ci+1]
            if 'u_below_M' in mut and U0 >= M: continue
            if 'chunk_keysum' in mut: sel = (s.Ukeysum >= (U0 >> t)) & (s.Ukeysum < (U1 >> t))
            else: sel = (s.U >= U0) & (s.U < U1)
            idx = np.nonzero(sel)[0]; o['usum'] += len(idx)
            if len(idx) == 0: continue
            idx = idx[rng.permutation(len(idx))]                      # arbitrary order among equal keys
            idx = idx[np.argsort(Ukey[idx], kind='stable')]; ukey = Ukey[idx]; u = s.U[idx]
            js = [0, 1, 2, 3]
            if 'no_j0' in mut: js.remove(0)
            if 'no_j3' in mut: js.remove(3)
            if 'two_j' in mut: js = [1, 2] if U1 <= M else ([2, 3] if U0 >= M else [1, 2, 3])
            jfirst = None
            for j in js:
                lo_v = LO + j*M - (U1 - 1); hi_v = HI + j*M - U0
                if 'vrange_keys' in mut: lo_v = LO + j*M - ((U1 >> t) << t); hi_v = HI + j*M - (((U0 >> t) + 1) << t)
                if 'underflow_empty' in mut and lo_v < 0: continue    # unsigned wrap -> "empty"
                lo_v = max(lo_v, 0); hi_v = min(hi_v, 2*M)
                if lo_v >= hi_v: continue
                vidx = np.nonzero((s.V >= lo_v) & (s.V < hi_v))[0]
                if len(vidx) == 0: continue
                if jfirst is None: jfirst = j
                o['vgath'] += len(vidx)
                vidx = vidx[rng.permutation(len(vidx))]
                vidx = vidx[np.argsort(s.V[vidx] >> t, kind='stable')]; v = s.V[vidx]
                jj = jfirst if 's_firstj' in mut else j
                S = {q: (s.Ures[q][idx] if 's_nojcorr' in mut else (s.Ures[q][idx] - jj*(M % q)) % q) for q in s.bit_rings}
                ncell = (len(v) + CELL - 1)//CELL
                for ce in range(ncell):
                    a0 = ce*CELL; a1 = min(len(v), a0 + CELL); n = a1 - a0
                    vv = v[a0:a1]; vi = vidx[a0:a1]
                    if 'fullmask_bug' in mut and ce == ncell-1 and n == CELL: continue
                    if 'urange_firstlast_trunc' in mut: vmin = (int(vv[0]) >> t) << t; vmax = (int(vv[n-1]) >> t) << t
                    elif 'widened_keys_ok' in mut: vmin = (int(vv[0]) >> t) << t; vmax = (((int(vv[n-1]) >> t) + 1) << t) - 1
                    else: vmin = int(vv.min()); vmax = int(vv.max())
                    if 'stale_tail' in mut and ce == ncell-1 and n < CELL and ce > 0:
                        vv = np.concatenate([vv, v[a0-CELL+n:a0]]); vi = np.concatenate([vi, vidx[a0-CELL+n:a0]])
                    X = LO + j*M - vmax; Y = HI + j*M - vmin
                    if Y <= 0: continue
                    i0 = np.searchsorted(ukey, max(X, 0) >> t, 'left')
                    i1 = np.searchsorted(ukey, (Y - 1) >> t, 'left' if 'urange_excl' in mut else 'right')
                    if i1 <= i0: continue
                    Nall = u[i0:i1, None] + vv[None, :] - j*M
                    inw = (Nall >= LO) & (Nall < HI); c = int(inw.sum()); o['matches'] += c; o['byj'][j] += c
                    acc = None
                    for q in s.bit_rings:
                        r = build_rows(q, Vres[q][vi], L[q], mut)[S[q][i0:i1]]
                        acc = r if acc is None else (acc & r)
                    ui, wi = np.nonzero(acc); N = Nall[ui, wi]
                    if 'no_wincheck' not in mut: N = N[inw[ui, wi]]
                    o['surv'].append(N)
        N = np.concatenate(o['surv']) if o['surv'] else np.zeros(0, np.int64); o['surv'] = N
        tail = list(s.tail_rings)
        if 'missing_ring' in mut: tail = tail[:-1]
        keep = np.ones(len(N), bool)
        for q in tail: keep &= QR(q)[N % q]
        if 'extra_prime' in mut: keep &= QR(s.qe)[N % s.qe]
        if 'extra_prime_zero_ok' in mut: keep &= QR(s.qe, True)[N % s.qe]
        F = N[keep]; sqm = is_square(F); o['sq'] = int(sqm.sum()); nons = F[~sqm]
        if 'is_square_fp' in mut and len(nons): k = int(np.argmin(nons)); nons = np.delete(nons, k); o['sq'] += 1
        o['sols'] = nons
        o['least'] = None if len(nons) == 0 else (int(nons[-1]) if 'last_wins' in mut else int(nons.min()))
        return o

def compare(name, o, T, m):
    su = np.unique(o['surv']); dup = len(o['surv']) - len(su)
    lost = len(np.setdiff1d(T['surv'], su)); extra = len(np.setdiff1d(su, T['surv']))
    sl = len(np.setdiff1d(T['sols'], o['sols'])); se = len(np.setdiff1d(np.unique(o['sols']), T['sols']))
    least_ok = (o['least'] == int(T['sols'].min())); top_ok = bool(np.isin(T['sols'].max(), o['sols']))
    dsq = o['sq'] - T['sq']; dm = o['matches'] - T['nmatch']; uok = (o['usum'] == len(m.U))
    det = []
    if dsq != 0: det.append('i')
    if not top_ok: det.append('ii')
    if not uok: det.append('iv-u')
    if lost or extra or dup: det.append('v')
    print("%-22s dmatch=%+8d (%+.1e) usum_ok=%d | bitsurv lost=%5d extra=%5d dup=%4d of %d | dsq=%+6d of %d | sols lost=%4d extra=%4d of %d | least_ok=%d top_ok=%d | caught by: %s"
          % (name, dm, dm/T['nmatch'], uok, lost, extra, dup, len(T['surv']), dsq, T['sq'], sl, se, len(T['sols']), least_ok, top_ok, ','.join(det) or 'NONE'))

MUTS = ['no_j0', 'no_j3', 'two_j', 'underflow_empty', 'u_below_M', 's_nojcorr', 's_firstj', 'zero_ok', 'rot_reverse', 'rot_noncyclic',
        'planes_short', 'unreduced', 'unreduced_ok', 'urange_firstlast_trunc', 'widened_keys_ok', 'urange_excl', 'keysum', 'chunk_keysum',
        'vrange_keys', 'no_wincheck', 'fullmask_bug', 'stale_tail', 'extra_prime', 'extra_prime_zero_ok', 'missing_ring', 'last_wins', 'is_square_fp']
def go(tag, m, muts):
    t0 = time.time(); T = m.truth(); A, B, C, D = m.lists
    print("=== %s: M=%.3e |A|,|B|,|C|,|D|=%d,%d,%d,%d |U|=%d |V|=%d LO/M=%.4g HI/M=%.4g v/u=%.1f 2^t/W=%.3g CELL=%d chunks=%d"
          % (tag, m.M, len(A), len(B), len(C), len(D), len(m.U), len(m.V), m.LO/m.M, m.HI/m.M, len(m.V)*(m.HI-m.LO)/m.M, 2**m.t/(m.HI-m.LO), m.CELL, m.nch))
    print("    truth (plain sieve): drum matches=%d, bit-stage survivors=%d, squares surviving all rings=%d, non-square solutions=%d; extra ring would be %d"
          % (T['nmatch'], len(T['surv']), T['sq'], len(T['sols']), m.qe))
    o = m.run(()); compare('ref', o, T, m)
    tot = sum(o['byj'])
    print("    ref: matches by j =", o['byj'], " fractions = %s ; v entries gathered = %d = %.3f x |V| ; min(U)=%.3g HI=%.3g min(V)=%.3g"
          % (["%.4f" % (x/tot) for x in o['byj']], o['vgath'], o['vgath']/len(m.V), m.U.min(), m.HI, m.V.min()))
    for mu in muts: compare(mu, m.run((mu,)), T, m)
    print("    [%.1fs]" % (time.time()-t0))

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if which in ('g1', 'both'):   # production-like proportions (window tiny vs M)
        go('G1 production-like', Model([[8, 3, 31], [5, 7, 29, 37], [11, 13, 23], [17, 19]], [41, 131, 257], [43, 47, 53, 59, 61, 67],
                                       5.49e-3, 5.49e-3*1.23, 29, 32, 48), MUTS)
    if which in ('g2', 'both'):   # squeezed: window is a sizeable fraction of M, so j=0 and all corners are populated
        go('G2 squeezed', Model([[8, 3, 31], [5, 7, 29], [11, 13, 23], [17, 19]], [37, 131, 257], [41, 43, 47, 53, 59, 61],
                                0.20, 0.23, 28, 256, 12), ['no_j0', 'no_j3', 'two_j', 'underflow_empty', 'widened_keys_ok', 'unreduced_ok', 'keysum', 'chunk_keysum'])
