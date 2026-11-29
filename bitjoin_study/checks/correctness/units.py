#!/usr/bin/env python3
# Unit-level probes: (1) bit-plane barrel rotation on the 51 real rings, (2) float sqrt square test at 84 bits,
# (3) tail arithmetic bounds, (4) detection power of the square count, (5) are squares "typical" drum matches? (CRT oracle)
import math, random, sys
import numpy as np
from math import isqrt, prod, exp
import model as Mo

rings = [p for p in Mo.primes_upto(379) if p >= 97]
print("(1) barrel rotation, all %d rings 97..379, every residue r in [0,q) as one column each" % len(rings))
def frac_bad(q, res, mut, inplace=False):
    L = Mo.QR(q); want = L[(np.arange(q)[:, None] + res[None, :]) % q]
    if not inplace: got = Mo.build_rows(q, res, L, mut)
    else:
        rows = np.repeat(L[:, None], len(res), axis=1).copy()
        for b in range((q-1).bit_length()):
            sh = 1 << b; mask = ((res >> b) & 1).astype(bool)
            for s in range(q): rows[s] = np.where(mask, rows[(s + sh) % q], rows[s])     # ascending s, no temp copy
        got = rows
    return float((got != want).mean())
tot = {k: [] for k in ('ok', 'rev', 'noncyc', 'p7', 'p8', 'inplace', 'unred_std', 'unred_wide')}
for q in rings:
    r = np.arange(q); r2 = np.arange(2*q - 1)
    tot['ok'].append(frac_bad(q, r, set())); tot['rev'].append(frac_bad(q, r, {'rot_reverse'})); tot['noncyc'].append(frac_bad(q, r, {'rot_noncyclic'}))
    tot['p7'].append(frac_bad(q, r, {'planes_short'}))
    L = Mo.QR(q)                                    # 8 planes only (what "rings above 127 need 8 bits" would give for q >= 257)
    rows = np.repeat(L[:, None], q, axis=1)
    for b in range(min(8, (q-1).bit_length())):
        rows = np.where((((r >> b) & 1).astype(bool))[None, :], np.roll(rows, -((1 << b) % q), axis=0), rows)
    tot['p8'].append(float((rows != L[(np.arange(q)[:, None] + r[None, :]) % q]).mean()))
    tot['unred_std'].append(frac_bad(q, r2, set())); tot['unred_wide'].append(frac_bad(q, r2, {'unreduced_ok'}))
    if q in (97, 127, 131, 257, 379): tot['inplace'].append((q, round(frac_bad(q, r, set(), True), 4)))
def summ(v, sel): 
    x = [b for q, b in zip(rings, v) if sel(q)]; return "n=%d max_bad=%.3f" % (len(x), max(x))
print("   correct builder, reduced residues, ceil(log2 q) planes : all rings        ", summ(tot['ok'], lambda q: True))
print("   direction reversed                                     : all rings        ", summ(tot['rev'], lambda q: True), " min_bad=%.3f" % min(tot['rev']))
print("   shift instead of cyclic rotation                       : all rings        ", summ(tot['noncyc'], lambda q: True), " min_bad=%.3f" % min(tot['noncyc']))
print("   only 7 planes                                          : q<=127 ", summ(tot['p7'], lambda q: q <= 127), "| q>=131 ", summ(tot['p7'], lambda q: q >= 131), "min_bad=%.3f" % min(b for q, b in zip(rings, tot['p7']) if q >= 131))
print("   only 8 planes                                          : q<=251 ", summ(tot['p8'], lambda q: q <= 251), "| q>=257 ", summ(tot['p8'], lambda q: q >= 257), "min_bad=%.3f" % min(b for q, b in zip(rings, tot['p8']) if q >= 257))
print("   unreduced residues c_q+d_q in [0,2q-2], std planes     : all rings        ", summ(tot['unred_std'], lambda q: True), " min_bad=%.3f" % min(tot['unred_std']))
print("   unreduced residues, bit_length(2q-2) planes            : all rings        ", summ(tot['unred_wide'], lambda q: True))
print("   in-place ascending update without a copy (q, bad frac) :", tot['inplace'])
print("   planes needed: q<=127:7 (7 rings), 131..251:8 (23 rings), 257..379:9 (21 rings); first 14 rings = %s" % rings[:14])
print("   unreduced byte c_q+d_q max = 2q-2: >255 for q>=131 -> does not fit a byte for %d of the first 14 rings" % sum(1 for q in rings[:14] if 2*q-2 > 255))

print("(2) square test at 84 bits")
LO = 10**25; HI = 123*10**23; rnd = random.Random(12345)
fp_a = fp_b = 0; T = 1000000
for _ in range(T):
    N = rnd.randrange(LO, HI)
    r0 = isqrt(N)
    if r0*r0 == N: continue
    x = math.sqrt(float(N))
    if x == math.floor(x): fp_a += 1                    # (a) pure floating-point verdict
    r = int(x)
    if r*r == N or (r+1)*(r+1) == N or (r-1)*(r-1) == N: fp_b += 1   # (b) float root, exact integer verification
fn_b = fn_b1 = 0
for _ in range(T//5):
    n = rnd.randrange(3162277660169, 3507135583351); N = n*n; r = int(math.sqrt(float(N)))
    if r*r != N: fn_b1 += 1                               # (b1) float root, exact verify of r only
    if not (r*r == N or (r+1)*(r+1) == N or (r-1)*(r-1) == N): fn_b += 1
print("   (a) sqrt(double(N)) is an integer : false 'square' verdicts on random non-squares: %d / %d = %.2e" % (fp_a, T, fp_a/T))
print("   (b) r=(u64)sqrt(double(N)), exact r*r==N (also r+-1): false positives %d ; false negatives on true squares: %d (r only: %d) / %d" % (fp_b, fn_b, fn_b1, T//5))

print("(3) tail arithmetic bounds")
c = max(pow(2, 64, q) for q in rings)
print("   max(2^64 mod q) = %d ; N<2^84: hi<2^20 -> hi*c < 2^%d ; u+v<2^119: hi<2^55 -> hi*c up to 2^%.2f (fits u64, overflows i64: %s)"
      % (c, ((2**20)*c).bit_length(), math.log2((2**55)*c), (2**55)*c > 2**63))
print("   tail rings if bit stage takes k=12/13/14: %d/%d/%d ; rings whose residues do not fit a byte (q>=257): %d" % (51-12, 51-13, 51-14, sum(1 for q in rings if q >= 257)))

print("(4) detection power of the exact square count (S = 32347117619 squares, 8.3331e15 drum matches)")
S = 32347117619
for f in (1e-13, 1e-12, 3.1e-11, 1e-10, 3e-10, 1e-9, 1e-8):
    print("   f=%.1e  expected lost squares=%9.3f  P(detect)=%.4f  P(a given solution lost AND undetected)=%.2e" % (f, f*S, 1-exp(-f*S), f*exp(-f*S)))
print("   worst case over f: 1/(e*S) = %.3e per true solution (x ~2.9 expected solutions)" % (1/(math.e*S)))
print("   cell-major truncated-key edge bugs: f ~ c*(2^t/W)/CELL ; model measured c=0.5 (exclusive upper), ~0.3 (floor extremes), ~0.23 (keysum):")
for t in (54, 55, 56, 60):
    f = 0.5*(2**t/(HI-LO))/256
    print("     t=%d: 2^t/W=%.2e  f=%.2e  expected lost squares=%.2f  P(detect by (i))=%.2f   [u-major, per-u windows: f~2^t/W=%.1e -> %.0f squares]" % (t, 2**t/(HI-LO), f, f*S, 1-exp(-f*S), 2**t/(HI-LO), 2**t/(HI-LO)*S))

print("(5) CRT oracle: N -> (u,v,j,chunk) without the join; are squares distributed like all drum matches?")
m = Mo.Model([[8, 3, 31], [5, 7, 29, 37], [11, 13, 23], [17, 19]], [41, 131, 257], [43, 47, 53, 59, 61, 67], 5.49e-3, 5.49e-3*1.23, 29, 32, 48)
T = m.truth(); M = m.M
E = []; MX = []
for g in m.groups:
    mx = prod(g); MX.append(mx); E.append((M//mx) * pow(M//mx, -1, mx) % M)
def locate(N):
    a = [(N % MX[i]) * E[i] % M for i in range(4)]
    u = a[0] + a[1]; v = a[2] + a[3]; j = (u + v - N)//M
    assert np.all((u + v - N) % M == 0)
    return u, v, j, (u * m.nch)//(2*M)
small = [x for x in m.mods if x in (8, 3, 5, 7, 11, 13)]
# all drum matches come from the model's sieve via the bit-stage-free list: recompute quickly
Wm = prod(small); res = np.arange(Wm, dtype=np.int64); ok = np.ones(Wm, bool)
for x in small: ok &= (res % 8 == 1) if x == 8 else Mo.QR(x)[res % x]
ks = np.arange(m.LO//Wm, m.HI//Wm + 2, dtype=np.int64)*Wm; out = []
for r in res[ok]:
    N = ks + r; N = N[(N >= m.LO) & (N < m.HI)]
    for x in m.mods:
        if x not in small: N = N[Mo.QR(x)[N % x]]
    out.append(N)
drum = np.concatenate(out); sq = drum[Mo.is_square(drum)]
ud, vd, jd, cd = locate(drum); us, vs, js, cs = locate(sq)
print("   drum matches %d, of which squares %d (%.2f%%)" % (len(drum), len(sq), 100*len(sq)/len(drum)))
print("   j distribution all matches:", np.bincount(jd, minlength=4)/len(drum), " squares:", np.bincount(js, minlength=4)/len(sq))
ea = np.bincount(cd*4 + jd, minlength=4*m.nch).astype(float); es = np.bincount(cs*4 + js, minlength=4*m.nch).astype(float)
sel = ea > 0; exp_s = ea[sel]*len(sq)/len(drum); big = exp_s >= 5
chi = float((((es[sel] - exp_s)**2/exp_s)[big]).sum()); dof = int(big.sum()) - 1
print("   chi-square of squares vs all matches over (chunk,j) cells with expectation>=5: chi2=%.1f, dof=%d (z=%.2f)" % (chi, dof, (chi-dof)/math.sqrt(2*dof)))
print("   per-chunk exact square counts from the oracle (first 8 chunks with any):", [(int(c), int(n)) for c, n in zip(*np.unique(cs, return_counts=True))][:8], " sum =", len(cs))
corner = (jd == 0) | ((jd == 1) & (ud >= M))
print("   corner matches (j=0, or j=1 with u>=M): %d of %d ; squares among them: %d" % (int(corner.sum()), len(drum), int(((js == 0) | ((js == 1) & (us >= M))).sum())))
