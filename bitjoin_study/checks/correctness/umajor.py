# (a) u-major variant with windows taken on truncated keys: do losses and gains cancel in the scalar square count?
# (b) full-scale corner emptiness: bound on the modulus of one side given its class count.
import numpy as np
from math import prod
import model as Mo
m = Mo.Model([[8, 3, 31], [5, 7, 29, 37], [11, 13, 23], [17, 19]], [41, 131, 257], [43, 47, 53, 59, 61, 67], 5.49e-3, 5.49e-3*1.23, 29, 32, 48)
T = m.truth(); M, LO, HI, t = m.M, m.LO, m.HI, m.t
V = np.sort(m.V); Vkey = V >> t; U = m.U; rings = m.bit_rings + m.tail_rings
def join(variant):
    allN = []
    for j in range(4):
        lo = LO + j*M - U; hi = HI + j*M - U
        if variant == 'exact':   k0 = np.searchsorted(V, lo, 'left'); k1 = np.searchsorted(V, hi, 'left')
        elif variant == 'trunc': k0 = np.searchsorted(Vkey, np.maximum(lo, 0) >> t, 'left'); k1 = np.searchsorted(Vkey, np.maximum(hi, 0) >> t, 'left')
        else:                    k0 = np.searchsorted(Vkey, np.maximum(lo, 0) >> t, 'left'); k1 = np.searchsorted(Vkey, np.maximum(hi - 1, 0) >> t, 'right')
        k1 = np.where(hi <= 0, k0, k1); cnt = np.maximum(k1 - k0, 0); tot = int(cnt.sum())
        ui = np.repeat(np.arange(len(U)), cnt); vi = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(k0, cnt)
        allN.append(U[ui] + V[vi] - j*M)
    N = np.concatenate(allN); npairs = len(N); inw = (N >= LO) & (N < HI)
    for q in rings: keep = Mo.QR(q)[N % q]; N = N[keep]; inw = inw[keep]
    sq = Mo.is_square(N)
    return npairs, int(sq.sum()), int((sq & inw).sum()), int((sq & ~inw).sum()), int((~sq & inw).sum()), int((~sq & ~inw).sum())
print("exact square count %d, true solutions %d, drum matches %d, 2^t/W = %.4f" % (T['sq'], len(T['sols']), T['nmatch'], 2**t/(HI-LO)))
for v, label in (('exact', 'exact per-u windows (full precision)'), ('trunc', 'windows on truncated keys, half-open, NO exact re-check'), ('wide', 'windows widened on truncated keys, NO exact re-check')):
    npairs, sq, sq_in, sq_out, ns_in, ns_out = join(v)
    print("%-58s pairs=%7d squares counted=%5d (delta %+4d) = in-window %5d (lost %3d) + out-of-window %3d ; solutions in-window %4d (lost %2d), out-of-window reported %2d"
          % (label, npairs, sq, sq - T['sq'], sq_in, T['sq'] - sq_in, sq_out, ns_in, len(T['sols']) - ns_in, ns_out))
# (b)
odd = [p for p in Mo.primes_upto(89) if p > 2]; Mfull = 8*prod(odd); HIf = 123*10**23; thr = Mfull/HIf
print("full scale: a list has an element below HI (or above M-HI) only if its modulus > M/HI = %.3e; a side has u<HI only if BOTH its lists do, i.e. side modulus > %.3e" % (thr, thr*thr))
for n_side, name in ((3.6e13, 'u side (|A||B|~3.6e13)'), (9.57e12, 'v side (|C||D|~9.57e12)')):
    best = 0.0                                   # maximise modulus subject to class count <= 1.5*n_side: exhaustive over subsets is 2^23 -> use DP over sorted ratio instead (upper bound)
    fac = sorted(((p-1)//2, p) for p in odd); cnt = 1; k = 0
    while k < len(fac) and cnt*fac[k][0] <= 1.5*n_side: cnt *= fac[k][0]; k += 1
    ub = 1.5*n_side * 2**k * prod(p/(p-1) for _, p in fac[:k]) * 8
    print("   %s: at most %d odd primes fit; modulus <= %.2e  -> corners provably empty: %s" % (name, k, ub, ub < thr*thr))
print("   j=0 needs all four lifts < HI: possible only if HI > M^(3/4) = %.3e (HI = %.3e) -> provably empty: %s" % (Mfull**0.75, HIf, HIf < Mfull**0.75))
LOf = 10**25
print("   continuum estimate of corner matches (j=1 with u>=M): fraction (HI^2+HI*LO+LO^2)/(6M^2) = %.2e -> %.1e pairs in the whole run" % ((HIf**2+HIf*LOf+LOf**2)/(6*Mfull**2), 8.3331e15*(HIf**2+HIf*LOf+LOf**2)/(6*Mfull**2)))
print("   j weights at full scale (continuum): j=1: 1/6 = %.3e pairs, j=2: 2/3 = %.3e, j=3: 1/6 = %.3e" % (8.3331e15/6, 8.3331e15*2/3, 8.3331e15/6))
