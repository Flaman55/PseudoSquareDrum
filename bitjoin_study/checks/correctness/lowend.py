# Is "density * x" a valid estimate of the number of NON-SQUARE solutions at the low end (x << M)?  Brute-force small analogues.
import numpy as np
from math import isqrt, prod
import model as Mo
P = [p for p in Mo.primes_upto(200) if p > 2]
def nonsq_solutions(p, X):
    qs = [q for q in P if q <= p]; small = [3, 5, 7, 11, 13]; Wm = 8*prod(small)
    res = np.arange(Wm, dtype=np.int64); ok = (res % 8 == 1)
    for m in small: ok &= Mo.QR(m)[res % m]
    ks = np.arange(0, X//Wm + 1, dtype=np.int64)*Wm; out = []
    for r in res[ok]:
        N = ks + r; N = N[N < X]
        for m in qs:
            if m not in small: N = N[Mo.QR(m)[N % m]]
        out.append(N)
    N = np.sort(np.concatenate(out)); r = np.floor(np.sqrt(N.astype(np.float64))).astype(np.int64)
    sq = (r*r == N) | ((r+1)*(r+1) == N)
    dens = 1/8
    for q in qs: dens *= (q-1)/(2*q)
    return N[~sq], int(sq.sum()), dens
for p, X in ((23, 10**9), (31, 10**10), (41, 3*10**10), (47, 10**11), (59, 10**11)):
    ns, nsq, dens = nonsq_solutions(p, X)
    line = "p=%3d density=%.3e L_p=%d (L_p*density=%.1f) | non-squares found vs density*x at x = " % (p, dens, ns[0], ns[0]*dens)
    for mult in (10, 30, 100, 300, 1000, 3000, 10000):
        x = mult/dens
        if x <= X: line += "[%g/dens: %d vs %d] " % (mult, int((ns < x).sum()), mult)
    print(line)
