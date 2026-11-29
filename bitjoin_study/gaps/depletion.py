#!/usr/bin/env python3
"""Why non-square solutions are rarer than the naive density near the first solution, and whether the
effect looks the same at p = 379 as at the small p that can be enumerated completely.

Identity:  #{solutions <= X} = (1/|G|) * sum over the |G| = 2^(k+2) real characters chi (4 characters mod 8
times a subset d of the k odd primes) of  T_chi(X) = sum_{N<=X, gcd(N, 2*3*...*p)=1} chi(N).
The principal character gives delta*X.  Every character whose conductor is much larger than X sees the
perfect squares as an uncancelled +c*sqrt(X) (they ARE the excess of square solutions near 0), but a
character whose conductor is below about X sums to ~0 over full periods: its non-squares carry a negative
bias that cancels the squares.  Hence
      E[#non-square solutions <= X]  ~  delta*X  -  c*sqrt(X) * (#characters with conductor <~ X)/|G|
and, since delta = c/|G|,   deficit / (delta*X)  =  R(p, X) := #{conductors <= X} / sqrt(X).
While R >~ 1 non-square solutions are strongly suppressed.  This script evaluates R at X = t/delta_p.
"""
from math import log, sqrt, exp
from fractions import Fraction
def primes_upto(n): return [q for q in range(3, n + 1, 2) if all(q % d for d in range(3, int(q**0.5) + 1, 2))]
ODD = primes_upto(400)
BIN = 0.0005
def conductor_counts(p, lnmax):
    """cnt[i] = number of squarefree products d of odd primes <= p with ln d in bin i (ln d <= lnmax)."""
    nb = int(lnmax / BIN) + 2
    cnt = [0] * nb
    cnt[0] = 1
    for q in ODD:
        if q > p: break
        s = int(round(log(q) / BIN))
        for i in range(nb - 1 - s, -1, -1):
            if cnt[i]:
                cnt[i + s] += cnt[i]
    pre = [0] * (nb + 1)
    for i in range(nb):
        pre[i + 1] = pre[i] + cnt[i]
    return pre
def S(pre, lnY):
    if lnY < 0: return 0
    i = min(int(lnY / BIN) + 1, len(pre) - 1)
    return pre[i]
def delta(p):
    d = Fraction(1, 8)
    for q in ODD:
        if q <= p: d *= Fraction(q - 1, 2 * q)
    return d
TS = (5, 10, 12.41, 15.27, 20, 40, 100)
print("R(p,t) = (#characters with conductor <= X)/sqrt(X) at X = t/delta_p     [conductors: d, 4d, 8d, 8d]")
print(f"{'p':>5} {'k':>3} " + " ".join(f"t={t:<7g}" for t in TS) + "   exponent dlnN/dlnX at t=13.8")
for p in (23, 31, 43, 61, 79, 97, 113, 137, 181, 229, 281, 331, 367, 373, 379, 389):
    d = float(delta(p))
    k = sum(1 for q in ODD if q <= p)
    lnmax = log(100 / d) + 1
    pre = conductor_counts(p, lnmax)
    row = []
    for t in TS:
        lnX = log(t / d)
        N = S(pre, lnX) + S(pre, lnX - log(4)) + 2 * S(pre, lnX - log(8))
        row.append(N / exp(lnX / 2))
    def NN(lnX): return S(pre, lnX) + S(pre, lnX - log(4)) + 2 * S(pre, lnX - log(8))
    l0 = log(13.8 / d)
    eps = (log(NN(l0 + 0.5)) - log(NN(l0 - 0.5)))
    print(f"{p:>5} {k:>3} " + " ".join(f"{r:9.3f}" for r in row) + f"   {eps:6.3f}")
