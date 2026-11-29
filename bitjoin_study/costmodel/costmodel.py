#!/usr/bin/env python3
"""Numeric cost model for the L_379 pseudosquare search (drum + funnel, meet in the middle).

Pure standard library.  Run:  python3 costmodel.py
Everything is exact integer / Fraction arithmetic unless a float is printed.

Notation
  drum   = ring Z/8 plus the odd primes in a set D
  M      = 8 * prod(D)                   drum modulus
  C      = prod((q-1)/2 for q in D)      allowed classes mod M
  P      = C * W / M                     expected drum matches ("pairs") in a window of width W
  n_u, n_v with n_u * n_v = C            sizes of the two merged streams (u = a+b, v = c+d)
"""
from math import prod, log, exp, isqrt, sqrt
from fractions import Fraction
from bisect import bisect_right

def primes_upto(n):
    s = bytearray([1]) * (n + 1); s[0] = s[1] = 0
    for i in range(2, isqrt(n) + 1):
        if s[i]:
            s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]

ODD = [q for q in primes_upto(400) if q > 2]
LO, HI = 10**25, 123 * 10**23
W = HI - LO
CYC_PER_S = 12 * 4.3e9 * 1.25          # assumption: 12 cores at 4.3 GHz, SMT throughput gain 1.25
DAY = 86400.0

def legendre(a, q):
    a %= q
    if a == 0:
        return 0
    return 1 if pow(a, (q - 1) // 2, q) == 1 else -1

def M_of(D): return 8 * prod(D)
def C_of(D): return prod((q - 1) // 2 for q in D)
def passfrac(qs):
    f = Fraction(1)
    for q in qs:
        f *= Fraction(q - 1, 2 * q)
    return f

def section(t): print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)

# ---------------------------------------------------------------------------------------------
section("0. Known values: sanity checks of the definition")
def is_pseudosquare_candidate(N, p):
    """N = 1 mod 8, non-square, Legendre symbol +1 at every odd prime <= p."""
    if N % 8 != 1 or isqrt(N) ** 2 == N:
        return False
    return all(legendre(N, q) == 1 for q in ODD if q <= p)
def first_failing_prime(N):
    for q in primes_upto(2000):
        if q > 2 and legendre(N, q) != 1:
            return q
KNOWN = {"L_367 (Sorenson 2010, Table 1)": 3655334429477057460046489,
         "L_373 (Sorenson 2010, Table 1)": 4235025223080597503519329,
         "N0 (candidate published on GitHub, unreviewed)": 12299505549823064272744801}
for name, N in KNOWN.items():
    print(f"{name:48s} N={N}  N mod 8={N % 8}  square={isqrt(N)**2 == N}  first odd prime where (N/q)!=+1: {first_failing_prime(N)}")
print(f"window [LO,HI) = [1e25, 1.23e25), W = {W:.3e};  N0 - LO = {KNOWN['N0 (candidate published on GitHub, unreviewed)'] - LO:.4e}"
      f"  (N0 lies {HI - KNOWN['N0 (candidate published on GitHub, unreviewed)']:.3e} below HI)")

# ---------------------------------------------------------------------------------------------
section("1. Drum modulus M_p, allowed classes C_p, expected drum matches P = C_p*W/M_p")
print(f"{'p':>4} {'M_p':>12} {'C_p':>12} {'density C/M':>12} {'P=C*W/M':>12} {'bits(M)':>8}")
for p in [q for q in ODD if 53 <= q <= 113]:
    D = [q for q in ODD if q <= p]
    Mp, Cp = M_of(D), C_of(D)
    print(f"{p:>4} {float(Mp):12.4e} {float(Cp):12.4e} {Cp / Mp:12.4e} {float(Fraction(Cp * W, Mp)):12.4e} {Mp.bit_length():>8}")
D89 = [q for q in ODD if q <= 89]
M89, C89 = M_of(D89), C_of(D89)
print(f"\nexact M_89 = {M89}")
print(f"exact C_89 = {C89}")
print("NOTE: the brief says 'M ~ 1.6e35'; the exact value is 9.507e34.  1.6e35 does not correspond to any")
print("      prefix drum; the class count 3.44e26 and the '~1e16 pairs' in the brief agree with 9.507e34")
print(f"      (P = {float(Fraction(C89 * W, M89)):.3e}).")

# ---------------------------------------------------------------------------------------------
section("2. Current drum (<= 89): expected pairs surviving after each funnel ring")
P89 = Fraction(C89 * W, M89)
surv = P89
print(f"{'ring':>5} {'q':>4} {'survivors':>12} {'1 in':>12}")
funnel = [q for q in ODD if 89 < q <= 379]
for i, q in enumerate(funnel, 1):
    surv *= Fraction(q - 1, 2 * q)
    if i <= 24 or i == len(funnel) or i % 8 == 0:
        print(f"{i:>5} {q:>4} {float(surv):12.4e} {float(P89 / surv):12.4e}")
print(f"funnel rings: {len(funnel)};  non-square survivors of the whole funnel predicted by naive density: {float(surv):.3f}")

# ---------------------------------------------------------------------------------------------
section("3. Perfect squares that pass every test")
a, b = isqrt(LO - 1) + 1, isqrt(HI - 1) + 1          # n in [a, b)  <=>  n^2 in [LO, HI)
frac = Fraction(1, 2)
for q in ODD:
    if q <= 379:
        frac *= Fraction(q - 1, q)
est = float((b - a) * frac)
print(f"n ranges over [{a}, {b}) : {b - a} integers")
print(f"fraction odd and coprime to all odd primes <= 379 : {float(frac):.6f}")
print(f"estimated count of always-passing squares in the window : {est:.4e}")
print("exact count: see count_squares.c in this directory (segmented sieve), result in squares_exact.txt")
# funnel depth at which squares outnumber non-square survivors (current drum)
s = P89
for i, q in enumerate(funnel, 1):
    s *= Fraction(q - 1, 2 * q)
    if float(s) < est:
        print(f"squares ({est:.3e}) outnumber non-square survivors after funnel ring {i} (q={q}): {float(s):.3e} non-squares left")
        break

# ---------------------------------------------------------------------------------------------
section("4. Naive density heuristic (see the report: it over-predicts near the first solution)")
def delta(p): return Fraction(1, 8) * passfrac([q for q in ODD if q <= p])
for p in (367, 373, 379, 383, 389):
    d = delta(p)
    print(f"p={p}: density {float(d):.4e}, mean gap {float(1 / d):.4e}, naive expected non-square solutions in window {float(d * W):.3f},"
          f" below 1e25: {float(d * LO):.2f}")
print("known first solutions measured in mean gaps (X*density at the first non-square solution):")
for name, N, p in (("L_367", KNOWN["L_367 (Sorenson 2010, Table 1)"], 367), ("L_373", KNOWN["L_373 (Sorenson 2010, Table 1)"], 373),
                   ("N0 as a p=379 solution", KNOWN["N0 (candidate published on GitHub, unreviewed)"], 379)):
    print(f"   {name:24s} {float(delta(p) * N):6.2f} mean gaps")

# ---------------------------------------------------------------------------------------------
section("5. Parametric cost model  T = alpha*P + c_s*P*pass(k) + beta*(n_u + 2 n_v)  [cycles]")
def best_split(D, ratio=2.0):
    """Split the factors (q-1)/2, q in D, into u-side and v-side minimising n_u + ratio*n_v.
    Meet in the middle over subsets; returns (n_u, n_v, u_primes, v_primes)."""
    qs = [q for q in D if q > 3]                    # 3 contributes a factor 1
    Cd = C_of(D)
    h = len(qs) // 2
    A, B = qs[:h], qs[h:]
    def subs(L):
        out = [(1, 0)]
        for i, q in enumerate(L):
            f = (q - 1) // 2
            out += [(pr * f, m | (1 << i)) for pr, m in out]
        return sorted(out)
    SA, SB = subs(A), subs(B)
    keysB = [x[0] for x in SB]
    target = sqrt(ratio * Cd)
    best = None
    for pa, ma in SA:
        j = bisect_right(keysB, target / pa)
        for jj in (j - 1, j):
            if 0 <= jj < len(SB):
                nu = pa * SB[jj][0]
                nv = Cd // nu
                cost = nu + ratio * nv
                if best is None or cost < best[0]:
                    best = (cost, nu, nv, ma, SB[jj][1])
    _, nu, nv, ma, mb = best
    up = [q for i, q in enumerate(A) if ma >> i & 1] + [q for i, q in enumerate(B) if mb >> i & 1]
    vp = [q for q in qs if q not in up]
    return nu, nv, up, vp

def model(D, alpha, beta, k, cs=30.0, split=None):
    Md, Cd = M_of(D), C_of(D)
    P = float(Fraction(Cd * W, Md))
    rest = [q for q in ODD if q not in D and q <= 379]
    passk = float(passfrac(rest[:k])) if k else 1.0
    nu, nv = (split if split else best_split(D)[:2])
    T = alpha * P + (cs * P * passk if k else 0.0) + beta * (nu + 2 * nv)
    return dict(P=P, nu=nu, nv=nv, T=T, pairs_per_u=P / nu, pairs_per_v=P / nv, elem=beta * (nu + 2 * nv), pair=alpha * P)

SCEN = [("a today (user profile)", 6.0, 220.0, 0),
        ("b", 1.0, 220.0, 8), ("c", 0.45, 220.0, 8), ("d", 0.2, 220.0, 10),
        ("e", 0.1, 150.0, 12), ("f", 0.06, 100.0, 12), ("g", 0.03, 60.0, 14)]
DRUMS = {p: [q for q in ODD if q <= p] for p in (61, 67, 71, 73, 79, 83, 89, 97, 101)}
CUR_SPLIT = (int(3.6e13), C89 // int(3.6e13))        # the user's current stream sizes (approximately)

print("Sanity check of scenario (a) against the user's profile:")
P_user = 1.0e16
tot_user = 6.0 * P_user / 0.83
elem = int(3.6e13) + 2 * (C89 // int(3.6e13))
print(f"  user: ~1e16 pairs * 6 cycles = 83% of the run -> total {tot_user:.2e} cycles = {tot_user / CYC_PER_S / DAY:.1f} days at {CYC_PER_S:.3g} cycles/s")
print(f"  gather+sort = 17% -> {0.17 * tot_user:.2e} cycles over n_u + 2 n_v = {elem:.3e} elements = {0.17 * tot_user / elem:.0f} cycles per element (beta)")
print(f"  with the exact P = {float(P89):.3e}: join share would be {6 * float(P89):.2e} cycles")

print(f"\n{'scenario':24s} {'alpha':>5} {'beta':>5} {'k':>3} | {'best drum':>9} {'n_u':>9} {'n_v':>9} {'pairs/u':>9} {'pairs/v':>9} {'P':>9} {'cycles':>9} {'days':>7} |"
      f" {'keep <=89, current split: cycles':>32} {'days':>6}")
for name, al, be, k in SCEN:
    res = {p: model(D, al, be, k) for p, D in DRUMS.items()}
    pbest = min(res, key=lambda p: res[p]["T"])
    r = res[pbest]
    cur = model(DRUMS[89], al, be, k, split=CUR_SPLIT)
    print(f"{name:24s} {al:5.2f} {be:5.0f} {k:3d} | {'<=' + str(pbest):>9} {r['nu']:9.2e} {r['nv']:9.2e} {r['pairs_per_u']:9.1f} {r['pairs_per_v']:9.1f} {r['P']:9.2e}"
          f" {r['T']:9.2e} {r['T'] / CYC_PER_S / DAY:7.2f} | {cur['T']:32.2e} {cur['T'] / CYC_PER_S / DAY:6.2f}")

print("\nAll prefix drums for scenarios (e) and (f)  [cycles, days]:")
for name, al, be, k in SCEN[4:6]:
    print(f"  scenario {name}: alpha={al} beta={be} k={k}")
    for p, D in DRUMS.items():
        r = model(D, al, be, k)
        print(f"    drum <={p:3d}: P={r['P']:.2e} n_u={r['nu']:.2e} n_v={r['nv']:.2e} pairs/u={r['pairs_per_u']:9.1f} pair part={r['pair']:.2e} element part={r['elem']:.2e}"
              f" total={r['T']:.2e} = {r['T'] / CYC_PER_S / DAY:6.2f} d")

# ---------------------------------------------------------------------------------------------
section("5b. Model with MEASURED kernel costs (bench1/raw/run_1.txt, bench2/raw/run_1.txt)")
# Measured on an Intel Xeon restricted to AVX2 (core cycles calibrated with an imul chain); on Zen 3 expect the
# AVX2 kernel terms to cost 1.0-1.5x these cycle counts (factor `zen`).  The scalar baseline measured 5.9-6.2
# cycles per pair on the same machine, the user's Zen 3 figure is ~6.
#   short windows (< 256 v), exact per-u windows (bench1 K1 "defer"): ~41 cycles per u-window for k = 8..12
#   long windows, cell-major, cells of 256 v (bench2 K3):             ~15 cycles per (u, cell) visit for k = 14
#   row construction: ~5.5 cycles per gathered v entry per ring
#   survivors of the bit-parallel stage: ~100 cycles each (exact N, remaining rings; an estimate, not measured)
def measured(D, k, beta_gs, zen=1.0, split=None, c_win=41.0, c_visit=15.0, c_bld=5.5, c_tail=100.0):
    Md, Cd = M_of(D), C_of(D)
    P = float(Fraction(Cd * W, Md))
    rest = [q for q in ODD if q not in D and q <= 379]
    passk = float(passfrac(rest[:k]))
    nu, nv = (split if split else best_split(D)[:2])
    w1 = P / (2 * nu)                                  # v per u per j-window
    per_u_window = c_win if w1 < 200 else c_visit * (w1 / 256.0 + 1.0)
    join = zen * 2 * nu * per_u_window
    build = zen * 2 * nv * k * c_bld
    tail = P * passk * c_tail
    gs = beta_gs * (nu + 2 * nv)
    T = join + build + tail + gs
    return dict(P=P, nu=nu, nv=nv, w1=w1, join=join, build=build, tail=tail, gs=gs, T=T, alpha=(join + build) / P)
TODAY = 6.0 * 1.0e16 / 0.83
print(f"today (user profile): {TODAY:.2e} cycles = {TODAY / CYC_PER_S / DAY:.1f} days at the assumed {CYC_PER_S:.3g} cycles/s")
print(f"{'configuration':44s} {'k':>3} {'beta':>5} {'zen':>4} | {'n_u':>8} {'n_v':>8} {'v/window':>8} {'cyc/pair':>8} | {'join':>8} {'build':>8} {'tail':>8} {'gath+sort':>9} | {'total':>8} {'hours':>6} {'x faster':>8}")
CONF = [("drum <=89, current lists, exact windows", DRUMS[89], 8, CUR_SPLIT),
        ("drum <=89, current lists, exact windows", DRUMS[89], 12, CUR_SPLIT),
        ("drum <=83, re-balanced, cell-major", DRUMS[83], 14, None),
        ("drum <=79, re-balanced, cell-major", DRUMS[79], 14, None),
        ("drum <=73, re-balanced, cell-major", DRUMS[73], 14, None)]
for beta_gs in (223.0, 100.0):
    for zen in (1.0, 1.5):
        for name, D, k, split in CONF:
            r = measured(D, k, beta_gs, zen=zen, split=split)
            print(f"{name:44s} {k:3d} {beta_gs:5.0f} {zen:4.1f} | {r['nu']:8.2e} {r['nv']:8.2e} {r['w1']:8.0f} {r['alpha']:8.3f} | {r['join']:8.2e} {r['build']:8.2e} {r['tail']:8.2e} {r['gs']:9.2e} |"
                  f" {r['T']:8.2e} {r['T'] / CYC_PER_S / 3600:6.1f} {TODAY / r['T']:8.1f}")
        print()

# ---------------------------------------------------------------------------------------------
section("6. Four-list splits for the re-tuned drums")
def four_lists(D, ratio, cap=2 * 10**8, chunk_u=4 * 10**6):
    nu, nv, up, vp = best_split(D, ratio=ratio)
    def two(side):
        fs = sorted(((q - 1) // 2, q) for q in side)
        best = None
        n = len(fs)
        for m in range(1 << n):
            big = prod(f for i, (f, q) in enumerate(fs) if m >> i & 1)
            if big <= cap and (best is None or big > best[0]):
                best = (big, m)
        big, m = best
        bigq = [q for i, (f, q) in enumerate(fs) if m >> i & 1]
        smallq = [q for i, (f, q) in enumerate(fs) if not m >> i & 1]
        return big, prod((q - 1) // 2 for q in smallq), bigq, smallq
    B, A, Bq, Aq = two(up)
    Dd, Cc, Dq, Cq = two(vp)
    return dict(nu=nu, nv=nv, A=A, B=B, C=Cc, D=Dd, Aq=Aq, Bq=Bq, Cq=Cq, Dq=Dq, run=chunk_u / A)
for p in (83, 79):
    r = four_lists(DRUMS[p], ratio=2.0)
    print(f"drum <= {p}: n_u = {r['nu']:.3e}, n_v = {r['nv']:.3e}")
    print(f"   A (small, u side): {r['A']:>10d} entries, rings {r['Aq']} (+ rings 8 and 3 anywhere)")
    print(f"   B (big,   u side): {r['B']:>10d} entries, rings {r['Bq']}")
    print(f"   C (small, v side): {r['C']:>10d} entries, rings {r['Cq']}")
    print(f"   D (big,   v side): {r['D']:>10d} entries, rings {r['Dq']}")
    print(f"   expected run of B per (a, chunk) for a chunk of 4e6 u: {r['run']:.1f} elements")

# ---------------------------------------------------------------------------------------------
section("7. Processing the window in m ordered sub-windows (stop at the first that contains a solution)")
def cost_of_width(w, al, be, k):
    best = None
    for p, D in DRUMS.items():
        Md, Cd = M_of(D), C_of(D)
        P = float(Fraction(Cd * w, Md))
        rest = [q for q in ODD if q not in D and q <= 379]
        nu, nv, _, _ = best_split(D)
        T = al * P + (30.0 * P * float(passfrac(rest[:k])) if k else 0.0) + be * (nu + 2 * nv)
        if best is None or T < best:
            best = T
    return best
for label, al, be, k in (("today (a)", 6.0, 220.0, 0), ("bit-parallel (f)", 0.06, 100.0, 12)):
    full = cost_of_width(W, al, be, k)
    print(f"{label}: full window = {full:.3e} cycles")
    for lam in (2.9, 1.0, 0.5):
        row = []
        for m in (1, 2, 4, 8, 16):
            sub = cost_of_width(W // m, al, be, k)
            ph = exp(-lam / m)                       # P(no solution in one sub-window), Poisson rate lam over the window
            exp_n = sum((i + 1) * ph**i * (1 - ph) for i in range(m)) + m * ph**m
            row.append(f"m={m}: exp {exp_n * sub / full:5.2f} worst {m * sub / full:5.2f}")
        print(f"   expected solutions below N0 in window = {lam}:  " + " | ".join(row))
print("(relative to processing the whole window at once; 'worst' = no smaller solution exists, every sub-window is needed)")
