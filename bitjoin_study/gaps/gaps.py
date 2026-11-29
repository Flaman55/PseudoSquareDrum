#!/usr/bin/env python3
"""Where do non-square solutions actually fall, in units of the naive mean gap 1/delta_p ?

For each odd prime p in a list, enumerate ALL non-square N <= Tmax/delta_p with N = 1 mod 8 and N a nonzero
quadratic residue modulo every odd prime <= p (enum_solutions.c), and express each as t = delta_p * N
("number of naive mean gaps").  If non-square solutions were Poisson with the naive density delta_p, the
t-values would be a unit-rate Poisson process.  They are not: see the output.
"""
import subprocess, sys
from fractions import Fraction
from math import exp
def primes_upto(n): return [q for q in range(3, n + 1, 2) if all(q % d for d in range(3, int(q**0.5) + 1, 2))]
ODD = primes_upto(400)
def delta(p):
    d = Fraction(1, 8)
    for q in ODD:
        if q <= p: d *= Fraction(q - 1, 2 * q)
    return d
TMAX = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
PLIST = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [q for q in ODD if 23 <= q <= 131]
cpu = sys.argv[3] if len(sys.argv) > 3 else "0"
for p in PLIST:
    d = delta(p)
    X = TMAX / float(d)
    out = subprocess.run(["taskset", "-c", cpu, "./enum_solutions", str(p), repr(X), "23" if p >= 29 else "19"], capture_output=True, text=True).stdout
    ts = [float(d * int(line)) for line in out.splitlines() if line and line[0] != "#"]
    first = ts[0] if ts else float("nan")
    win = sum(1 for t in ts if 12.41 <= t < 15.27)
    print(f"p={p:4d} 1/delta={float(1/d):10.4e} first solution at t={first:6.2f}  count t<10: {sum(t<10 for t in ts):3d}  10-20: {sum(10<=t<20 for t in ts):3d}"
          f"  20-40: {sum(20<=t<40 for t in ts):3d}   in [12.41,15.27): {win}   all t<= {TMAX:g}: {len(ts)}", flush=True)
    with open(f"t_p{p}.txt", "w") as f:
        f.write("\n".join(f"{t:.4f}" for t in ts) + "\n")
