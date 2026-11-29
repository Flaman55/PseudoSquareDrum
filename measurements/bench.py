#!/usr/bin/env python3
"""Benchmark of the pseudosquare searchers: each program runs one stage [2^e, 2^(e+1))
for a few seconds (BENCH mode, work units in scrambled order), prints the projected
stage time and stops. No result is computed, only the time it would take.

usage:
  python3 bench.py P [--threads 24] [--exps 50,54,58,62] [--seconds 30]
                     [--progs ring_funnel,drum_funnel,drum4] [--target 63]
                     [--drum-args "0 25"]  [--drum4-args "16 26"]

  --target E   adds an estimate of a full run up to 2^E (sum of all stages, fitted
               from the measured exponents, geometric growth per doubling)
"""
import argparse, math, os, re, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("p", type=int)
ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--exps", default="50,54,58,62")
ap.add_argument("--seconds", type=float, default=30)
ap.add_argument("--progs", default="ring_funnel,drum_funnel,drum4")
ap.add_argument("--target", type=float, default=None)
ap.add_argument("--drum-args", default="", help="extra args for drum_funnel after start_exp (ylog)")
ap.add_argument("--drum4-args", default="", help="extra args for drum4 after start_exp (hlog slog)")
a = ap.parse_args()

exps = [int(x) for x in a.exps.split(",")]
progs = a.progs.split(",")
here = os.path.dirname(os.path.abspath(__file__))
extra = {"drum_funnel": a.drum_args.split(), "drum4": a.drum4_args.split()}
env = dict(os.environ, BENCH=str(a.seconds))
pat = re.compile(r"projected_stage=([0-9.e+]+)s")

def build(pg):
    """(re)build a program when its binary is missing or older than its source"""
    src, exe = os.path.join(here, pg + ".c"), os.path.join(here, pg)
    if os.path.exists(exe) and os.path.getmtime(exe) >= os.path.getmtime(src):
        return True
    print(f"  building {pg} ...", flush=True)
    r = subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", src, "-o", exe, "-lm"],
                       capture_output=True, text=True)
    if r.returncode:
        print("  build failed (is the old binary still running?):\n" + r.stderr.strip()[:300])
        return False
    return True

progs = [pg for pg in progs if build(pg)]
res = {pg: {} for pg in progs}
for e in exps:
    for pg in progs:
        exe = os.path.join(here, pg)
        cmd = [exe, str(a.p), str(a.threads), str(e)] + extra.get(pg, [])
        print(f"  {pg:12s} 2^{e} ... ", end="", flush=True)
        try:
            out = subprocess.run(cmd, env=env, capture_output=True, text=True,
                                 timeout=a.seconds * 4 + 300).stdout
        except subprocess.TimeoutExpired:
            print("timeout (binary without BENCH mode? rebuild it)"); continue
        m = pat.search(out)
        if not m:
            print("no result:", out.strip()[:120]); continue
        t = float(m.group(1)); res[pg][e] = t
        print(f"{t:,.0f} s")

def fmt(t):
    if t is None: return "-"
    if t < 120: return f"{t:.0f} s"
    if t < 7200: return f"{t/60:.0f} min"
    if t < 172800: return f"{t/3600:.1f} h"
    if t < 3e7: return f"{t/86400:.1f} d"
    return f"{t/3.15e7:.1f} y"

print(f"\nprojected time of one stage [2^e, 2^(e+1)), p={a.p}, threads={a.threads}")
print("  e    " + "".join(f"{pg:>14s}" for pg in progs))
for e in exps:
    print(f"  {e:<5d}" + "".join(f"{fmt(res[pg].get(e)):>14s}" for pg in progs))

if a.target is not None:
    print(f"\nfull run up to 2^{a.target:g} (sum of stages, fitted growth per doubling)")
    for pg in progs:
        pts = sorted(res[pg].items())
        if len(pts) < 2: print(f"  {pg:12s} not enough points"); continue
        # least squares on log2(t) = c0 + c1 * e
        n = len(pts); xs = [e for e, _ in pts]; ys = [math.log2(t) for _, t in pts]
        mx, my = sum(xs) / n, sum(ys) / n
        c1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        c0 = my - c1 * mx
        top = math.ceil(a.target)
        total = sum(2 ** (c0 + c1 * e) for e in range(30, top))
        print(f"  {pg:12s} growth x{2**c1:.2f} per doubling, total ~ {fmt(total)}")
