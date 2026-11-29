# L_379 search: bit-parallel join — measurements, model, prototype, checks

Everything here was produced to answer one question: can the "drum" join (about 6 cycles per
drum match, 83 % of a 13–14 day run) be made much cheaper, and what must be true for the
faster version to be trusted. Numbers below are measured unless marked otherwise.

**Where things were measured.** All timings come from cloud Intel Xeon cores (48 KB L1d, 2 MB L2,
no SMT) with the code restricted to AVX2/BMI2 (`-mavx2 -mbmi -mbmi2 -mpopcnt -mlzcnt -mtune=znver3`,
no zmm or mask registers in the binaries). There is no Zen 3 data point. Cycle counts are core
cycles calibrated with an `imul` chain. A scalar baseline written from the description of the
current program measures 5.6–7.0 cycles per pair on these machines (about 6.2 typical), so ratios
to it are the transferable part.

## Results in one table

| kernel | geometry | cycles per pair (incl. row construction) | vs scalar baseline |
|---|---|---|---|
| K0 scalar (two table lookups + 4 byte rings, early exit) | any | 5.6–7.0 | 1 |
| K0b same tables, branch-free | 115 v per window | 3.1–3.5 | 1.8–2× |
| K2 `vpshufb` bit test, no precomputed rows, 8 rings | 115 v per window | 0.83–0.90 | 7× |
| K1 bit rows, exact per-u windows, 8 rings | 115 v per window | 0.52–0.53 | 12× |
| K1 bit rows, exact per-u windows, 12 rings | 115 v per window | 0.61–0.69 | 9–10× |
| K3 bit rows, cell-major (cells of 256 v), 14 rings | 500 v per window | 0.20–0.24 | 25–30× |
| K3 | 2,000 v per window | 0.095–0.105 | 55–65× |
| K3 | 8,000 v per window | 0.065–0.068 | 85–95× |

Row construction (radix-4 barrel rotation of the Legendre pattern, first two residue bits through
16 precomputed mask combinations): 4.8–5.9 cycles per v entry per ring. A (u, cell) visit with 14
rings costs 16–19 cycles. Every kernel reproduces the scalar reference survivor set exactly
(count and order-independent hash; 180 of 180 configurations in `bench2`).

Cache sensitivity (emulated by replicating the row set, `checks/performance/drv.c`): rows served
from L2 instead of L1 cost about 0.4–0.5 cycle per miss; a 32 KB L1 used alone adds 7–12 % per
visit, a 16 KB SMT share 23–33 %. Working assumption for a 5900X with 24 threads: 1.2–1.7× the
K3 cycle counts above, 1.1–1.5× for K1. Not verifiable here.

## Projections for the whole run (model: `costmodel/costmodel.py`)

| configuration | total | speed-up |
|---|---|---|
| today | 6.0–7.2·10^16 cycles (13–14 days) | 1 |
| branch-free scalar path only | about 65 % of today (estimate) | 1.5× |
| same drum and lists, join replaced by K1 with 12 rings | 26–36 % of today, about 4 days | 2.8–3.8× |
| drum ≤ 83, streams re-balanced (n_u ≈ 4.0·10^12, n_v ≈ 2.0·10^12, about 2,130 v per window), K3 with 14 rings | 2.7–5.4·10^15 cycles, 12–23 h | 13–27× (central 16–19×) |

The last line assumes gather + sort stay at today's 186–223 cycles per list element or better.
They are not measured for the new record formats, and at this speed their DRAM traffic (about
50 GB/s with 32-byte records and three radix passes) exceeds what dual-channel DDR4 delivers, so
chunks must become cache-sized or records slimmer. Drum ≤ 79 has fewer elements still but its
per-cell u stream (about 1.8 MB per thread) no longer fits the L2 share; ≤ 83 is the safer target.

## Exact checksums for the window [10^25, 1.23·10^25)

Perfect squares n² with n odd and coprime to every odd prime ≤ 379 pass every test of the search.
`costmodel/count_squares.c` counts them (two independent Legendre-phi style counts agree):

    count   = 32347117619        (n in [3162277660169, 3507135583351))
    sum n   = 10033734205753084333  (mod 2^64)
    sum n^2 = 8849678780378298483   (mod 2^64)
    xor n   = 3234850989319

Squares still alive after the rings up to p (n coprime to odd primes ≤ p), usable as exact
per-depth checks: `costmodel/squares_alive_by_ring.txt` (p = 83: 42400998830, p = 89: 41924583492,
p = 131: 38967965436, p = 157: 37653472750, p = 163: 37422467187, p = 181: 36573542351,
p = 199: 35828836710). Build the counter with `gcc -O2 -o count_squares count_squares.c`.

The window also contains the published, unreviewed candidate N0 = 12299505549823064272744801
(≡ 1 mod 8, not a square, Legendre symbol +1 at every odd prime ≤ 389, −1 at 397; 4.9·10^20 below
HI). A correct run must report it.

## Directory map

- `bench1/` — short-window benchmark (K0, K0b, K1, K2, row builders). `./run_all.sh` rebuilds and
  runs; raw output in `raw/`.
- `bench2/` — long-window benchmark (K3 cell-major variants, K4). Build:
  `gcc -O3 -mavx2 -mbmi -mbmi2 -mpopcnt -mlzcnt -mtune=znver3 -o bench main.c -lm`, run
  `REPS=5 taskset -c 2 ./bench 500 2000 8000`; raw output in `raw/run_1.txt`.
- `costmodel/` — `costmodel.py` (exact M, class counts, funnel survivors, cost model, four-list
  splits, sub-window analysis) with its output; `count_squares.c`, `squares_exact.txt` and
  `squares_alive_by_ring.txt`.
- `proto/` — exact scaled-down prototype in Python (`drum.py`: u-major, cell-major and
  cell-major-on-truncated-keys joins) with an independent reference sieve, 1,584 randomized cases,
  recomputation of L_p for p ≤ 103, and 45 injected silent-drop bugs (`./run_all.sh`,
  matrix in `logs/mutant_matrix.md`).
- `gaps/` — complete enumerations of non-square solutions for small p in units of the naive mean
  gap (`gaps.py`, `gaps_summary.txt`; build the enumerator first with
  `gcc -O2 -o enum_solutions enum_solutions.c -lm`) and the conductor-count calculation (`depletion.py`).
- `checks/` — work of three independent reviewers: `performance/` (re-runs, cache emulation,
  re-derived projections), `correctness/` (second small-scale model with 30 mutants, unit probes
  of the row builder, square test and tail arithmetic, detection power of the square count),
  `number_theory/` (independent enumerator, 36 primes up to 193, Legendre-phi square count).
  The correctness and number-theory reviewers were cut off by a container restart before writing
  their reports; their programs and outputs are complete as far as they go.

## Caveats

- No Zen 3 measurement; gather/sort with the new record formats and the tail after the
  bit-parallel stage (assumed 100 cycles per survivor) are not measured.
- `bench2` calibrates the clock once per process on a VM whose core clock moved by about ±10 %;
  the table above uses the re-measured ranges, not the best single run.
- Literature was checked through web search results only (arxiv.org, cr.yp.to and oeis.org could
  not be fetched from this session), so statements about the inside of the papers are
  paraphrases of what the search tool relayed.
