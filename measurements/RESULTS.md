# Measurements

Machine: AMD Ryzen 9 5900X (12 cores, 24 threads), 64 GB DDR4, Windows 11 + WSL,
`gcc -O3 -march=native -fopenmp`, 24 threads. Task: p = 379, window
[10^25, 1.23·10^25), drum over the primes up to 89, arguments `379 24 0 20 26 LO HI`.

## Projections by sampling (BENCH)

A scrambled sample of the 8,495,188 chunks is processed and the time is scaled to the window.

| date | program | projected seconds | days | sample of the chunks |
|---|---|---|---|---|
| 2026-11-15 | drum4, whole stage [2^83, 2^84) | about 1.87·10^7 | about 216 | |
| 2026-11-15 | drum4, window | 7,285,766 | 84.3 | 0.0083 % |
| 2026-11-16 | drum5 | 2,868,945 | 33.2 | 0.0209 % |
| 2026-11-16 | drum6 (first session) | 2,168,267 | 25.1 | 0.0278 % |
| 2026-11-16 | drum6 (quiet session, with drum7) | 1,817,110 | 21.0 | |
| 2026-11-16 | drum7 (same session) | 1,378,633 | 16.0 | |
| 2026-11-16 | drum7 built with -DPROF (control) | 1,567,354 | 18.1 | |

The profiling build timed each pair and changed the compiled loop (+13.7 %); per-pair timing
was then removed from the profiling builds.

## Same chunks, ABBA order

Chunks 1269739 .. 1272138 of the window (2,400 consecutive chunks), each program twice.
Raw outputs: `verify_drum10_20261117_2039.txt`, `verify_drum11_20261117_2248.txt`.

| program | seconds | drum matches | survivors |
|---|---|---|---|
| drum9 (`drum9_ref`) | 229.39, 228.64 | 1,407,989,319,680 | 5,460,923 |
| drum10 | 182.86, 182.54 | 1,407,989,319,680 | 5,460,923 |
| drum10 | 182.83, 181.10 | 1,407,989,319,680 | 5,460,923 |
| drum11 | 90.39, 92.85 | 1,407,989,319,680 | 5,460,923 |

`versions/drum11.c` is the final version of drum11; it differs from the one measured here only
in logging and in how Ctrl+C stops a run (the search itself is unchanged).

Projection to the window: seconds × 8.333·10^15 / 1,407,989,319,680 (drum matches in the window
/ in the block): drum9 15.7 days, drum10 12.5 days, drum11 6.3 days. Where the two methods meet,
they agree (drum7 by sampling 16.0 days, drum9 by the fixed block 15.7 days).

## The run

The whole window was computed with drum9 (first 1,269,739 chunks) and drum11 (the rest) in
127.4 h; drum11 ran at 1.7–2.3·10^10 drum matches per second depending on the chunks.
Log: https://github.com/Flaman55/PseudoSquareSearch (RUN_REPORT.md).
