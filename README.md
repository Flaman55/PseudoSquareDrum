# PseudoSquareDrum: the versions of the drum search for pseudosquares

Author: Artur Flamandzki.

Code and measurements for the paper *Searching for pseudosquares on one desktop computer: a
meet-in-the-middle drum, a bit-parallel funnel and memory traffic* (A. Flamandzki, 2026,
https://doi.org/10.5281/zenodo.24661069). The
final program and the verified result L_379 = L_383 = L_389 = 12299505549823064272744801 are in
https://github.com/Flaman55/PseudoSquareSearch (paper: https://doi.org/10.5281/zenodo.24659268).

## Contents

- `versions/`: the programs, one file per version.

  | file | change |
  |---|---|
  | `drum4.c` | four-list drum (CRT lists A, B, C, D), heap streams, window mode `LO HI` |
  | `drum5.c` | sorted chunks: runs of B gathered, radix sorted, joined by two pointers |
  | `drum6.c` | residues of 8 funnel primes packed in one 64-bit word |
  | `drum7.c` | radix sort on the top bits only, insertion sort inside the groups |
  | `drum8.c` | v split by the classes of the first funnel prime (slower; a negative result) |
  | `drum9.c` | CRT pairs of funnel primes (97·101, 103·107), one lookup per pair |
  | `drum9_ref.c` | drum9 with a test option (`CHUNK_RANGE`) and exact final counts |
  | `drum10.c` | bit-parallel funnel over 12 primes (bit rows, AND over the window of u) |
  | `drum11.c` | keys only, gathered into buckets, sorted and joined per bucket in cache |

- `measurements/`: `RESULTS.md` (all timings of the paper with their settings),
  `verify_drum10.sh`, `verify_drum11.sh` and their outputs (same chunks, ABBA order, identical
  counts required), `bench.py` (stage projections for the early programs).
- `bitjoin_study/`: the study of the bit-parallel join (kernels, row builder, cost model,
  a scaled-down prototype with injected faults, exact square counts); see its README.

## Build and measure

Linux or WSL, GCC with OpenMP; the four lists of the L_379 window take about 2.5 GB of RAM.

    cd versions
    gcc -O3 -march=native -fopenmp drum7.c -o drum7 -lm
    BENCH=600 ./drum7 379 24 0 20 26 10000000000000000000000000 12300000000000000000000000

With `BENCH=s` a program works for about s seconds on a scrambled sample of the chunks and
prints the projected time for the window. drum10 and drum11 project from drum matches; the
same-chunk comparisons are the scripts in `measurements/` (they build from `versions/`
and write their output next to themselves):

    bash measurements/verify_drum11.sh

## License

Apache-2.0, see [LICENSE](LICENSE). The programs were written with Claude Opus 5.5, the bit-row
builder and the study in `bitjoin_study/` with Claude Fable 5.1 (Anthropic), under the author's
direction.
