#!/bin/bash
# Build the benchmark with the mandated flags and run it pinned to CPU 1.
# Raw outputs go to raw/run_<n>.txt, build information to raw/build_info.txt.
# usage: ./run_all.sh [nruns (default 5)] [reps per kernel (default 7)]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
NRUNS=${1:-5}
REPS=${2:-7}
CFLAGS="-O3 -mavx2 -mbmi -mbmi2 -mpopcnt -mlzcnt -mtune=znver3"
mkdir -p "$HERE/raw"
gcc $CFLAGS -o "$HERE/bench" "$HERE/bench.c" 2> "$HERE/raw/build_warnings.txt" || { cat "$HERE/raw/build_warnings.txt"; exit 1; }
{
  echo "build line: gcc $CFLAGS -o bench bench.c"
  gcc --version | head -1
  echo "instructions touching zmm or mask registers in the binary: $(objdump -d "$HERE/bench" | grep -cE 'zmm|%k[0-7]')"
  echo "EVEX-only mnemonics or registers 16-31: $(objdump -d "$HERE/bench" | grep -cE 'vpternlog|vmovdq[au](8|16|32|64)|vpand[dq]\b|vpor[dq]\b|vpxor[dq]\b|kmov|\{%k|[xy]mm(1[6-9]|2[0-9]|3[01])')"
  grep -m1 'model name' /proc/cpuinfo
  lscpu | grep -E 'L1d|L2|Model:|Thread|^CPU\(s\)'
} > "$HERE/raw/build_info.txt"
for i in $(seq 1 "$NRUNS"); do
  echo "run $i: $(date -u +%H:%M:%S) loadavg $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$HERE/raw/runs.log"
  taskset -c 1 "$HERE/bench" "$REPS" 0 > "$HERE/raw/run_$i.txt" 2>&1
done
echo "done: $(date -u +%H:%M:%S) loadavg $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$HERE/raw/runs.log"
