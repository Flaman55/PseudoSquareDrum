#!/bin/bash
# verify_drum10.sh -- checks drum10 against drum9 on the real L_379 window before drum10 takes
# over the run, and measures both on the same work.
#
#  1. builds drum10 and drum9_ref (drum9 plus CHUNK_RANGE and an exact final line, nothing else);
#  2. runs the same block of chunks (the next ones the run would do) in the order
#     drum9_ref, drum10, drum10, drum9_ref; each prints matches, survivors and the work time;
#     the counts of all four runs must be identical;
#  3. runs the chunk that holds N0 = 12299505549823064272744801 with both programs: each must
#     report it.
# Nothing here reads or writes the run's checkpoint (CHUNK_RANGE runs never touch it).
# Sources are taken from ../versions; run from any folder.
# Output: verify_drum10_<date>.txt in this folder.
set -u
cd "$(dirname "$0")"
OUT="verify_drum10_$(date +%Y%m%d_%H%M).txt"
ARGS="379 24 0 20 26 10000000000000000000000000 12300000000000000000000000"
RANGE="${RANGE:-1269739:1272139}"
N0CHUNK="3195297:3195298"
log() { echo "$*" | tee -a "$OUT"; }

log "verify_drum10  $(date)  range $RANGE"
gcc -O3 -march=native -fopenmp ../versions/drum10.c -o drum10 -lm || exit 1
gcc -O3 -march=native -fopenmp ../versions/drum9_ref.c -o drum9_ref -lm || exit 1
log "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"

for prog in drum9_ref drum10 drum10 drum9_ref; do
    line=$(CHUNK_RANGE=$RANGE ./$prog $ARGS 2>/dev/null | grep CHUNKS)
    log "$prog  $line"
done
for prog in drum10 drum9_ref; do
    line=$(CHUNK_RANGE=$N0CHUNK ./$prog $ARGS 2>/dev/null | grep CHUNKS)
    log "N0 chunk  $prog  $line"
done

# the four runs on RANGE must agree on matches and survivors
n=$(grep -E "^drum(10|9_ref) " "$OUT" | grep -o "matches=[0-9]*  survivors=[0-9]*" | sort -u | wc -l)
n0=$(grep "^N0 chunk" "$OUT" | grep -c "best=12299505549823064272744801")
if [ "$n" = "1" ] && [ "$n0" = "2" ]; then log "RESULT: identical counts in all four runs, N0 found by both: OK"
else log "RESULT: MISMATCH ($n distinct count lines, N0 found $n0 of 2): do not switch to drum10"; fi
