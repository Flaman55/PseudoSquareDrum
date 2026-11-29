#!/bin/bash
# verify_drum11.sh -- checks drum11 against drum10 on the real L_379 window and measures both on
# the same work (same chunks as verify_drum10.sh, where drum9 and drum10 gave
# matches=1407989319680 survivors=5460923).
#
#  1. builds drum11 and drum10;
#  2. runs the same block of chunks in the order drum10, drum11, drum11, drum10; the counts of
#     all four runs must equal drum9's above;
#  3. runs the chunk that holds N0 = 12299505549823064272744801 with drum11: it must report it.
# Nothing here reads or writes the run's checkpoint (CHUNK_RANGE runs never touch it).
# Sources are taken from ../versions; run from any folder.
# Output: verify_drum11_<date>.txt in this folder.
set -u
cd "$(dirname "$0")"
OUT="verify_drum11_$(date +%Y%m%d_%H%M).txt"
ARGS="379 24 0 20 26 10000000000000000000000000 12300000000000000000000000"
RANGE="${RANGE:-1269739:1272139}"
N0CHUNK="3195297:3195298"
log() { echo "$*" | tee -a "$OUT"; }

log "verify_drum11  $(date)  range $RANGE"
gcc -O3 -march=native -fopenmp ../versions/drum11.c -o drum11 -lm || exit 1
gcc -O3 -march=native -fopenmp ../versions/drum10.c -o drum10 -lm || exit 1
log "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"

for prog in drum10 drum11 drum11 drum10; do
    line=$(CHUNK_RANGE=$RANGE ./$prog $ARGS 2>/dev/null | grep CHUNKS)
    log "$prog  $line"
done
line=$(CHUNK_RANGE=$N0CHUNK ./drum11 $ARGS 2>/dev/null | grep CHUNKS)
log "N0 chunk  drum11  $line"

ok=1
if [ "$RANGE" = "1269739:1272139" ]; then
    k=$(grep -E "^drum1[01] " "$OUT" | grep -c "matches=1407989319680  survivors=5460923")
    [ "$k" = "4" ] || ok=0
else
    n=$(grep -E "^drum1[01] " "$OUT" | grep -o "matches=[0-9]*  survivors=[0-9]*" | sort -u | wc -l)
    [ "$n" = "1" ] || ok=0
fi
grep "^N0 chunk" "$OUT" | grep -q "best=12299505549823064272744801" || ok=0
if [ $ok = 1 ]; then log "RESULT: counts identical to drum9 in all four runs, N0 found: OK"
else log "RESULT: MISMATCH: do not switch to drum11"; fi
