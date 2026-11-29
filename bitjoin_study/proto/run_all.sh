#!/bin/sh
# Runs the whole suite pinned to one core.  Logs go to ./logs/.
cd "$(dirname "$0")" || exit 1
mkdir -p logs
rc=0
for t in "mutants.py" "test1_random.py" "test2_pseudosquares.py" "test3_mutants.py"; do
    name=$(echo "$t" | cut -d. -f1)
    start=$(date +%s)
    python3 $t > "logs/$name.log" 2>&1
    st=$?
    [ $st -ne 0 ] && rc=1
    end=$(date +%s)
    echo "$name: exit=$st $((end - start)) s  ->  logs/$name.log"
    tail -n 1 "logs/$name.log"
done
python3 summarize_mutants.py > logs/mutant_matrix.md 2>&1 || rc=1
echo "matrix -> logs/mutant_matrix.md"
exit $rc
