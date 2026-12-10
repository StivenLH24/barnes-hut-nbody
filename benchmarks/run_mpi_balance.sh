#!/usr/bin/env bash
set -euo pipefail
PY="${MPI_PYTHON:-python3}"
MPI="${MPIEXEC:-mpirun}"
BASE="benchmarks/results/adversarial_performance"
INPUTS="$BASE/pilot.worPy6SC/inputs"
for d in uniform colliding_clusters concentrated asymmetric; do
  test -f "$INPUTS/$d.txt" || { echo "Missing input: $INPUTS/$d.txt" >&2; exit 1; }
done
"$PY" -c 'import mpi4py'
OUT="$(mktemp -d "$BASE/mpi_balance.XXXXXXXX")"
trap 'echo "Campaign failed; partial results: $OUT" >&2' ERR
printf 'Results: %s\n' "$OUT"
git rev-parse HEAD > "$OUT/git_commit.txt"
git status --short > "$OUT/git_status.txt"
i=0
for d in uniform colliding_clusters concentrated asymmetric; do
  cp "$INPUTS/$d.txt" "$OUT/$d-input.txt"
  for p in 1 2; do
    PREFIX="$OUT/${d}_p${p}"
    i=$((i+1))
    echo "[$i/16] MPI forces: $d P=$p"
    "$MPI" -n "$p" "$PY" -B -m benchmarks.mpi_diagnostic --input "$OUT/$d-input.txt" --theta 0.5 --epsilon 0.01 --G 1 --remote-method tree --warmups 0 --repetitions 1 --raw-output "$PREFIX-forces-raw.csv" --summary-output "$PREFIX-forces-summary.csv"
    i=$((i+1))
    echo "[$i/16] MPI Leapfrog: $d P=$p"
    "$MPI" -n "$p" "$PY" -B -m benchmarks.mpi_leapfrog_diagnostic --input "$OUT/$d-input.txt" --theta 0.5 --epsilon 0.01 --G 1 --dt 0.00125 --steps 2 --partition-mode count --warmups 0 --repetitions 1 --raw-output "$PREFIX-leapfrog-raw.csv" --summary-output "$PREFIX-leapfrog-summary.csv"
  done
done
(cd "$OUT"; shasum -a 256 *-input.txt > inputs.sha256)
count=$(find "$OUT" -name '*.csv' -type f | wc -l | tr -d ' ')
if [ "$count" -ne 32 ]; then echo "Expected 32 CSV; found $count" >&2; exit 1; fi
zip -r "$OUT.zip" "$OUT"
echo "Completed: $OUT.zip ($count CSV)"
