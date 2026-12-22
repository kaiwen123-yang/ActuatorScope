#!/usr/bin/env bash
# Deterministic ABC2F DAG, two simulator roots only. Safe to resume with identical sources.
set -euo pipefail
: "${RUN:?expected independent run directory}"
export AS_WORKERS="${AS_WORKERS:-19}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$RUN/tmp" PYTHONPATH="$PWD/tools/r36:$PWD/tools:$PWD"
mkdir -p "$RUN/state" "$RUN/logs" "$TMPDIR"
exec 9>"$RUN/state/ABC2F.lock"; flock -n 9 || exit 2
stage=check
trap 'printf "%s %s\n" "$stage" "$?" > "$RUN/state/ABC2F.last"' EXIT
run() { python -Bu "tools/r36/b2_$1.py" "${@:2}"; }
run lock
for t in test repeat; do
  stage="prepare_$t"
  run lock generate "$t"
  run inverse "$t"
  stage="points_$t"
  run features "$t" &
  gf=$!
  run points "$t"
  wait "$gf"
  stage="prefix_$t"
  run align "$t"
  run response "$t" &
  gr=$!
  run refresh "$t"
  wait "$gr"
  stage="conditional_$t"
  run precision "$t" &
  hv=$!
  run limit "$t"
  run conditional "$t"
  wait "$hv"
  run lock
  stage="network_$t"
  run readout "$t"
  stage="score_$t"
  run confirm "$t"
  run lock
done
stage=done
echo "ABC2F locked evaluation complete"
