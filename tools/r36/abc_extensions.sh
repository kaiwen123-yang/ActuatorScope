#!/usr/bin/env bash
# Reproduce the ABC1 extensions with a completed abc_run.sh dev and frozen directory.
# Do not overlap this process with the original queue.
set -euo pipefail
: "${RUN:?set an independent RUN directory}"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/tools/r36:$PWD/tools:$PWD" AS_WORKERS="${AS_WORKERS:-19}"
export TMPDIR="$RUN/tmp"
exec 9>"$RUN/state/abc1.lock"
flock -n 9 || exit 2
stage=verify
trap 'printf "%s %s\n" "$stage" "$?" >"$RUN/state/abc_extensions.last"' EXIT
run() { python -Bu "tools/r36/abc_$1.py" "${@:2}"; }
run verifylock
stage=history
run credit
stage=loop
run loop prepare check
run loop run check
run loop prepare match offset
run loop run match offset
run loop_score
run feedback
stage=allocation
run support fit
pids=()
for seed in 3601 3602 3603; do
    run allocation fit "$seed" >>"$RUN/logs/abc_allocation_$seed.log" 2>&1 &
    pids+=("$!")
done
run support dev new1 new2
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
stage=budget
run allocation dev new1 new2
run budget dev new1 new2
stage=adaptation
run adaptive generate
run adaptive new1 new2 extra
run point new1 new2 extra
stage=orthogonal
run ortho data
run ortho score
run limit_check
stage=calibration
run reset
stage=done
echo "Completed offline ABC1 extensions"
