#!/usr/bin/env bash
# D57 only, offline generated folds. Run from repository root in tmux with RUN set.
set -euo pipefail
: "${RUN:?set RUN to the controlled output directory}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export AS_WORKERS="${AS_WORKERS:-19}" PYTHONPATH="$PWD/tools/r36:$PWD/tools:$PWD"
mkdir -p "$RUN"/{state,logs,abc1,tmp}
export TMPDIR="$RUN/tmp"
exec 9>"$RUN/state/abc1.lock"
flock -n 9 || exit 2
stage=init
trap 'printf "%s %s\n" "$stage" "$?" >"$RUN/state/abc1.last"' EXIT
run() { python -Bu "tools/r36/abc_$1.py" "${@:2}"; }
lanes() {
    local job=$1 pid s rc=0
    local -a all=()
    for s in 3601 3602 3603; do
        run "$job" "$s" "${@:2}" >>"$RUN/logs/abc1_${stage}_$s.log" 2>&1 &
        all+=("$!")
    done
    for pid in "${all[@]}"; do wait "$pid" || rc=1; done
    return "$rc"
}
case "${1:-dev}" in
  dev)
    stage=data
    run plant pilot
    run plant info fit dev cal fresh shift
    stage=checks
    run accuracy
    run info pilot info
    stage=probes
    run probe pilot fit dev cal fresh shift info
    stage=smoke
    run smoke
    run net 3601 smoke
    stage=train
    lanes net
    stage=dev
    lanes predict dev cal
    run evaluate calibrate
    run evaluate verify dev
    run evaluate dev
    run score dev
    ;;
  frozen)
    stage=frozen
    run verifylock
    lanes predict fresh shift
    stage=input_check
    run evaluate verify fresh shift
    stage=paired
    run evaluate fresh shift
    stage=score
    run score fresh shift
    run verifylock
    ;;
  *) exit 2 ;;
esac
stage=done
echo "ABC1 complete: $1"
