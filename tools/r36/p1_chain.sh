#!/usr/bin/env bash
# Offline P1 reproduction on D57 from a verified repository. RUN is a controlled output path.
set -euo pipefail
: "${RUN:?Set RUN to an absolute controlled output directory before starting P1}"
[[ "$RUN" == /* && "$RUN" != / ]] || exit 2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/tools/r36:$PWD"
export P1_CPU="${P1_CPU:-16}" P1_GPU_JOBS="${P1_GPU_JOBS:-6}"
mkdir -p "$RUN"/{logs,tmp,state}
export TMPDIR="$RUN/tmp"
exec 8>"$RUN/state/p1_chain.lock"
flock -n 8 || exit 2
stage=init
trap 'status=$?; printf "%s %s\n" "$stage" "$status" >"$RUN/state/p1_chain.last"' EXIT
one() {
    stage=$1
    shift
    printf '%s %s\n' "$(date -Is)" "$stage"
    python -Bu "$@" >>"$RUN/logs/p1_chain_$stage.log" 2>&1
}
case "${1:-all}" in
  all)
    one A tools/r36/p1_run.py all
    one B tools/r36/p1b_run.py all
    one C tools/r36/p1c_sensor.py
    one inputs tools/r36/p1_forward.py
    one D tools/r36/p1d.py
    one E tools/r36/p1e_audit.py
    one F tools/r36/p1f_run.py all
    ;;
  verify) ;;
  *) exit 2 ;;
esac
one audit tools/r36/p1_receipts.py
one curves tools/r36/p1_plot.py
stage=complete
printf 'success %s\n' "$(date -Is)"
