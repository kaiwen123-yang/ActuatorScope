#!/usr/bin/env bash
# Synthetic P1G-H-I only. No hardware, no wall-time cutoff. Run from the repository root.
set -euo pipefail
: "${RUN:?Set RUN to a controlled absolute directory}"
[[ "$RUN" == /* && "$RUN" != / ]] || exit 2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/tools/r36:$PWD" P1_CPU="${P1_CPU:-18}" P1_GPU_JOBS="${P1_GPU_JOBS:-6}"
mkdir -p "$RUN"/{logs,state,tmp}
export TMPDIR="$RUN/tmp"
exec 8>"$RUN/state/p1ghi.lock"
flock -n 8 || exit 2
stage=init
trap 'code=$?; echo "$stage $code" >"$RUN/state/p1ghi.last"' EXIT
task() {
    stage=$1
    shift
    echo "$(date -Is) $stage"
    python -Bu "$@" >>"$RUN/logs/p1ghi_$stage.log" 2>&1
}
case "${1:-all}" in
    all)
        task G tools/r36/p1g_run.py all
        task Gclock tools/r36/p1g_oracle.py
        task H tools/r36/p1h_run.py all
        OMP_NUM_THREADS="$P1_CPU" task Hbound tools/r36/p1h_bound.py
        task Hview tools/r36/p1h_forward.py
        task I tools/r36/p1i.py
        ;;
    verify) ;;
    *) echo 'expected all or verify'; exit 2 ;;
esac
task aggregate tools/r36/p1h_verify.py
task support tools/r36/p1i_plot.py
stage=complete
echo 'GHI receipts checked'
