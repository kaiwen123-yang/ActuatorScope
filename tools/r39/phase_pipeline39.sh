#!/usr/bin/env bash
# Execute or verify one finite delayed-cue experiment in an existing controlled RUN workspace.
set -euo pipefail
umask 077
: "${RUN:?source the server environment first}"
mode="${1:-}"
case "$mode" in
    run|verify) ;;
    *) echo "usage: bash tools/r39/phase_pipeline39.sh run|verify" >&2; exit 64 ;;
esac
here="$RUN/r39"
test -s "$here/preparation/initial/ready.json"
test -s "$here/preparation/initial/isolated.json"
test -s "$here/state/prepareforecast.report.json"
test -f tools/r39/phase_score39.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export AS_PHASE_CPU="${AS_PHASE_CPU:-10}"
exec 8>"$here/state/phase-pipeline.lock"
flock -n 8

phase39() {
    local module="$1"
    shift
    echo "$(date -Is) phase_${module}39.py $*"
    python -Bu "tools/r39/phase_${module}39.py" "$@"
}

queue39() {
    local module="$1"
    shift
    if [[ "$mode" == run ]]; then
        phase39 "$module" queue "$@"
    fi
    phase39 "$module" queue "$@" --check
}

pilot39() {
    local path="$here/phase/policy/report/phase_${1}_pilot.json"
    local module="$1" cmd=pilot
    if [[ "$module" == policy || "$module" == score ]]; then
        path="$here/phase/policy/report/phase_${module}_v2_pilot.json"
    fi
    [[ "$module" != fit ]] || module=learn
    [[ "$module" != policy ]] || cmd=test
    if [[ ! -s "$path" && "$mode" == run ]]; then
        phase39 "$module" "$cmd"
    fi
    test -s "$path"
}

phase39 data test
queue39 data
pilot39 predict
queue39 predict
pilot39 plant
pilot39 fit
pilot39 policy
pilot39 score
queue39 plant learning
queue39 learn
queue39 policy first
queue39 plant prefix
queue39 policy second
queue39 plant final
queue39 score
echo "All delayed-cue outputs verified."
