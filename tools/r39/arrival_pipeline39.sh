#!/usr/bin/env bash
# Run from the repository root, inside a D57 tmux session with the controlled RUN environment.
set -euo pipefail
umask 077
: "$RUN"
test -d "$RUN/r39/state"
test -s "$RUN/r39/state/brancheval.report.json"
test -s "$RUN/r39/state/earlyloop.report.json"
test -f tools/r39/arrival_data39.py
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec 8>"$RUN/r39/state/arrival-pipeline.lock"
flock -n 8
here="$RUN/r39/arrival"
mode="${1:-}"
if [[ "$mode" != run && "$mode" != verify ]]; then
    echo "usage: bash tools/r39/arrival_pipeline39.sh run|verify" >&2
    exit 64
fi

command39() {
    local script="$1"
    shift
    python -Bu "tools/r39/$script.py" "$@"
}

graph39() {
    if [[ "$mode" == run ]]; then
        command39 "$@"
    fi
    command39 "$@" --check
}

fixture39() {
    local receipt="$1"
    shift
    if [[ ! -s "$receipt" && "$mode" == run ]]; then
        command39 "$@"
    fi
    test -s "$receipt"
}

background39() {
    local label="$1"
    shift
    (
        set -e
        "$@"
    ) >"$RUN/r39/logs/arrival-pipeline-$label-$(date +%s%N).log" 2>&1 &
    worker39=$!
}

train39() {
    graph39 arrival_check39 queue
    graph39 arrival_train39 pilots
    graph39 arrival_train39 train
}

data39() {
    graph39 arrival_data39 queue
    fixture39 "$here/report/arrival_forecast_pilot.json" arrival_predict39 pilot
    fixture39 "$here/label/at_pilot_both.json" arrival_truth39 test
    fixture39 "$here/control/report/admission_pilot.json" admission39 pilot
    fixture39 "$here/report/arrival_measure_pilot.json" arrival_score39 pilot
    command39 arrival_predict39 test
    command39 admission_fit39 test
    command39 admission_policy39 test
    command39 admission_evaluate39 test
}

later39() {
    local section
    for section in tune review exam; do
        graph39 arrival_predict39 queue "$section"
    done
}

# Independent inputs and weights. Neither branch sends signals to its sibling.
background39 inputs data39
inputs39=$worker39
background39 train train39
training39=$worker39
wait "$inputs39"
wait "$training39"
graph39 arrival_predict39 queue fit
background39 prospective later39
prospective39=$worker39
graph39 arrival_truth39 queue fit
graph39 admission_fit39
wait "$prospective39"
for part39 in tune review exam; do
    graph39 admission_policy39 queue "$part39"
    graph39 arrival_truth39 queue "$part39"
    graph39 admission_evaluate39 queue "$part39"
done
graph39 arrival_score39 queue
echo "Finished all arrival and admission checks."
