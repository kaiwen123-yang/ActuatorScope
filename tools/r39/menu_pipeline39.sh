#!/usr/bin/env bash
# One finite run, with receipt verification. Use only in the existing D57 environment.
set -euo pipefail
umask 077
: "${RUN:?source the server environment before running}"
mode="${1:-status}"
dir="$RUN/r39/feedback"
test -s "$RUN/r39/state/feedbackmenu.report.json"
test -s "$RUN/r39/state/phasefirst2.report.json"
test -s "$RUN/r39/state/phasescore.report.json"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ "$mode" == status ]]; then
    python -B tools/r39/menu_finish39.py --status
    python -B tools/r39/timeline39.py --kind wrapper menu-roots menu-prior menu-truth menu-fit menu-controlled menu-score menu-report
    exit 0
fi
if [[ "$mode" != run && "$mode" != verify ]]; then
    echo "usage: bash tools/r39/menu_pipeline39.sh status|run|verify" >&2
    exit 64
fi
exec 8>"$RUN/r39/state/menu-pipeline.lock"
flock -n 8
for name in menu-roots menu-prior menu-truth menu-fit menu-controlled menu-score menu-report; do
    if tmux has-session -t "=as39-$name" 2>/dev/null; then
        echo "Existing chain still active: $name. Use status." >&2
        exit 75
    fi
done
task39() {
    local module="$1"
    shift
    echo "$(date -Is) menu_${module}39.py $*"
    python -Bu "tools/r39/menu_${module}39.py" "$@"
}
pilot39() {
    local file="$dir/report/motion_${2}_pilot.json"
    if [[ ! -s "$file" && "$mode" == run ]]; then
        task39 "$1" pilot
    fi
    test -s "$file"
}
stage39() {
    local module="$1"
    shift
    if [[ "$mode" == run ]]; then
        task39 "$module" queue "$@"
    fi
    task39 "$module" queue "$@" --check
}
stage39 data
pilot39 predict predict
stage39 predict
pilot39 execute plant
stage39 execute teach
pilot39 learn train
stage39 learn
pilot39 decide choice
pilot39 score score
stage39 decide first
stage39 execute receive
stage39 decide second
stage39 execute final
stage39 score
if [[ "$mode" == run && ! -s "$dir/report/motion_closed.json" ]]; then
    task39 finish
fi
echo "All nine decision and execution graphs verified."
